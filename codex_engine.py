"""
codex_engine.py -- Unified OpenAI Responses API & Resilience Engine.

Combines all Codex compatibility and recovery mechanisms across providers:
  * XingChi: Turn compaction (50/25 + reactive 15/8), header passthrough,
    strict stream completion verification, /v1/models TTL cache + local catalog.
  * AgentRouter: Pre-commit SSE priming, anti-stampede rate-limit stagger,
    stateless cross-resource HTTP 400 recovery, historical image pruning.
* Custom / OpenAI relays: Proactive unsupported reasoning.effort mapping ('persistent' -> 'xhigh'),
    layered HTTP 400 invalid_value / conversation-format recovery (stateless sanitize ->
    effort/tier fallback -> compacted retry), and nginx 503 / timeout retry.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

import claude_engine
import providers

logger = logging.getLogger("universal-proxy.codex")

MAX_ASSISTANT_TURNS = int(os.environ.get("CODEX_MAX_ASSISTANT_TURNS", os.environ.get("MAX_ASSISTANT_TURNS", "50")))
PRESERVE_RECENT_ASSISTANT_TURNS = int(
    os.environ.get("CODEX_PRESERVE_RECENT_ASSISTANT_TURNS", os.environ.get("PRESERVE_RECENT_ASSISTANT_TURNS", "25"))
)
MAX_IMAGES_PER_REQUEST = int(os.environ.get("CODEX_MAX_IMAGES_PER_REQUEST", os.environ.get("PROXY_MAX_IMAGES", "35")))
RETRY_DELAY_MS = int(os.environ.get("PROXY_RETRY_DELAY_MS", "300"))
MAX_TRANSIENT_RETRIES = int(os.environ.get("PROXY_MAX_TRANSIENT_RETRIES", "8"))

MODELS_CACHE_TTL_S = float(os.environ.get("CODEX_MODELS_CACHE_TTL_S", "300"))
MODELS_UPSTREAM_TIMEOUT_S = float(os.environ.get("CODEX_MODELS_UPSTREAM_TIMEOUT_S", "2.5"))
SSE_PRIME_FIRST_TIMEOUT_S = float(os.environ.get("PROXY_SSE_PRIME_FIRST_TIMEOUT_S", "45.0"))
SSE_PRIME_CREATED_GRACE_S = float(os.environ.get("PROXY_SSE_PRIME_CREATED_GRACE_S", "3.0"))

_HTTP_CLIENT: Optional[httpx.AsyncClient] = None
_MODELS_CACHES: dict[str, dict[str, Any]] = {}
_MODELS_CACHE_LOCKS: dict[int, asyncio.Lock] = {}

_STATS: dict[str, int] = {
    "total_requests": 0,
    "compacted_requests": 0,
    "retried_turn_limit_errors": 0,
    "resource_mismatches_caught": 0,
    "stateless_fallbacks_applied": 0,
    "invalid_request_recoveries": 0,
    "effort_normalized": 0,
    "images_pruned_total": 0,
    "transport_retries": 0,
    "rate_limits_caught": 0,
    "stream_precommit_retries": 0,
    "successful_recoveries": 0,
    "successful_requests": 0,
    "failed_requests": 0,
}

# Cross-resource mismatch patterns (AgentRouter / Azure OpenAI)
RESOURCE_MISMATCH_PATTERNS = (
    re.compile(r"created under a different.*OpenAI resource", re.IGNORECASE),
    re.compile(r"Use the same resource that created the item", re.IGNORECASE),
    re.compile(r"requested item was created under a different", re.IGNORECASE),
    re.compile(r"previous_response_id", re.IGNORECASE),
    re.compile(r"Response.*not found", re.IGNORECASE),
    re.compile(r"No response found", re.IGNORECASE),
    re.compile(r"No item found", re.IGNORECASE),
    re.compile(r"item.*not found", re.IGNORECASE),
    re.compile(r"Invalid.*\.id", re.IGNORECASE),
    re.compile(r"Exceeded maximum number of images", re.IGNORECASE),
    re.compile(r"maximum number of images", re.IGNORECASE),
    re.compile(r"too many images", re.IGNORECASE),
)

# OpenAI relay invalid_value / conversation-format rejection patterns
INVALID_FORMAT_PATTERNS = (
    re.compile(r"客户端发来的请求格式有误"),
    re.compile(r"请升级客户端"),
    re.compile(r"新开对话"),
    re.compile(r'"code"\s*:\s*"invalid_value"', re.IGNORECASE),
    re.compile(r"unsupported.*reasoning\.?effort|invalid.*reasoning\.?effort|effort", re.IGNORECASE),
    re.compile(r"service_tier", re.IGNORECASE),
)

TURN_LIMIT_MARKERS = ("session_turn_limit_exceeded", "105 轮", "100 轮", "达到上限", "model turns")

RATE_LIMIT_CODES = frozenset({
    "rate_limit_exceeded", "rate_limit_error", "tokens_limit_exceeded",
    "requests_limit_exceeded", "too_many_requests", "openai_low_cache_paused",
})
TRANSIENT_CODES = frozenset({"upstream_error", "api_error", "overloaded_error", "server_error", "one_api_error"})
TRANSIENT_TEXT_RE = re.compile(
    r"temporarily unavailable|bad gateway|gateway timeout|overloaded|无法触达有效节点|502|503|504",
    re.IGNORECASE,
)
SSE_SETUP_EVENTS = frozenset({"response.created", "response.in_progress", "response.queued"})
HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length", "accept-encoding",
    "x-proxy-provider", "x-proxy-upstream",
})
STRIP_RESPONSE_HEADERS = frozenset({
    "connection", "keep-alive", "transfer-encoding", "content-encoding", "content-length", "date",
})


def _get_models_lock() -> asyncio.Lock:
    lid = id(asyncio.get_running_loop())
    lock = _MODELS_CACHE_LOCKS.get(lid)
    if lock is None:
        lock = asyncio.Lock()
        _MODELS_CACHE_LOCKS[lid] = lock
    return lock


def reset_models_cache_for_tests() -> None:
    invalidate_models_cache()


def invalidate_models_cache(provider_id: Optional[str] = None) -> None:
    if provider_id is None:
        _MODELS_CACHES.clear()
        return
    _MODELS_CACHES.pop(provider_id.lower(), None)


def get_http_client() -> httpx.AsyncClient:
    global _HTTP_CLIENT
    if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
        limits = httpx.Limits(max_keepalive_connections=50, max_connections=100, keepalive_expiry=60.0)
        timeout = httpx.Timeout(claude_engine.READ_TIMEOUT_S, connect=claude_engine.CONNECT_TIMEOUT_S)
        _HTTP_CLIENT = httpx.AsyncClient(limits=limits, timeout=timeout, follow_redirects=False)
    return _HTTP_CLIENT


async def close_http_client() -> None:
    global _HTTP_CLIENT
    if _HTTP_CLIENT is not None and not _HTTP_CLIENT.is_closed:
        try:
            await _HTTP_CLIENT.aclose()
        except Exception:
            pass
    _HTTP_CLIENT = None


# ----------------------------------------------------------------------------
# Payload Normalization, Image Pruning, Compaction & Stateless Sanitization
# ----------------------------------------------------------------------------


def is_assistant_turn(item: dict) -> bool:
    if not isinstance(item, dict):
        return False
    role = item.get("role")
    item_type = item.get("type")
    if isinstance(item_type, str) and item_type.endswith("_call_output"):
        return False
    if role == "assistant":
        return True
    if item_type in ("function_call", "reasoning", "thought"):
        return True
    if isinstance(item_type, str) and ("assistant" in item_type.lower() or "call" in item_type.lower()):
        return True
    return False


def extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                if p.get("type") in ("input_text", "output_text", "text"):
                    parts.append(p.get("text", ""))
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return str(content) if content else ""


def _is_responses_image_part(part: Any) -> bool:
    if not isinstance(part, dict):
        return False
    t = str(part.get("type", "")).lower()
    return t in ("input_image", "image_url", "image", "computer_screenshot") or "image_url" in part


def prune_excess_images(payload: dict, max_images: int = MAX_IMAGES_PER_REQUEST) -> Tuple[dict, int]:
    """Prune oldest image parts from payload['input'] when total exceeds max_images."""
    if not isinstance(payload, dict) or max_images <= 0:
        return payload, 0
    raw_input = payload.get("input")
    if not isinstance(raw_input, list):
        return payload, 0

    refs: List[Tuple[int, str, int, Optional[int]]] = []
    for idx, item in enumerate(raw_input):
        if not isinstance(item, dict):
            continue
        for field in ("content", "output"):
            seq = item.get(field)
            if not isinstance(seq, list):
                continue
            for pi, part in enumerate(seq):
                if _is_responses_image_part(part):
                    refs.append((idx, field, pi, None))
                elif isinstance(part, dict) and isinstance(part.get("content"), list):
                    for ni, sub in enumerate(part["content"]):
                        if _is_responses_image_part(sub):
                            refs.append((idx, field, pi, ni))
    if len(refs) <= max_images:
        return payload, 0

    clean = copy.deepcopy(payload)
    to_prune = len(refs) - max_images
    placeholder = {"type": "input_text", "text": "[Historical screenshot omitted: request exceeded image limit]"}
    for idx, field, pi, ni in refs[:to_prune]:
        if ni is None:
            clean["input"][idx][field][pi] = placeholder
        else:
            clean["input"][idx][field][pi]["content"][ni] = placeholder
    return clean, to_prune


def compact_conversation_turns(
    raw_input: List[dict],
    max_assistant_turns: int = MAX_ASSISTANT_TURNS,
    preserve_recent: int = PRESERVE_RECENT_ASSISTANT_TURNS,
) -> Tuple[List[dict], bool, int, int]:
    if not raw_input or not isinstance(raw_input, list):
        return raw_input, False, 0, 0

    assistant_indices = [i for i, item in enumerate(raw_input) if is_assistant_turn(item)]
    total_assistant = len(assistant_indices)
    if total_assistant <= max_assistant_turns:
        return raw_input, False, total_assistant, total_assistant

    keep_count = min(max(1, preserve_recent), total_assistant)
    cutoff_assistant_idx = assistant_indices[-keep_count]
    call_indices = {
        item["call_id"]: i for i, item in enumerate(raw_input)
        if isinstance(item, dict) and item.get("call_id")
        and isinstance(item.get("type"), str) and item["type"].endswith("_call")
    }
    for i in range(len(raw_input) - 1, -1, -1):
        if i < cutoff_assistant_idx:
            break
        item = raw_input[i]
        if isinstance(item, dict) and str(item.get("type", "")).endswith("_call_output"):
            cutoff_assistant_idx = min(cutoff_assistant_idx, call_indices.get(item.get("call_id"), i))
    prompt_idx = next(
        (i for i in range(cutoff_assistant_idx - 1, -1, -1)
         if isinstance(raw_input[i], dict) and raw_input[i].get("role") == "user"),
        None,
    )

    new_input: List[dict] = []
    older_recap_buffer: List[str] = []

    def flush_recap() -> None:
        if older_recap_buffer:
            recap_text = "\n\n".join(older_recap_buffer)
            new_input.append({
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": f"[Context from prior conversation turns]:\n{recap_text}"}],
            })
            older_recap_buffer.clear()

    for i in range(cutoff_assistant_idx):
        if i == prompt_idx:
            continue
        item = raw_input[i]
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        role = item.get("role")

        if i == 0 and (role in ("user", "developer", "system") or item_type == "message"):
            new_input.append(item)
            continue

        if is_assistant_turn(item) or role == "assistant":
            text = extract_text_from_content(item.get("content"))
            if text:
                older_recap_buffer.append(f"Assistant: {text.strip()}")
            elif item_type == "function_call":
                fn_name = item.get("name", "tool")
                fn_args = item.get("arguments", "{}")
                if isinstance(fn_args, dict):
                    fn_args = json.dumps(fn_args)
                older_recap_buffer.append(f"Called tool `{fn_name}` with args: {fn_args}")
            continue

        if role == "user":
            text = extract_text_from_content(item.get("content"))
            if text:
                older_recap_buffer.append(f"User: {text.strip()}")
            continue

        if item_type and str(item_type).endswith("_call_output") or "output" in item:
            call_id = item.get("call_id", "")
            out = item.get("output", "")
            if isinstance(out, str) and len(out) > 500:
                out = out[:500] + "... [truncated historical output]"
            older_recap_buffer.append(f"Tool `{call_id}` returned: {out}")
            continue

        if role in ("system", "developer"):
            flush_recap()
            new_input.append(item)
            continue

        flush_recap()
        if not (is_assistant_turn(item) or item.get("role") == "assistant"):
            new_input.append(item)

    flush_recap()
    if prompt_idx is not None:
        new_input.append(raw_input[prompt_idx])
    for i in range(cutoff_assistant_idx, len(raw_input)):
        new_input.append(raw_input[i])

    new_assistant_count = sum(1 for item in new_input if is_assistant_turn(item))
    logger.info("Codex turn compaction: %d -> %d assistant turns", total_assistant, new_assistant_count)
    return new_input, True, total_assistant, new_assistant_count


def normalize_provider_request_fields(payload: dict, provider: providers.ProviderSpec) -> Tuple[dict, list[str]]:
    """
    Apply known provider compatibility normalizations before the first upstream call
    so guaranteed 400s (e.g. unsupported 'persistent' reasoning.effort) or relay
    default-prompt fallbacks never waste a round-trip or tokens.
    """
    if not isinstance(payload, dict):
        return payload, []
    clean: Optional[dict] = None
    applied: list[str] = []

    if provider.unsupported_efforts:
        reasoning = payload.get("reasoning")
        if isinstance(reasoning, dict):
            eff = str(reasoning.get("effort") or "").strip().lower()
            replacement = provider.unsupported_efforts.get(eff)
            if replacement:
                clean = copy.deepcopy(payload)
                clean["reasoning"]["effort"] = replacement
                _STATS["effort_normalized"] += 1
                applied.append(f"reasoning.effort:{eff}->{replacement}")

    default_instr = (getattr(provider, "default_instructions", "") or "").strip()
    if default_instr and not str(payload.get("instructions") or "").strip():
        if clean is None:
            clean = copy.deepcopy(payload)
        clean["instructions"] = default_instr
        applied.append("instructions:default")

    return (clean if clean is not None else payload), applied


def sanitize_responses_payload(payload: dict, *, drop_effort_tier: bool = False) -> dict:
    """
    Transform a stateful / provider-specific Responses API payload into a clean,
    stateless payload tolerated across OpenAI-compatible relays.
    """
    clean_data = copy.deepcopy(payload)

    for state_key in ("previous_response_id", "response_id", "parent_id", "parent_response_id"):
        clean_data.pop(state_key, None)

    reasoning_cfg = clean_data.get("reasoning")
    if isinstance(reasoning_cfg, dict):
        eff = str(reasoning_cfg.get("effort") or "").strip().lower()
        if eff in ("persistent", "max"):
            reasoning_cfg["effort"] = "high" if drop_effort_tier else "xhigh"
        elif drop_effort_tier and eff == "xhigh":
            reasoning_cfg["effort"] = "high"
        elif eff == "disabled":
            reasoning_cfg["effort"] = "none"

    if drop_effort_tier and clean_data.get("service_tier") in ("fast", "priority"):
        clean_data.pop("service_tier", None)

    raw_input = clean_data.get("input")
    if isinstance(raw_input, list):
        sanitized_input: List[Any] = []
        for item in raw_input:
            if not isinstance(item, dict):
                sanitized_input.append(item)
                continue
            t = item.get("type")
            if t in ("reasoning", "item_reference", "configuration_update"):
                continue
            cleaned_item = dict(item)
            cleaned_item.pop("id", None)
            cleaned_item.pop("status", None)
            cleaned_item.pop("internal_chat_message_metadata_passthrough", None)

            for field in ("content", "output"):
                parts = cleaned_item.get(field)
                if isinstance(parts, list):
                    new_parts = []
                    for part in parts:
                        if isinstance(part, dict):
                            if part.get("type") in ("encrypted_content", "summary_text") or "encrypted_content" in part:
                                continue
                            new_parts.append(part)
                        else:
                            new_parts.append(part)
                    cleaned_item[field] = new_parts

            sanitized_input.append(cleaned_item)
        clean_data["input"] = sanitized_input

    clean_data, pruned_count = prune_excess_images(clean_data, max_images=MAX_IMAGES_PER_REQUEST)
    if pruned_count > 0:
        _STATS["images_pruned_total"] += pruned_count
    return clean_data


def _matches_any(patterns: Tuple[re.Pattern[str], ...], text: str) -> bool:
    return bool(text and any(pat.search(text) for pat in patterns))


def is_resource_mismatch_text(text: str) -> bool:
    return _matches_any(RESOURCE_MISMATCH_PATTERNS, text)


def is_invalid_format_text(text: str) -> bool:
    return _matches_any(INVALID_FORMAT_PATTERNS, text)


def is_turn_limit_text(text: str) -> bool:
    low = (text or "").lower()
    return any(m.lower() in low for m in TURN_LIMIT_MARKERS)


def is_recoverable_400(status_code: int, text: str) -> bool:
    return status_code == 400 and (
        is_resource_mismatch_text(text)
        or is_invalid_format_text(text)
        or is_turn_limit_text(text)
    )


def _is_rate_limit_error(code: str, msg: str) -> bool:
    c = (code or "").strip().lower()
    return c in RATE_LIMIT_CODES or bool(msg and claude_engine.RATE_LIMIT_TEXT_RE.search(msg))


def _is_transient_error(code: str, msg: str) -> bool:
    c = (code or "").strip().lower()
    return c in TRANSIENT_CODES or bool(msg and (claude_engine.RATE_LIMIT_TEXT_RE.search(msg) or TRANSIENT_TEXT_RE.search(msg)))


# ----------------------------------------------------------------------------
# /v1/models Caching & Catalog Overlay
# ----------------------------------------------------------------------------


def _read_custom_models(catalog_files: Tuple[str, ...] = ("custom-models.json",)) -> list[dict[str, Any]]:
    for filename in catalog_files:
        path = Path.home() / ".codex" / filename
        if not path.is_file():
            continue
        try:
            with path.open("r", encoding="utf-8") as f:
                models = json.load(f).get("models", [])
                if isinstance(models, list) and models:
                    return models
        except Exception as e:
            logger.warning("Failed to read %s: %s", filename, e)
    return []


def _with_custom_models(payload: Dict[str, Any], cached_models: list[dict[str, Any]]) -> Dict[str, Any]:
    merged = copy.deepcopy(payload)
    if cached_models:
        merged["models"] = cached_models
    return merged


async def list_models(
    request: Request,
    provider: Optional[providers.ProviderSpec] = None,
    *,
    prefer_env_auth: bool = False,
) -> JSONResponse:
    spec = provider or providers.PROVIDERS[providers.get_default_provider_id()]
    cached_models = _read_custom_models(spec.catalog_files)
    cache_entry = _MODELS_CACHES.setdefault(spec.id, {"fetched_at": 0.0, "payload": None})

    now = time.monotonic()
    cached_payload = cache_entry.get("payload")
    if cached_payload is not None and (now - float(cache_entry.get("fetched_at", 0.0))) < MODELS_CACHE_TTL_S:
        return JSONResponse(status_code=200, content=_with_custom_models(cached_payload, cached_models))

    env_key = providers.resolve_provider_api_key(spec)
    if prefer_env_auth and env_key:
        auth = f"Bearer {env_key}"
    else:
        auth = request.headers.get("authorization") or (f"Bearer {env_key}" if env_key else "")
    headers: dict[str, str] = {"Authorization": auth} if auth else {}
    for hk in ("user-agent", "originator"):
        hv = request.headers.get(hk)
        if hv:
            headers[hk] = hv

    async with _get_models_lock():
        now = time.monotonic()
        cached_payload = cache_entry.get("payload")
        if cached_payload is not None and (now - float(cache_entry.get("fetched_at", 0.0))) < MODELS_CACHE_TTL_S:
            return JSONResponse(status_code=200, content=_with_custom_models(cached_payload, cached_models))
        try:
            client = get_http_client()
            resp = await client.get(f"{spec.upstream}/v1/models", headers=headers, timeout=MODELS_UPSTREAM_TIMEOUT_S)
            if resp.status_code == 200:
                data = resp.json()
                cache_entry["payload"] = data
                cache_entry["fetched_at"] = time.monotonic()
                return JSONResponse(status_code=200, content=_with_custom_models(data, cached_models))
        except Exception as e:
            logger.warning("Upstream Codex /models fetch failed [%s]: %s", spec.id, e)

        if cached_payload is not None:
            return JSONResponse(status_code=200, content=_with_custom_models(cached_payload, cached_models))

    fallback: Dict[str, Any] = {
        "object": "list",
        "data": list(spec.fallback_models or ({"id": "gpt-6.3-astra", "object": "model", "context_window": 1048576},)),
    }
    return JSONResponse(status_code=200, content=_with_custom_models(fallback, cached_models))


# ----------------------------------------------------------------------------
# SSE Priming & Transport
# ----------------------------------------------------------------------------


def _extract_sse_error_fields(obj: Optional[Dict[str, Any]], fallback_text: str = "") -> Tuple[str, str, Dict[str, Any]]:
    err_dict: Optional[Dict[str, Any]] = None
    if isinstance(obj, dict):
        if isinstance(obj.get("error"), dict):
            err_dict = obj["error"]
        elif isinstance(obj.get("error"), str):
            err_dict = {"message": obj["error"]}
        elif isinstance(obj.get("response"), dict) and isinstance(obj["response"].get("error"), dict):
            err_dict = obj["response"]["error"]
        elif obj.get("type") == "error" or obj.get("code") or obj.get("message"):
            err_dict = obj
    if err_dict is not None:
        code = str(err_dict.get("code") or err_dict.get("type") or "")
        msg = str(err_dict.get("message") or err_dict.get("detail") or fallback_text or "")
        return code, msg, err_dict
    return "", fallback_text, {"message": fallback_text}


def _classify_sse_frame(raw_frame: bytes) -> Tuple[str, str, str, Optional[Dict[str, Any]]]:
    text = raw_frame.decode("utf-8", errors="replace").strip()
    if not text:
        return "ignore", "", "", None
    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip() and not ln.strip().startswith(":")]
    if not lines:
        return "ignore", "", "", None
    event_name, parsed, parseable = claude_engine.parse_frame("\n".join(lines))
    if not event_name and not parseable:
        return "ignore", "", "", None
    if event_name == "[DONE]":
        return "ignore", "", "", None

    ev_lower = (event_name or "").lower()
    embedded_failed = isinstance(parsed, dict) and (
        bool(parsed.get("error"))
        or (
            isinstance(parsed.get("response"), dict)
            and (parsed["response"].get("status") == "failed" or bool(parsed["response"].get("error")))
        )
    )
    if ev_lower in ("error", "response.failed") or embedded_failed:
        code, msg, err_obj = _extract_sse_error_fields(parsed if isinstance(parsed, dict) else None, text)
        return "error", code, msg, err_obj
    if ev_lower in SSE_SETUP_EVENTS:
        return "setup", "", "", None
    return "commit", "", "", None


async def _sse_producer(resp: httpx.Response, queue: asyncio.Queue[Optional[bytes]], exc_box: List[Exception]) -> None:
    try:
        async for chunk in resp.aiter_bytes():
            await queue.put(chunk)
        await queue.put(None)
    except Exception as exc:
        exc_box.append(exc)
        await queue.put(None)


async def _close_sse(resp: Optional[httpx.Response], task: Optional[asyncio.Task[Any]]) -> None:
    if task is not None and not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    if resp is not None:
        await claude_engine.close_quietly(resp)


async def _prime_responses_sse(resp: httpx.Response, request: Request) -> Dict[str, Any]:
    queue: asyncio.Queue[Optional[bytes]] = asyncio.Queue()
    exc_box: List[Exception] = []
    task = asyncio.create_task(_sse_producer(resp, queue, exc_box))

    buf = bytearray()
    primed_chunks: List[bytes] = []
    saw_setup = False
    overall_deadline = time.monotonic() + SSE_PRIME_FIRST_TIMEOUT_S
    grace_deadline: Optional[float] = None
    delim_re = re.compile(rb"\r?\n\r?\n")

    def commit(rem: bytes) -> Dict[str, Any]:
        return {
            "status": "commit", "primed_chunks": primed_chunks, "remainder": rem,
            "resp": resp, "queue": queue, "task": task, "exc_box": exc_box,
        }

    async def abort(status: str, code: str = "", msg: str = "", payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        await _close_sse(resp, task)
        return {"status": status, "error_code": code, "error_message": msg, "error_payload": payload}

    async def inspect(raw_frame: bytes, rem: bytes) -> Optional[Dict[str, Any]]:
        nonlocal saw_setup, grace_deadline
        kind, err_code, err_msg, err_obj = _classify_sse_frame(raw_frame)
        if kind == "ignore":
            primed_chunks.append(raw_frame)
            return None
        if kind == "setup":
            primed_chunks.append(raw_frame)
            if not saw_setup:
                saw_setup = True
                grace_deadline = time.monotonic() + SSE_PRIME_CREATED_GRACE_S
            return None
        if kind == "error":
            primed_chunks.append(raw_frame)
            if is_recoverable_400(400, err_msg) or is_recoverable_400(400, json.dumps(err_obj or {})):
                return await abort("recoverable_400", err_code, err_msg, err_obj)
            if _is_rate_limit_error(err_code, err_msg):
                return await abort("retry_rate_limit", err_code, err_msg, err_obj)
            if _is_transient_error(err_code, err_msg):
                return await abort("retry_transient", err_code, err_msg, err_obj)
            return commit(rem)
        primed_chunks.append(raw_frame)
        return commit(rem)

    try:
        while True:
            if await claude_engine._client_disconnected(request):
                return await abort("client_disconnected")
            now = time.monotonic()
            deadline = grace_deadline if grace_deadline is not None else overall_deadline
            rem_s = deadline - now
            if rem_s <= 0:
                if grace_deadline is not None and saw_setup:
                    return commit(bytes(buf))
                return await abort("retry_transient", "timeout", "SSE prime timeout waiting for upstream event")
            try:
                chunk = await asyncio.wait_for(queue.get(), timeout=min(rem_s, 0.35))
            except asyncio.TimeoutError:
                continue
            if chunk is None:
                if buf:
                    res = await inspect(bytes(buf), b"")
                    if res is not None:
                        if res["status"] == "commit":
                            await queue.put(None)
                        return res
                err_note = str(exc_box[0]) if exc_box else "Upstream SSE stream closed before emitting content"
                return await abort("retry_transient", "empty_stream", err_note)
            buf.extend(chunk)
            pos = 0
            for m in delim_re.finditer(buf):
                frame = bytes(buf[pos:m.end()])
                pos = m.end()
                res = await inspect(frame, bytes(buf[pos:]))
                if res is not None:
                    return res
            if pos > 0:
                del buf[:pos]
    except asyncio.CancelledError:
        await _close_sse(resp, task)
        raise
    except Exception as exc:
        return await abort("retry_transient", type(exc).__name__, str(exc))


async def _stream_generator(
    resp: httpx.Response,
    *,
    primed_chunks: List[bytes],
    remainder: bytes,
    queue: asyncio.Queue[Optional[bytes]],
    task: asyncio.Task[Any],
    ping_interval: float = 15.0,
) -> AsyncIterator[bytes]:
    try:
        for pre in primed_chunks:
            if pre:
                yield pre
        if remainder:
            yield remainder
        while True:
            try:
                chunk = await asyncio.wait_for(queue.get(), timeout=ping_interval)
                if chunk is None:
                    break
                yield chunk
            except asyncio.TimeoutError:
                yield b": ping\n\n"
    finally:
        await _close_sse(resp, task)


def _clean_response_headers(headers: Any) -> Dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in STRIP_RESPONSE_HEADERS}


def _set_header_ci(hdrs: Dict[str, str], name: str, value: str) -> None:
    target = name.lower()
    for existing in [k for k in hdrs if k.lower() == target]:
        del hdrs[existing]
    hdrs[name] = value


def _build_upstream_headers(
    request: Request,
    provider: providers.ProviderSpec,
    *,
    prefer_env_auth: bool = False,
) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in request.headers.items():
        if k.lower() not in HOP_BY_HOP:
            _set_header_ci(out, k, v)

    auth_hdr = request.headers.get("authorization")
    env_key = providers.resolve_provider_api_key(provider)
    token = ""
    if prefer_env_auth and env_key:
        token = env_key
    elif auth_hdr and "bearer" in auth_hdr.lower():
        extracted = auth_hdr.split(None, 1)[1].strip()
        if extracted and not extracted.startswith("local-") and extracted != "dummy":
            token = extracted
    if not token and env_key:
        token = env_key
    if token:
        _set_header_ci(out, "Authorization", f"Bearer {token}")

    if not any(k.lower() == "content-type" for k in out):
        _set_header_ci(out, "Content-Type", "application/json")
    if not any(k.lower() == "accept" for k in out):
        _set_header_ci(out, "Accept", "text/event-stream")
    _set_header_ci(out, "accept-encoding", "identity")

    ua = next((v for k, v in out.items() if k.lower() == "user-agent"), "")
    if not ua or "python" in ua.lower() or "curl" in ua.lower():
        _set_header_ci(out, "User-Agent", "Codex Desktop")
    return out


async def handle_responses(
    request: Request,
    provider: Optional[providers.ProviderSpec] = None,
    *,
    prefer_env_auth: bool = False,
) -> Response:
    spec = provider or providers.PROVIDERS[providers.get_default_provider_id()]
    _STATS["total_requests"] += 1
    body_bytes = await request.body()
    try:
        orig_json = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
    except Exception:
        _STATS["failed_requests"] += 1
        return JSONResponse(status_code=400, content={"error": "Invalid JSON"})

    raw_input = orig_json.get("input", []) if isinstance(orig_json, dict) else []
    active_payload = copy.deepcopy(orig_json) if isinstance(orig_json, dict) else {}

    # 1. Proactive provider compatibility normalization (e.g. unsupported effort=persistent -> xhigh)
    active_payload, normalized_fields = normalize_provider_request_fields(active_payload, spec)
    if normalized_fields:
        claude_engine.log(f"normalized compatibility fields ({', '.join(normalized_fields)})  [{spec.id} · codex]")

    # 2. Proactive image pruning
    if isinstance(active_payload.get("input"), list):
        active_payload, pre_pruned = prune_excess_images(active_payload, max_images=MAX_IMAGES_PER_REQUEST)
        if pre_pruned > 0:
            _STATS["images_pruned_total"] += pre_pruned

    # 3. Proactive turn compaction
    if isinstance(active_payload.get("input"), list):
        compacted_input, was_compacted, orig_t, new_t = compact_conversation_turns(
            active_payload["input"],
            max_assistant_turns=MAX_ASSISTANT_TURNS,
            preserve_recent=PRESERVE_RECENT_ASSISTANT_TURNS,
        )
        if was_compacted:
            _STATS["compacted_requests"] += 1
            active_payload["input"] = compacted_input
            claude_engine.log(f"turn compaction: {orig_t} -> {new_t} assistant turns  [{spec.id} · codex]")

    headers = _build_upstream_headers(request, spec, prefer_env_auth=prefer_env_auth)
    upstream_url = f"{spec.upstream}/v1/responses"
    client = get_http_client()

    recovery_stage = 0
    tried_fingerprints: set[str] = set()
    transient_retries = 0
    retry_start = time.monotonic()

    def build_recovery_candidate(err_text: str) -> Optional[dict]:
        nonlocal recovery_stage
        while recovery_stage < 4:
            recovery_stage += 1
            if is_turn_limit_text(err_text) or recovery_stage >= 3:
                keep_n = 15 if recovery_stage <= 3 else 8
                agg_input, _, _, _ = compact_conversation_turns(raw_input, max_assistant_turns=1, preserve_recent=keep_n)
                cand = copy.deepcopy(active_payload)
                cand["input"] = agg_input
                cand = sanitize_responses_payload(cand, drop_effort_tier=(recovery_stage >= 2))
                _STATS["retried_turn_limit_errors"] += 1
                _STATS["compacted_requests"] += 1
            elif recovery_stage == 1:
                cand = sanitize_responses_payload(active_payload, drop_effort_tier=False)
                _STATS["stateless_fallbacks_applied"] += 1
            else:
                # Stage 2: strict compatibility (drop service_tier='fast'/'priority', xhigh -> high)
                cand = sanitize_responses_payload(active_payload, drop_effort_tier=True)

            fp = json.dumps(cand, sort_keys=True, ensure_ascii=False)
            if fp not in tried_fingerprints:
                _STATS["invalid_request_recoveries"] += 1
                if is_resource_mismatch_text(err_text):
                    _STATS["resource_mismatches_caught"] += 1
                return cand
        return None

    async def schedule_transient_wait(is_rate_limit: bool, resp_hdrs: Any, err_msg: str, label: str) -> Tuple[bool, int]:
        nonlocal transient_retries
        if is_rate_limit:
            _STATS["rate_limits_caught"] += 1
            hint_s, _ = claude_engine.extract_retry_after_hint_s(resp_hdrs, err_msg)
            delay_s = min(max(0.5, hint_s or claude_engine.RATE_LIMIT_BASE_DELAY_S) + random.uniform(0.15, 0.6), claude_engine.RATE_LIMIT_MAX_DELAY_S)
            suggested_ra = max(1, int(round(delay_s)))
        else:
            delay_s = min(claude_engine.BACKOFF_BASE_MS / 1000.0 * (2 ** min(transient_retries, 3)) + random.uniform(0.1, 0.35), claude_engine.RATE_LIMIT_MAX_DELAY_S)
            suggested_ra = max(1, int(round(delay_s)))

        rem = claude_engine.MAX_RATE_LIMIT_WAIT_S - (time.monotonic() - retry_start)
        if transient_retries >= MAX_TRANSIENT_RETRIES or rem <= 0.2:
            return False, suggested_ra
        wait_s = min(delay_s, rem)
        if is_rate_limit:
            claude_engine.record_provider_cooldown(wait_s, spec.id)
        elif claude_engine.FIVE_XX_COOLDOWN_S > 0:
            claude_engine.record_provider_cooldown(min(claude_engine.FIVE_XX_COOLDOWN_S, 2.0), spec.id)
        transient_retries += 1
        claude_engine.log(f"{label}: retrying in {wait_s:.1f}s (attempt {transient_retries}/{MAX_TRANSIENT_RETRIES})  [{spec.id} · codex]")
        ok = await claude_engine._sleep_unless_disconnected(wait_s, request)
        return ok, suggested_ra

    while True:
        if not await claude_engine.wait_for_gate(request, provider_id=spec.id):
            _STATS["failed_requests"] += 1
            return Response(status_code=499)

        payload_bytes = json.dumps(active_payload).encode("utf-8")
        tried_fingerprints.add(json.dumps(active_payload, sort_keys=True, ensure_ascii=False))

        resp: Optional[httpx.Response] = None
        try:
            req = client.build_request("POST", upstream_url, content=payload_bytes, headers=headers)
            resp = await client.send(req, stream=True)
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            _STATS["transport_retries"] += 1
            should_retry, _ = await schedule_transient_wait(False, {}, f"{type(exc).__name__}: {exc}", f"upstream {type(exc).__name__}")
            if should_retry:
                continue
            _STATS["failed_requests"] += 1
            return JSONResponse(status_code=502, content={"error": {"type": "upstream_connection_error", "message": type(exc).__name__}})

        handed_off = False
        try:
            resp_headers = _clean_response_headers(resp.headers)
            ctype = resp.headers.get("content-type", "")

            if resp.status_code == 200 and "text/event-stream" in ctype.lower():
                prime = await _prime_responses_sse(resp, request)
                st = prime["status"]
                if st == "commit":
                    claude_engine.clear_provider_cooldown(spec.id)
                    if recovery_stage > 0 or transient_retries > 0 or normalized_fields:
                        _STATS["successful_recoveries"] += 1
                    handed_off = True
                    return StreamingResponse(
                        _stream_generator(
                            prime["resp"],
                            primed_chunks=prime["primed_chunks"],
                            remainder=prime["remainder"],
                            queue=prime["queue"],
                            task=prime["task"],
                            ping_interval=claude_engine.SSE_HEARTBEAT_INTERVAL_S or 15.0,
                        ),
                        status_code=200,
                        headers=resp_headers,
                        media_type="text/event-stream",
                    )
                if st == "client_disconnected":
                    return Response(status_code=499)
                if st == "recoverable_400":
                    cand = build_recovery_candidate(prime.get("error_message", ""))
                    if cand is not None:
                        active_payload = cand
                        claude_engine.log(f"SSE error matched recoverable format rule; applying stage {recovery_stage}  [{spec.id} · codex]")
                        await asyncio.sleep(RETRY_DELAY_MS / 1000.0)
                        continue
                    _STATS["failed_requests"] += 1
                    return JSONResponse(status_code=400, content={"error": prime.get("error_payload") or {"message": prime.get("error_message", "Invalid request")}}, headers=resp_headers)

                _STATS["stream_precommit_retries"] += 1
                is_rl = st == "retry_rate_limit"
                should_retry, suggested_ra = await schedule_transient_wait(
                    is_rl, resp.headers, prime.get("error_message", ""),
                    "rate limit SSE" if is_rl else "pre-commit SSE error",
                )
                if should_retry:
                    continue
                _STATS["failed_requests"] += 1
                if is_rl:
                    out_h = dict(resp_headers)
                    out_h.setdefault("retry-after", str(suggested_ra))
                    return JSONResponse(status_code=429, content={"error": prime.get("error_payload") or {"message": prime.get("error_message", "Rate limit"), "type": "rate_limit_error"}}, headers=out_h)
                return JSONResponse(status_code=502, content={"error": {"message": prime.get("error_message") or "Upstream stream failed before emitting output", "type": "proxy_error"}})

            if resp.status_code == 200:
                body = await resp.aread()
                await resp.aclose()
                parsed_body: Optional[Dict[str, Any]] = None
                try:
                    obj = json.loads(body.decode("utf-8", errors="replace"))
                    if isinstance(obj, dict):
                        parsed_body = obj
                except Exception:
                    pass

                if parsed_body is not None and (bool(parsed_body.get("error")) or parsed_body.get("status") == "failed"):
                    err_code, err_msg, err_obj = _extract_sse_error_fields(parsed_body, "")
                    if is_recoverable_400(400, err_msg) or is_recoverable_400(400, json.dumps(err_obj or {})):
                        cand = build_recovery_candidate(err_msg)
                        if cand is not None:
                            active_payload = cand
                            claude_engine.log(f"JSON 200 error matched recovery rule; stage {recovery_stage}  [{spec.id} · codex]")
                            await asyncio.sleep(RETRY_DELAY_MS / 1000.0)
                            continue
                    if _is_rate_limit_error(err_code, err_msg) or _is_transient_error(err_code, err_msg):
                        is_rl = _is_rate_limit_error(err_code, err_msg)
                        should_retry, suggested_ra = await schedule_transient_wait(
                            is_rl, resp.headers, err_msg, "Rate Limit / JSON" if is_rl else "JSON Error"
                        )
                        if should_retry:
                            continue
                        if is_rl:
                            _STATS["failed_requests"] += 1
                            return JSONResponse(status_code=429, content={"error": err_obj or {"message": err_msg, "type": "rate_limit_error"}}, headers={"retry-after": str(suggested_ra)})

                claude_engine.clear_provider_cooldown(spec.id)
                if recovery_stage > 0 or transient_retries > 0 or normalized_fields:
                    _STATS["successful_recoveries"] += 1
                _STATS["successful_requests"] += 1
                return Response(content=body, status_code=200, headers=resp_headers, media_type=resp.headers.get("content-type", "application/json"))

            err_bytes = await resp.aread()
            await resp.aclose()
            err_text = err_bytes.decode("utf-8", errors="ignore")

            if is_recoverable_400(resp.status_code, err_text):
                cand = build_recovery_candidate(err_text)
                if cand is not None:
                    active_payload = cand
                    claude_engine.log(f"HTTP 400 matched recovery rule; retrying with stage {recovery_stage}  [{spec.id} · codex]")
                    await asyncio.sleep(RETRY_DELAY_MS / 1000.0)
                    continue

            is_rl = resp.status_code == 429 or _is_rate_limit_error("", err_text)
            if resp.status_code in (429, 500, 502, 503, 504, 520, 521, 522, 524):
                should_retry, suggested_ra = await schedule_transient_wait(
                    is_rl, resp.headers, err_text, f"HTTP {resp.status_code}"
                )
                if should_retry:
                    continue
                if resp.status_code == 429 and not any(k.lower() == "retry-after" for k in resp_headers):
                    resp_headers["retry-after"] = str(suggested_ra)

            _STATS["failed_requests"] += 1
            return Response(
                content=err_bytes,
                status_code=resp.status_code,
                headers=resp_headers,
                media_type=resp.headers.get("content-type", "application/json"),
            )
        finally:
            if not handed_off and resp is not None and not resp.is_closed:
                await claude_engine.close_quietly(resp)
