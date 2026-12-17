"""
proxy.py -- Singular Universal Proxy serving multiple upstream AI providers
over Claude Code (/v1/messages) and Codex (/v1/responses, /v1/models).

Routing:
  * Path-prefixed:  /p/<provider>/v1/...  (e.g. /p/xingchi/v1/responses,
                                                /p/agentrouter/v1/messages)
  * Header-based:   X-Proxy-Provider: <name> or X-Proxy-Upstream: https://...
  * Unprefixed:     /v1/... routes to DEFAULT_PROVIDER (default: xingchi)
"""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import time
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse


def _load_env() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return
    try:
        with env_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip("\"'")
                if k:
                    os.environ.setdefault(k, v)
    except OSError:
        pass


_load_env()

import providers  # noqa: E402
providers.rebuild_registry()

import claude_engine  # noqa: E402
import codex_engine  # noqa: E402
import model_discovery  # noqa: E402

LISTEN_HOST = claude_engine.LISTEN_HOST
PORT = claude_engine.PORT

_CODEX_HTTP: dict[str, int] = {
    "http_requests": 0,
    "http_successful": 0,
    "http_failed": 0,
    "http_4xx": 0,
    "http_5xx": 0,
}

_PROVIDER_METRICS: dict[str, dict[str, Any]] = {}


def _pstat(provider_id: str) -> dict[str, Any]:
    key = (provider_id or "xingchi").lower()
    st = _PROVIDER_METRICS.get(key)
    if st is None:
        st = {
            "requests": 0,
            "ok": 0,
            "failed": 0,
            "http_4xx": 0,
            "http_5xx": 0,
            "latencies_ms": [],
            "recent_outcomes": [],
        }
        _PROVIDER_METRICS[key] = st
    return st


def _record_provider_hit(provider_id: str) -> None:
    _pstat(provider_id)["requests"] += 1


def _record_provider_done(provider_id: str, status_code: int, elapsed_s: float) -> None:
    st = _pstat(provider_id)
    ms = max(1, int(round(elapsed_s * 1000)))
    lats = st["latencies_ms"]
    lats.append(ms)
    if len(lats) > 40:
        del lats[: len(lats) - 40]
    outcomes = st["recent_outcomes"]
    if 200 <= status_code < 300:
        st["ok"] += 1
        outcomes.append({"ok": True, "ms": ms, "status": status_code})
    else:
        st["failed"] += 1
        if 400 <= status_code < 500:
            st["http_4xx"] += 1
        elif status_code >= 500:
            st["http_5xx"] += 1
        outcomes.append({"ok": False, "ms": ms, "status": status_code})
    if len(outcomes) > 24:
        del outcomes[: len(outcomes) - 24]


def _record_codex_duration(msg: str, elapsed_s: float) -> None:
    claude_engine.record_event(msg, seconds=elapsed_s)


def _record_codex_outcome(
    status_code: int,
    elapsed_s: float,
    model: str = "",
    error_body: bytes | str = "",
    provider_id: str = "xingchi",
) -> None:
    if model_discovery.observe_model_outcome(model, status_code, error_body, provider_id=provider_id):
        codex_engine.invalidate_models_cache(provider_id)
    _record_provider_done(provider_id, status_code, elapsed_s)
    if 200 <= status_code < 300:
        _CODEX_HTTP["http_successful"] += 1
        _record_codex_duration(f"non-stream response OK ({elapsed_s:.1f}s)  [{provider_id} · codex]", elapsed_s)
    elif 400 <= status_code < 500:
        _CODEX_HTTP["http_failed"] += 1
        _CODEX_HTTP["http_4xx"] += 1
        claude_engine.record_event(f"HTTP {status_code}  [{provider_id} · codex]")
    elif status_code >= 500:
        _CODEX_HTTP["http_failed"] += 1
        _CODEX_HTTP["http_5xx"] += 1
        claude_engine.record_event(f"HTTP {status_code}  [{provider_id} · codex]")


def _wrap_codex_stream(
    resp: StreamingResponse,
    started_at: float,
    model: str = "",
    provider_id: str = "xingchi",
) -> StreamingResponse:
    orig_iter = resp.body_iterator

    async def _tracked_iter() -> AsyncIterator[bytes | str]:
        frames = 0
        terminal = ""
        framer = claude_engine.SSEFramer()

        def inspect_frame(frame: str) -> None:
            nonlocal terminal
            event, _, _ = claude_engine.parse_frame(frame)
            if event in ("response.completed", "response.failed", "response.incomplete", "error"):
                terminal = event

        def stream_error() -> bytes:
            error = {
                "type": "error",
                "code": "upstream_stream_incomplete",
                "message": "Upstream stream ended before completion. Please retry.",
            }
            return b"\n\n" + claude_engine.encode_frame("event: error\ndata: " + json.dumps(error))

        try:
            async for chunk in orig_iter:
                frames += 1
                raw_bytes = chunk.encode("utf-8") if isinstance(chunk, str) else chunk
                for frame in framer.feed(raw_bytes):
                    inspect_frame(frame)
                yield chunk
            remainder = framer.flush()
            if remainder:
                inspect_frame(remainder)
            if not terminal:
                terminal = "upstream_stream_incomplete"
                yield stream_error()
        except httpx.HTTPError:
            terminal = "upstream_stream_incomplete"
            yield stream_error()
        except BaseException as exc:
            terminal = type(exc).__name__
            claude_engine.record_event(f"post-commit stream interrupted ({type(exc).__name__})  [{provider_id} · codex]")
            raise
        finally:
            elapsed = time.monotonic() - started_at
            if terminal == "response.completed":
                _CODEX_HTTP["http_successful"] += 1
                codex_engine._STATS["successful_requests"] += 1
                _record_provider_done(provider_id, 200, elapsed)
                if model_discovery.observe_model_outcome(model, 200, provider_id=provider_id):
                    codex_engine.invalidate_models_cache(provider_id)
                _record_codex_duration(f"stream complete: {frames} frames in {elapsed:.1f}s  [{provider_id} · codex]", elapsed)
            else:
                _CODEX_HTTP["http_failed"] += 1
                codex_engine._STATS["failed_requests"] += 1
                _record_provider_done(provider_id, 502, elapsed)
                if model_discovery.observe_model_outcome(model, 502, terminal or "disconnected", provider_id=provider_id):
                    codex_engine.invalidate_models_cache(provider_id)
                claude_engine.record_event(f"stream failed ({terminal or 'disconnected'})  [{provider_id} · codex]")

    return StreamingResponse(
        _tracked_iter(),
        status_code=resp.status_code,
        headers=dict(resp.headers),
        media_type=resp.media_type,
        background=resp.background,
    )


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    claude_engine._install_proactor_teardown_guard()
    try:
        yield
    finally:
        await claude_engine.close_shared_client()
        await codex_engine.close_http_client()


app = FastAPI(title="Universal AI Proxy", docs_url=None, redoc_url=None, lifespan=_lifespan)


def _is_codex_models_request(request: Request) -> bool:
    if "client_version" in request.query_params:
        return True
    ua = (request.headers.get("user-agent") or "").lower()
    if "codex" in ua or "opencode" in ua:
        return True
    lower_hdrs = {k.lower() for k in request.headers.keys()}
    return ("x-api-key" not in lower_hdrs) and ("anthropic-version" not in lower_hdrs)


def _provider_summary() -> list[dict[str, Any]]:
    default_id = providers.get_default_provider_id()
    out = []
    for pid, spec in providers.PROVIDERS.items():
        svc = model_discovery._service_health(pid)
        pm = _pstat(pid)
        lats = sorted(pm["latencies_ms"])
        avg_ms = int(round(sum(lats) / len(lats))) if lats else None
        p95_ms = lats[min(len(lats) - 1, int(len(lats) * 0.95))] if lats else None
        guards = ["5xx retry", "SSE prime", "turn compact"]
        if spec.unsupported_efforts:
            guards.append("effort map + 400 recovery")
        else:
            guards.append("stateless 400 recovery")
        if spec.static_dns_fallbacks:
            guards.append("DNS fallback")
        if spec.default_instructions:
            guards.append("default instructions")
        out.append({
            "id": pid,
            "label": spec.label,
            "upstream": spec.upstream_safe,
            "prefix": f"/p/{pid}",
            "default": pid == default_id,
            "enabled": providers.is_provider_enabled(pid),
            "health": svc.get("state", "unknown"),
            "last_status": svc.get("last_status"),
            "last_error": svc.get("last_error") or "",
            "requests": pm["requests"],
            "ok": pm["ok"],
            "failed": pm["failed"],
            "http_4xx": pm["http_4xx"],
            "http_5xx": pm["http_5xx"],
            "avg_ms": avg_ms,
            "p95_ms": p95_ms,
            "recent_outcomes": list(pm["recent_outcomes"]),
            "guards": guards,
        })
    return out


@app.get("/_health")
@app.get("/health")
async def health() -> JSONResponse:
    default_spec = providers.PROVIDERS[providers.get_default_provider_id()]
    return JSONResponse({
        "status": "ok",
        "proxy": "universal-proxy",
        "port": claude_engine.PORT,
        "listen": f"{claude_engine.LISTEN_HOST}:{claude_engine.PORT}",
        "upstream": default_spec.upstream_safe,
        "default_provider": default_spec.id,
        "force_active_all": providers.is_force_active_all(),
        "providers": _provider_summary(),
        "stream_mode": claude_engine.STREAM_MODE,
        "max_attempts": claude_engine.MAX_ATTEMPTS,
        "model_fallback": False,
        "claude": {
            "endpoint": "/v1/messages",
            "stream_mode": claude_engine.STREAM_MODE,
            "max_attempts": claude_engine.MAX_ATTEMPTS,
            "max_assistant_turns": claude_engine.MAX_ASSISTANT_TURNS,
            "compact_stride": claude_engine.COMPACT_STRIDE,
            "sse_heartbeat_s": claude_engine.SSE_HEARTBEAT_INTERVAL_S,
        },
        "codex": {
            "endpoint": "/v1/responses",
            "max_assistant_turns": codex_engine.MAX_ASSISTANT_TURNS,
            "preserve_recent": codex_engine.PRESERVE_RECENT_ASSISTANT_TURNS,
            "stats": codex_engine._STATS,
        },
    })


@app.get("/_stats")
async def stats() -> JSONResponse:
    c_stats = dict(claude_engine.STATS)
    codex_merged = {**codex_engine._STATS, **_CODEX_HTTP}
    codex_retries = (
        int(codex_engine._STATS.get("retried_turn_limit_errors", 0))
        + int(codex_engine._STATS.get("transport_retries", 0))
        + int(codex_engine._STATS.get("stream_precommit_retries", 0))
        + int(codex_engine._STATS.get("invalid_request_recoveries", 0))
    )
    default_spec = providers.PROVIDERS[providers.get_default_provider_id()]
    payload: dict[str, Any] = {
        **c_stats,
        "total_requests": c_stats.get("total_requests", 0) + _CODEX_HTTP["http_requests"],
        "successful_requests": c_stats.get("successful_requests", 0) + _CODEX_HTTP["http_successful"],
        "failed_requests": c_stats.get("failed_requests", 0) + _CODEX_HTTP["http_failed"],
        "retries": c_stats.get("retries", 0) + codex_retries,
        "upstream_4xx": c_stats.get("upstream_4xx", 0) + _CODEX_HTTP["http_4xx"],
        "upstream_5xx": c_stats.get("upstream_5xx", 0) + _CODEX_HTTP["http_5xx"],
        "uptime_seconds": round(time.time() - claude_engine._STARTED_AT, 1),
        "upstream": f"{len(providers.PROVIDERS)} providers ({default_spec.id} default)",
        "default_provider": default_spec.id,
        "force_active_all": providers.is_force_active_all(),
        "providers": _provider_summary(),
        "max_attempts": claude_engine.MAX_ATTEMPTS,
        "backoff_base_ms": claude_engine.BACKOFF_BASE_MS,
        "stream_mode": claude_engine.STREAM_MODE,
        "claude": c_stats,
        "codex": codex_merged,
    }
    if claude_engine._LAST_BLOCKED is not None:
        payload["last_content_blocked_at"] = claude_engine._LAST_BLOCKED.get("timestamp")
    return JSONResponse(payload)


@app.get("/_providers")
async def list_providers() -> JSONResponse:
    return JSONResponse({
        "default": providers.get_default_provider_id(),
        "force_active_all": providers.is_force_active_all(),
        "providers": _provider_summary(),
    })


@app.get("/_routing")
async def get_routing() -> JSONResponse:
    return JSONResponse({**providers.get_routing_state(), "providers": _provider_summary()})


@app.post("/_routing")
async def update_routing(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body."}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "Expected JSON object."}, status_code=400)

    changes: list[str] = []
    if "provider" in body and "enabled" in body:
        pid = str(body.get("provider") or "").strip()
        enabled = bool(body.get("enabled"))
        ok, err, _ = providers.set_provider_enabled(pid, enabled)
        if not ok:
            return JSONResponse({"ok": False, "error": err}, status_code=400)
        changes.append(f"{pid}={'enabled' if enabled else 'disabled'}")

    if "active_provider" in body and body.get("active_provider"):
        apid = str(body.get("active_provider") or "").strip()
        force_arg = bool(body["force_active_all"]) if "force_active_all" in body else None
        ok, err, _ = providers.set_active_provider(apid, force_all=force_arg)
        if not ok:
            return JSONResponse({"ok": False, "error": err}, status_code=400)
        changes.append(f"active={apid}")
        if force_arg is not None:
            changes.append(f"force_all={force_arg}")
    elif "force_active_all" in body:
        flag = bool(body.get("force_active_all"))
        providers.set_force_active_all(flag)
        changes.append(f"force_all={flag}")

    if changes:
        claude_engine.record_event(f"routing updated: {', '.join(changes)}  [gateway]")

    return JSONResponse({"ok": True, **providers.get_routing_state(), "providers": _provider_summary()})


@app.get("/_recovery")
async def recovery() -> JSONResponse:
    return JSONResponse(claude_engine.recovery_state())


@app.get("/_events")
async def events(after: int = 0, limit: int = 200) -> JSONResponse:
    return await claude_engine.events(after=after, limit=limit)


@app.get("/_models")
async def models_discovery(refresh: bool = False, provider: str = "") -> JSONResponse:
    pid = (provider or "").strip() or providers.get_default_provider_id()
    spec = providers.resolve_provider(pid)
    if spec is None:
        return JSONResponse({"status": "error", "upstream_error": f"Unknown provider '{pid}'."}, status_code=404)
    data = await model_discovery.discover_models(
        provider=spec,
        client_getter=claude_engine.get_shared_client,
        refresh=refresh,
    )
    data["available_providers"] = _provider_summary()
    return JSONResponse(data)


@app.post("/_models/verify")
async def verify_model(request: Request) -> JSONResponse:
    """Explicit user-triggered live verification for a single listed model."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body."}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"ok": False, "error": "Expected JSON object."}, status_code=400)

    pid = str(body.get("provider") or providers.get_default_provider_id()).strip()
    model = str(body.get("model") or "").strip()
    spec = providers.resolve_provider(pid)
    if spec is None:
        return JSONResponse({"ok": False, "error": f"Unknown provider '{pid}'."}, status_code=404)
    if not model:
        return JSONResponse({"ok": False, "error": "Missing model ID."}, status_code=400)

    creds = model_discovery._collect_credentials(spec)
    if not creds:
        return JSONResponse({"ok": False, "error": f"No API key configured for {spec.label}."}, status_code=400)
    _, secret = creds[0]

    endpoints = [str(e).lower() for e in (body.get("endpoints") or [])]
    low_m = model.lower()
    use_gemini_chat = "gemini" in endpoints or low_m.startswith("gemini")
    use_claude = not use_gemini_chat and (
        "anthropic" in endpoints or "messages" in endpoints or low_m.startswith("claude")
    ) and "openai" not in endpoints
    t0 = time.monotonic()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1", timeout=60.0) as local:
        if use_claude:
            resp = await local.post(
                f"/p/{spec.id}/v1/messages",
                headers={
                    "x-api-key": secret,
                    "Authorization": f"Bearer {secret}",
                    "anthropic-version": "2023-06-01",
                    "User-Agent": "claude-cli/2.1.326 (external, cli)",
                    "content-type": "application/json",
                },
                json={"model": model, "max_tokens": 128, "messages": [{"role": "user", "content": "Reply OK"}], "stream": True},
            )
            raw = await resp.aread()
            ok = 200 <= resp.status_code < 300 and (b"message_stop" in raw or b"content_block_delta" in raw)
        elif use_gemini_chat:
            resp = await local.post(
                f"/p/{spec.id}/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {secret}",
                    "User-Agent": "claude-cli/2.1.326 (external, cli)",
                    "content-type": "application/json",
                },
                json={"model": model, "max_tokens": 128, "messages": [{"role": "user", "content": "Reply OK"}], "stream": False},
            )
            raw = await resp.aread()
            ok = 200 <= resp.status_code < 300 and b'"choices"' in raw
        else:
            resp = await local.post(
                f"/p/{spec.id}/v1/responses",
                headers={
                    "Authorization": f"Bearer {secret}",
                    "User-Agent": "codex_cli_rs/0.150.0",
                    "content-type": "application/json",
                },
                json={
                    "model": model,
                    "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Reply OK"}]}],
                    "stream": True,
                },
            )
            raw = await resp.aread()
            ok = 200 <= resp.status_code < 300 and b"response.completed" in raw

    elapsed_ms = max(1, int(round((time.monotonic() - t0) * 1000)))
    err = "" if ok else model_discovery._extract_error_snippet(raw) or f"HTTP {resp.status_code}"
    return JSONResponse(
        {"ok": ok, "provider": spec.id, "model": model, "status": resp.status_code, "elapsed_ms": elapsed_ms, "error": err},
        status_code=200,
    )


@app.get("/_ui", response_class=HTMLResponse)
async def ui() -> HTMLResponse:
    return await claude_engine.ui()


@app.get("/")
async def root() -> JSONResponse:
    return JSONResponse({
        "status": "running",
        "proxy": "universal-proxy",
        "providers": _provider_summary(),
        "endpoints": [
            "/p/<provider>/v1/messages",
            "/p/<provider>/v1/responses",
            "/p/<provider>/v1/models",
            "/v1/messages",
            "/v1/responses",
            "/v1/models",
            "/_health",
            "/_stats",
            "/_providers",
            "/_recovery",
            "/_events",
            "/_models",
            "/_ui",
        ],
    })


async def _dispatch(request: Request, raw_path: str) -> Response:
    spec, norm_path, err, err_code, rerouted = providers.resolve_route_with_meta(raw_path, request.headers)
    if spec is None:
        if err_code == "provider_disabled":
            claude_engine.record_event(f"blocked disabled route /{raw_path}: {err}  [gateway]")
            return JSONResponse(
                {"type": "error", "error": {"type": "provider_disabled", "message": err or "Provider is disabled."}},
                status_code=503,
            )
        claude_engine.bump("local_404_responses")
        return JSONResponse(
            {"type": "error", "error": {"type": "not_found_error", "message": err or f"Unknown route /{raw_path}"}},
            status_code=404,
        )

    model_discovery.observe_auth_headers(request.headers, provider_id=spec.id)
    low_norm = norm_path.rstrip("/").lower()

    if request.method.upper() == "POST" and low_norm in ("v1/responses", "responses"):
        model = model_discovery.extract_model_from_body(await request.body())
        _CODEX_HTTP["http_requests"] += 1
        _record_provider_hit(spec.id)
        claude_engine.record_event(f"{request.method} /{norm_path} -> {spec.upstream_safe}/{norm_path}  [{spec.id} · codex]")
        started_at = time.monotonic()
        try:
            resp = await codex_engine.handle_responses(request, provider=spec, prefer_env_auth=rerouted)
        except httpx.HTTPError as exc:
            _CODEX_HTTP["http_failed"] += 1
            _CODEX_HTTP["http_5xx"] += 1
            codex_engine._STATS["failed_requests"] += 1
            _record_provider_done(spec.id, 502, time.monotonic() - started_at)
            if model_discovery.observe_model_outcome(model, 502, type(exc).__name__, provider_id=spec.id):
                codex_engine.invalidate_models_cache(spec.id)
            claude_engine.record_event(f"upstream connection failure ({type(exc).__name__})  [{spec.id} · codex]")
            return JSONResponse(status_code=502, content={"error": {"type": "upstream_connection_error", "message": type(exc).__name__}})
        except Exception as exc:
            _CODEX_HTTP["http_failed"] += 1
            _record_provider_done(spec.id, 502, time.monotonic() - started_at)
            if model_discovery.observe_model_outcome(model, 502, type(exc).__name__, provider_id=spec.id):
                codex_engine.invalidate_models_cache(spec.id)
            claude_engine.record_event(f"final failure ({type(exc).__name__})  [{spec.id} · codex]")
            raise
        if isinstance(resp, StreamingResponse) and 200 <= resp.status_code < 300:
            return _wrap_codex_stream(resp, started_at, model=model, provider_id=spec.id)
        err_body = getattr(resp, "body", b"") if resp.status_code >= 400 else b""
        _record_codex_outcome(resp.status_code, time.monotonic() - started_at, model=model, error_body=err_body, provider_id=spec.id)
        return resp

    if request.method.upper() == "GET" and low_norm in ("v1/models", "models"):
        if _is_codex_models_request(request):
            return await codex_engine.list_models(request, provider=spec, prefer_env_auth=rerouted)
        return await claude_engine.proxy(request, "v1/models", provider=spec, prefer_env_auth=rerouted)

    is_inference_call = low_norm in ("v1/messages", "v1/chat/completions") or (
        low_norm.startswith("v1beta/") and (":generatecontent" in low_norm or ":streamgeneratecontent" in low_norm)
    )
    model = model_discovery.extract_model_from_body(await request.body()) if is_inference_call else ""
    if not model and low_norm.startswith("v1beta/models/"):
        model = low_norm.split("v1beta/models/", 1)[1].split(":", 1)[0].strip()
    if is_inference_call:
        _record_provider_hit(spec.id)
    started_msg = time.monotonic()
    resp = await claude_engine.proxy(request, norm_path, provider=spec, prefer_env_auth=rerouted)
    if is_inference_call:
        err_body = getattr(resp, "body", b"") if resp.status_code >= 400 else b""
        _record_provider_done(spec.id, resp.status_code, time.monotonic() - started_msg)
        if model_discovery.observe_model_outcome(model, resp.status_code, err_body, provider_id=spec.id):
            codex_engine.invalidate_models_cache(spec.id)
    return resp


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def catch_all(request: Request, path: str) -> Response:
    return await _dispatch(request, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Universal AI Proxy (Multi-Provider Claude + Codex)")
    parser.add_argument("--host", default=claude_engine.DEFAULT_LISTEN_HOST)
    parser.add_argument("--port", type=int, default=claude_engine.PORT)
    args = parser.parse_args()
    claude_engine.LISTEN_HOST = args.host.strip() or claude_engine.DEFAULT_LISTEN_HOST
    claude_engine.PORT = args.port
    LISTEN_HOST, PORT = claude_engine.LISTEN_HOST, claude_engine.PORT

    import uvicorn
    claude_engine.log(f"Starting Universal Proxy on http://{LISTEN_HOST}:{PORT} ({len(providers.PROVIDERS)} providers)")
    uvicorn.run(app, host=LISTEN_HOST, port=PORT, timeout_keep_alive=600, log_level="warning", no_access_log=True)
