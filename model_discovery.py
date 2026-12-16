"""
model_discovery.py -- Per-provider + unified model discovery & live health tracking.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Callable, Mapping, Optional

import httpx

import providers

CACHE_TTL_S = 60.0
_MAX_OBSERVED_KEYS = 4
_USER_AGENT = "claude-cli/2.1.326 (external, cli)"

_OBSERVED_KEYS_BY_PROVIDER: dict[str, list[str]] = {}
_CACHES: dict[str, dict[str, Any]] = {}
_CACHE_LOCKS: dict[int, asyncio.Lock] = {}

_SERVICE_HEALTH_BY_PROVIDER: dict[str, dict[str, Any]] = {}
_MODEL_HEALTH_BY_PROVIDER: dict[str, dict[str, dict[str, Any]]] = {}
_HEALTH_STATE_PATH: Path | None = Path(__file__).resolve().parent / "logs" / "health_state.json"
_HEALTH_STATE_LOADED = False
_HEALTH_TTL_S = 12 * 3600.0
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _clean_error_text(raw: str, limit: int = 180) -> str:
    txt = _HTML_TAG_RE.sub(" ", raw or "")
    txt = " ".join(txt.split())
    return txt[:limit]


def _save_health_state() -> None:
    path = _HEALTH_STATE_PATH
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "saved_at": time.time(),
            "service": _SERVICE_HEALTH_BY_PROVIDER,
            "models": _MODEL_HEALTH_BY_PROVIDER,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _load_health_state_once() -> None:
    global _HEALTH_STATE_LOADED
    if _HEALTH_STATE_LOADED:
        return
    _HEALTH_STATE_LOADED = True
    path = _HEALTH_STATE_PATH
    if path is None or not path.is_file():
        return
    try:
        raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        now = time.time()
        svc_map = raw.get("service") or {}
        if isinstance(svc_map, dict):
            for pid, sv in svc_map.items():
                if not isinstance(sv, dict):
                    continue
                ts = max(sv.get("last_ok_at") or 0.0, sv.get("last_error_at") or 0.0)
                if ts and (now - ts) <= _HEALTH_TTL_S:
                    _SERVICE_HEALTH_BY_PROVIDER[pid] = dict(sv)
        mod_map = raw.get("models") or {}
        if isinstance(mod_map, dict):
            for pid, entries in mod_map.items():
                if not isinstance(entries, dict):
                    continue
                kept: dict[str, dict[str, Any]] = {}
                for mid, mh in entries.items():
                    if not isinstance(mh, dict):
                        continue
                    ts = max(mh.get("last_ok_at") or 0.0, mh.get("last_error_at") or 0.0)
                    if ts and (now - ts) <= _HEALTH_TTL_S:
                        kept[mid] = dict(mh)
                if kept:
                    _MODEL_HEALTH_BY_PROVIDER[pid] = kept
    except Exception:
        pass


def _get_lock() -> asyncio.Lock:
    lid = id(asyncio.get_running_loop())
    lock = _CACHE_LOCKS.get(lid)
    if lock is None:
        lock = asyncio.Lock()
        _CACHE_LOCKS[lid] = lock
    return lock


def _default_service_health() -> dict[str, Any]:
    return {
        "state": "unknown",
        "last_status": None,
        "last_error": "",
        "last_ok_at": None,
        "last_error_at": None,
        "consecutive_5xx": 0,
    }


def _service_health(provider_id: str) -> dict[str, Any]:
    _load_health_state_once()
    key = (provider_id or "xingchi").lower()
    st = _SERVICE_HEALTH_BY_PROVIDER.get(key)
    if st is None:
        st = _default_service_health()
        _SERVICE_HEALTH_BY_PROVIDER[key] = st
    return st


def _model_health(provider_id: str) -> dict[str, dict[str, Any]]:
    _load_health_state_once()
    key = (provider_id or "xingchi").lower()
    mh = _MODEL_HEALTH_BY_PROVIDER.get(key)
    if mh is None:
        mh = {}
        _MODEL_HEALTH_BY_PROVIDER[key] = mh
    return mh


def extract_model_from_body(raw_body: bytes) -> str:
    if not raw_body or len(raw_body) > 8_388_608:
        return ""
    try:
        parsed = json.loads(raw_body)
        if isinstance(parsed, dict):
            val = parsed.get("model")
            return str(val).strip() if isinstance(val, str) else ""
    except Exception:
        pass
    return ""


def _extract_error_snippet(body: bytes) -> str:
    if not body:
        return ""
    text = body[:1024].decode("utf-8", errors="replace").strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict) and err.get("message"):
                return _clean_error_text(str(err["message"]), 180)
            if parsed.get("message"):
                return _clean_error_text(str(parsed["message"]), 180)
    except Exception:
        pass
    return _clean_error_text(text, 180)


def observe_model_outcome(
    model: str,
    status_code: int,
    error_body: bytes | str = "",
    *,
    provider_id: str = "xingchi",
) -> bool:
    """Record live inference status for a model under provider_id; return True if service state changed."""
    pid = (provider_id or "xingchi").lower()
    svc = _service_health(pid)
    mhealth = _model_health(pid)

    now = time.time()
    prev_state = svc["state"]
    err_text = _extract_error_snippet(error_body) if isinstance(error_body, (bytes, bytearray)) else str(error_body or "")[:180]
    model_id = (model or "").strip()

    if 200 <= status_code < 300:
        svc["state"] = "up"
        svc["last_status"] = status_code
        svc["last_error"] = ""
        svc["last_ok_at"] = now
        svc["consecutive_5xx"] = 0
        if model_id:
            prev = mhealth.get(model_id, {})
            mhealth[model_id] = {
                "status": "working",
                "last_status": status_code,
                "last_error": "",
                "last_ok_at": now,
                "last_error_at": prev.get("last_error_at"),
                "consecutive_failures": 0,
            }
    elif status_code >= 500:
        svc["state"] = "down"
        svc["last_status"] = status_code
        svc["last_error"] = err_text
        svc["last_error_at"] = now
        svc["consecutive_5xx"] = int(svc["consecutive_5xx"]) + 1
        if model_id:
            prev = mhealth.get(model_id, {})
            mhealth[model_id] = {
                "status": "down",
                "last_status": status_code,
                "last_error": err_text,
                "last_ok_at": prev.get("last_ok_at"),
                "last_error_at": now,
                "consecutive_failures": int(prev.get("consecutive_failures", 0)) + 1,
            }
    elif status_code in (400, 401, 403, 404, 429) and model_id:
        prev = mhealth.get(model_id, {})
        mhealth[model_id] = {
            "status": "paused" if status_code == 429 else "down",
            "last_status": status_code,
            "last_error": err_text,
            "last_ok_at": prev.get("last_ok_at"),
            "last_error_at": now,
            "consecutive_failures": int(prev.get("consecutive_failures", 0)) + 1,
        }

    _save_health_state()
    return svc["state"] != prev_state


def observe_auth_headers(headers: Mapping[str, str], *, provider_id: str = "xingchi") -> None:
    """Remember distinct client credentials per provider in memory (strictly isolated)."""
    token = ""
    auth = headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
    if not token:
        token = (headers.get("x-api-key") or "").strip()
    if not token or token.startswith("local-") or token == "dummy":
        return
    bucket = _OBSERVED_KEYS_BY_PROVIDER.setdefault((provider_id or "xingchi").lower(), [])
    if token in bucket:
        return
    bucket.insert(0, token)
    if len(bucket) > _MAX_OBSERVED_KEYS:
        del bucket[_MAX_OBSERVED_KEYS:]


def _read_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    try:
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip("\"'")
            if k and v:
                out[k] = v
    except OSError:
        pass
    return out


def _read_ccswitch_credentials(spec: providers.ProviderSpec) -> list[tuple[str, str]]:
    """Best-effort read-only lookup from local ~/.cc-switch/cc-switch.db for configured providers."""
    db_path = Path.home() / ".cc-switch" / "cc-switch.db"
    if not db_path.is_file():
        return []
    found: list[tuple[str, str]] = []
    exact_names = {spec.id.lower(), spec.label.lower(), *(a.lower() for a in spec.aliases)}
    host = (spec.upstream_host or "").lower()
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
        try:
            rows = conn.execute("SELECT name, settings_config, website_url FROM providers WHERE id != 'default'").fetchall()
        finally:
            conn.close()
        for name, raw_cfg, site in rows:
            try:
                cfg = json.loads(raw_cfg or "{}")
            except Exception:
                continue
            auth = cfg.get("auth") or {}
            env = cfg.get("env") or {}
            cfg_urls = " ".join([
                str(site or ""),
                str(env.get("ANTHROPIC_BASE_URL") or ""),
                str(cfg.get("config") or ""),
            ]).lower()
            host_match = bool(host and host in cfg_urls)
            name_match = (name or "").strip().lower() in exact_names
            if not (host_match or name_match):
                continue
            for cand in (auth.get("OPENAI_API_KEY"), env.get("ANTHROPIC_AUTH_TOKEN"), env.get("ANTHROPIC_API_KEY")):
                val = str(cand or "").strip()
                if val and not val.startswith("local-"):
                    found.append((f"ccswitch:{name or spec.id}", val))
    except Exception:
        pass
    return found


def _collect_credentials(spec: providers.ProviderSpec) -> list[tuple[str, str]]:
    seen: set[str] = set()
    creds: list[tuple[str, str]] = []

    def add(source: str, val: str) -> None:
        cleaned = (val or "").strip()
        if not cleaned or cleaned in seen:
            return
        seen.add(cleaned)
        creds.append((source, cleaned))

    for idx, key in enumerate(_OBSERVED_KEYS_BY_PROVIDER.get(spec.id.lower(), [])):
        add(f"runtime:{idx + 1}", key)

    for var in spec.env_keys:
        add(f"env:{var}", os.environ.get(var, ""))

    codex_env = _read_env_file(Path.home() / ".codex" / ".env")
    for var in spec.env_keys:
        add(f"codex_env:{var}", codex_env.get(var, ""))

    settings_path = Path.home() / ".claude" / "settings.json"
    if settings_path.is_file():
        try:
            data = json.loads(settings_path.read_text(encoding="utf-8", errors="replace"))
            env_map = data.get("env") or {}
            base_url = str(env_map.get("ANTHROPIC_BASE_URL") or "").lower()
            if spec.id.lower() in base_url or (spec.upstream_host and spec.upstream_host in base_url):
                for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
                    add(f"claude_settings:{var}", str(env_map.get(var) or ""))
        except Exception:
            pass

    for src, val in _read_ccswitch_credentials(spec):
        add(src, val)

    return creds


def _read_local_catalog(catalog_files: tuple[str, ...] = ("custom-models.json",)) -> dict[str, dict[str, Any]]:
    for filename in catalog_files:
        path = Path.home() / ".codex" / filename
        if not path.is_file():
            continue
        out: dict[str, dict[str, Any]] = {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            for item in raw.get("models") or []:
                if not isinstance(item, dict):
                    continue
                mid = str(item.get("slug") or item.get("id") or "").strip()
                if not mid:
                    continue
                out[mid] = {
                    "id": mid,
                    "display_name": item.get("display_name") or mid,
                    "context_window": item.get("context_window"),
                    "description": item.get("description") or "",
                }
            if out:
                return out
        except Exception:
            pass
    return {}


def _normalize_upstream_entry(item: Any) -> dict[str, Any] | None:
    if isinstance(item, str):
        mid = item.strip()
        return {"id": mid, "display_name": mid, "owned_by": "", "endpoints": [], "created": None} if mid else None
    if not isinstance(item, dict):
        return None
    mid = str(item.get("id") or item.get("slug") or item.get("name") or "").strip()
    if not mid:
        return None
    endpoints = item.get("supported_endpoint_types") or item.get("endpoints") or []
    if not isinstance(endpoints, list):
        endpoints = []
    return {
        "id": mid,
        "display_name": str(item.get("display_name") or mid),
        "owned_by": str(item.get("owned_by") or ""),
        "endpoints": [str(ep) for ep in endpoints if ep],
        "created": item.get("created"),
        "context_window": item.get("context_window"),
    }


def _extract_models_list(payload: Any) -> list[dict[str, Any]]:
    raw_items: list[Any] = []
    if isinstance(payload, dict):
        if isinstance(payload.get("data"), list):
            raw_items = payload["data"]
        elif isinstance(payload.get("models"), list):
            raw_items = payload["models"]
    elif isinstance(payload, list):
        raw_items = payload
    out: list[dict[str, Any]] = []
    for item in raw_items:
        norm = _normalize_upstream_entry(item)
        if norm:
            out.append(norm)
    return out


def _reset_cache_for_tests() -> None:
    global _HEALTH_STATE_PATH, _HEALTH_STATE_LOADED
    _CACHES.clear()
    _OBSERVED_KEYS_BY_PROVIDER.clear()
    _MODEL_HEALTH_BY_PROVIDER.clear()
    _SERVICE_HEALTH_BY_PROVIDER.clear()
    _HEALTH_STATE_PATH = None
    _HEALTH_STATE_LOADED = True


def _annotate_payload(payload: dict[str, Any], cached: bool, provider_id: str) -> dict[str, Any]:
    svc = _service_health(provider_id)
    mhealth = _model_health(provider_id)
    out = copy.deepcopy(payload)
    out["cached"] = cached
    svc_state = svc.get("state", "unknown")
    svc_err_at = svc.get("last_error_at") or 0.0
    svc_status = svc.get("last_status")

    rank = {"working": 0, "down": 1, "paused": 1, "listed": 2, "service_down": 3, "catalog": 4}
    working_count = 0
    failing_count = 0
    annotated: list[dict[str, Any]] = []
    for idx, m in enumerate(out.get("models") or []):
        item = dict(m)
        mid = item.get("id", "")
        src = item.get("source", "upstream")
        mh = mhealth.get(mid)
        if mh:
            ok_at = mh.get("last_ok_at") or 0.0
            err_at = mh.get("last_error_at") or 0.0
            if mh.get("status") == "working" and ok_at >= err_at:
                if svc_state == "down" and svc_err_at > ok_at:
                    item["health_status"] = "service_down"
                    item["health_detail"] = f"HTTP {svc_status}" if svc_status else "outage"
                    failing_count += 1
                else:
                    item["health_status"] = "working"
                    item["health_detail"] = f"HTTP {mh.get('last_status', 200)}"
                    working_count += 1
            else:
                item["health_status"] = mh.get("status", "down")
                item["health_detail"] = f"HTTP {mh.get('last_status')}" if mh.get("last_status") else ""
                item["health_error"] = mh.get("last_error") or ""
                failing_count += 1
        elif src in ("upstream", "both"):
            if svc_state == "down":
                item["health_status"] = "service_down"
                item["health_detail"] = f"HTTP {svc_status}" if svc_status else "outage"
                failing_count += 1
            else:
                item["health_status"] = "listed"
                item["health_detail"] = ""
        else:
            item["health_status"] = "catalog"
            item["health_detail"] = ""
        item.setdefault("provider", provider_id)
        item["_order"] = idx
        annotated.append(item)

    annotated.sort(key=lambda x: (rank.get(x["health_status"], 9), x["_order"]))
    for item in annotated:
        item.pop("_order", None)

    out["models"] = annotated
    out["working_count"] = working_count
    out["failing_count"] = failing_count
    out["service_health"] = dict(svc)
    return out


async def discover_models(
    *,
    provider: Optional[providers.ProviderSpec] = None,
    upstream: str = "",
    upstream_safe: str = "",
    client_getter: Callable[[], httpx.AsyncClient],
    refresh: bool = False,
) -> dict[str, Any]:
    spec = provider or providers.PROVIDERS[providers.get_default_provider_id()]
    eff_upstream = upstream or spec.upstream
    eff_safe = upstream_safe or spec.upstream_safe
    cache_entry = _CACHES.setdefault(spec.id, {"checked_at": 0.0, "payload": None})

    now = time.time()
    if not refresh and cache_entry["payload"] is not None and (now - cache_entry["checked_at"]) < CACHE_TTL_S:
        return _annotate_payload(cache_entry["payload"], cached=True, provider_id=spec.id)

    async with _get_lock():
        now = time.time()
        if not refresh and cache_entry["payload"] is not None and (now - cache_entry["checked_at"]) < CACHE_TTL_S:
            return _annotate_payload(cache_entry["payload"], cached=True, provider_id=spec.id)

        creds = _collect_credentials(spec)
        local_catalog = _read_local_catalog(spec.catalog_files)
        upstream_models: dict[str, dict[str, Any]] = {}
        upstream_status: int | None = None
        upstream_error = ""
        used_sources: list[str] = []

        if not creds:
            upstream_error = f"No {spec.label} API key found in env, ~/.codex/.env, CC Switch, or live traffic yet."
        else:
            client = client_getter()
            url = f"{eff_upstream.rstrip('/')}/v1/models"
            for source, secret in creds[:3]:
                for attempt in range(5):
                    req = client.build_request(
                        "GET",
                        url,
                        headers={
                            "Authorization": f"Bearer {secret}",
                            "x-api-key": secret,
                            "anthropic-version": "2023-06-01",
                            "User-Agent": _USER_AGENT,
                            "accept-encoding": "identity",
                        },
                    )
                    resp: httpx.Response | None = None
                    retryable = False
                    try:
                        resp = await client.send(req, stream=False)
                        body = await resp.aread()
                        upstream_status = resp.status_code
                        if resp.status_code == 200:
                            used_sources.append(source)
                            parsed = json.loads(body.decode("utf-8", errors="replace"))
                            for entry in _extract_models_list(parsed):
                                existing = upstream_models.get(entry["id"])
                                if existing is None:
                                    upstream_models[entry["id"]] = entry
                                elif entry.get("endpoints") and not existing.get("endpoints"):
                                    existing["endpoints"] = entry["endpoints"]
                        elif resp.status_code in (502, 503, 504) and attempt < 4:
                            retryable = True
                            msg = _clean_error_text(body.decode("utf-8", errors="replace"), 180)
                            if not used_sources:
                                upstream_error = f"HTTP {resp.status_code}: {msg}" if msg else f"HTTP {resp.status_code}"
                        else:
                            msg = _clean_error_text(body.decode("utf-8", errors="replace"), 180)
                            if not used_sources:
                                upstream_error = f"HTTP {resp.status_code}: {msg}" if msg else f"HTTP {resp.status_code}"
                    except Exception as exc:
                        if attempt < 4:
                            retryable = True
                        elif not used_sources:
                            upstream_error = f"{type(exc).__name__}: {exc}".strip(": ")
                    finally:
                        if resp is not None:
                            try:
                                await resp.aclose()
                            except Exception:
                                pass
                    if not retryable:
                        break
                    await asyncio.sleep(0.2 * (attempt + 1))

        if not used_sources and cache_entry["payload"] is not None:
            for pm in (cache_entry["payload"].get("models") or []):
                if pm.get("source") in ("upstream", "both"):
                    upstream_models[pm["id"]] = pm

        merged: list[dict[str, Any]] = []
        for mid, entry in upstream_models.items():
            cat = local_catalog.get(mid)
            merged.append({
                "id": mid,
                "provider": spec.id,
                "display_name": entry.get("display_name") or (cat["display_name"] if cat else mid),
                "owned_by": entry.get("owned_by") or "",
                "endpoints": entry.get("endpoints") or [],
                "context_window": entry.get("context_window") or (cat["context_window"] if cat else None),
                "description": cat["description"] if cat else "",
                "created": entry.get("created"),
                "source": "both" if cat else "upstream",
            })

        for mid, cat in local_catalog.items():
            if mid in upstream_models:
                continue
            merged.append({
                "id": mid,
                "provider": spec.id,
                "display_name": cat["display_name"],
                "owned_by": "",
                "endpoints": ["codex-catalog"],
                "context_window": cat.get("context_window"),
                "description": cat.get("description") or "",
                "created": None,
                "source": "local_catalog",
            })

        status = "ok" if used_sources else ("no_key" if not creds else "error")
        payload: dict[str, Any] = {
            "status": status,
            "provider": spec.id,
            "provider_label": spec.label,
            "upstream": eff_safe,
            "upstream_status": upstream_status,
            "upstream_error": "" if used_sources else upstream_error,
            "checked_at": round(time.time(), 1),
            "ttl_seconds": int(CACHE_TTL_S),
            "cached": False,
            "credential_sources": used_sources or [s for s, _ in creds[:1]],
            "upstream_count": len(upstream_models),
            "local_catalog_count": len(local_catalog),
            "catalog_file": spec.catalog_files[0] if local_catalog else "",
            "models": merged,
        }
        cache_entry["checked_at"] = time.time()
        cache_entry["payload"] = payload
        return _annotate_payload(payload, cached=False, provider_id=spec.id)
