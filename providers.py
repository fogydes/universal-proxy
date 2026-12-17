"""
providers.py -- Provider registry and request routing for the Universal Proxy.

Routes each incoming request to its upstream provider by:
  1. Path prefix: ``/p/<provider>/...`` (aliases such as ``xc`` -> ``xingchi``)
  2. Request headers: ``X-Proxy-Upstream`` (explicit https/http base URL) or
     ``X-Proxy-Provider`` (registered provider ID or alias)
  3. Default provider (``DEFAULT_PROVIDER``, defaults to ``xingchi``)

Path normalization handles both ``/p/<provider>/v1/...`` and
``/p/<provider>/...`` cleanly so clients with or without a trailing ``/v1`` in
their configured base URL work without double ``/v1/v1`` segments.
"""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import json
import os
from pathlib import Path
import threading
from typing import Any, Mapping, Optional
from urllib.parse import urlsplit, urlunsplit


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    upstream: str
    upstream_safe: str
    upstream_host: str
    aliases: tuple[str, ...] = ()
    env_keys: tuple[str, ...] = ()
    catalog_files: tuple[str, ...] = ("custom-models.json",)
    static_dns_fallbacks: dict[str, tuple[str, ...]] | None = None
    unsupported_efforts: dict[str, str] | None = None
    fallback_models: tuple[dict[str, object], ...] = ()
    prefer_bearer_auth: bool = False
    default_instructions: str = ""


def _normalize_upstream(raw: str) -> tuple[str, str, str]:
    cleaned = (raw or "").strip().rstrip("/")
    # Strip trailing /v1 so callers specifying https://api.12zx.net/v1 don't get /v1/v1
    if cleaned.lower().endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    parsed = urlsplit(cleaned)
    host = (parsed.hostname or "").strip().lower()
    safe = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else cleaned
    return cleaned, safe, host


def _is_unsafe_dynamic_upstream(url: str) -> bool:
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return True
    host = (parsed.hostname or "").strip().lower()
    if host in ("", "localhost", "127.0.0.1", "::1", "0.0.0.0"):
        return True
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
        if ip.is_loopback or ip.is_unspecified or ip.is_link_local:
            return True
    except ValueError:
        pass
    return False


def _make_provider(
    *,
    id: str,
    label: str,
    upstream: str,
    aliases: tuple[str, ...] = (),
    env_keys: tuple[str, ...] = (),
    catalog_files: tuple[str, ...] = ("custom-models.json",),
    static_dns_fallbacks: Optional[dict[str, tuple[str, ...]]] = None,
    unsupported_efforts: Optional[dict[str, str]] = None,
    fallback_models: tuple[dict[str, object], ...] = (),
    prefer_bearer_auth: bool = False,
    default_instructions: str = "",
) -> ProviderSpec:
    norm, safe, host = _normalize_upstream(upstream)
    return ProviderSpec(
        id=id,
        label=label,
        upstream=norm,
        upstream_safe=safe,
        upstream_host=host,
        aliases=aliases,
        env_keys=env_keys,
        catalog_files=catalog_files,
        static_dns_fallbacks=static_dns_fallbacks,
        unsupported_efforts=unsupported_efforts,
        fallback_models=fallback_models,
        prefer_bearer_auth=prefer_bearer_auth,
        default_instructions=default_instructions,
    )


def build_registry() -> tuple[dict[str, ProviderSpec], dict[str, str], dict[str, tuple[str, ...]]]:
    """Build built-in + env-configured providers, alias map, and DNS fallbacks."""
    specs: list[ProviderSpec] = [
        _make_provider(
            id="xingchi",
            label="XingChi",
            upstream=os.environ.get("XINGCHI_UPSTREAM", "https://api.xingchiapi.com"),
            aliases=("xc",),
            env_keys=("XINGCHI_API_KEY", "XINGCHI_CODEX_API_KEY", "XINGCHI_API"),
            catalog_files=("custom-models.json",),
            fallback_models=(
                {"id": "gpt-6.3-astra", "object": "model", "context_window": 1048576},
                {"id": "gpt-6.1-sol", "object": "model", "context_window": 272000},
                {"id": "gpt-6-astra", "object": "model", "context_window": 272000},
                {"id": "gpt-5.5", "object": "model", "context_window": 272000},
            ),
        ),
        _make_provider(
            id="agentrouter",
            label="AgentRouter",
            upstream=os.environ.get("AGENTROUTER_UPSTREAM", "https://agentrouter.org"),
            aliases=("ar",),
            env_keys=("AGENTROUTER_API_KEY", "CODEX_GATEWAY_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
            catalog_files=("agentrouter-models.json", "custom-models.json"),
            static_dns_fallbacks={
                "agentrouter.org": ("8.214.160.125", "8.214.161.192"),
                "api.agentrouter.org": ("8.214.160.125", "8.214.161.192"),
                "ps.air-outer.com": ("8.214.160.125", "8.214.161.192"),
            },
            fallback_models=(
                {"id": "gpt-6-astra", "object": "model", "context_window": 272000},
                {"id": "gpt-6.2-sol", "object": "model", "context_window": 272000},
            ),
        ),
        _make_provider(
            id="adaption",
            label="Adaption",
            upstream=os.environ.get("ADAPTION_UPSTREAM", "https://api.prod.adaptionlabs.ai/api/v1"),
            aliases=("ad", "adapt"),
            env_keys=("ADAPTION_API_KEY", "ADAPTION_API"),
            catalog_files=(),
            prefer_bearer_auth=True,
            fallback_models=(
                {"id": "qwen4-35b-a3b", "object": "model", "context_window": 262144},
                {"id": "deepseek-v4.1-flash-1017", "object": "model", "context_window": 131072},
                {"id": "glm-5.2", "object": "model", "context_window": 200000},
                {"id": "glm-5.3-flash", "object": "model", "context_window": 200000},
                {"id": "qwen3.5-397b", "object": "model", "context_window": 262144},
                {"id": "gemma-4-31b-it", "object": "model", "context_window": 131072},
                {"id": "gemma-4-26b-a4b-it", "object": "model", "context_window": 131072},
                {"id": "nemotron-SEA-LION-v4.8-120b-a12b", "object": "model", "context_window": 131072},
                {"id": "qwen-SEA-LION-v5-397b-a17b-plus", "object": "model", "context_window": 131072},
            ),
        ),
        _make_provider(
            id="openminds",
            label="OpenMinds",
            upstream=os.environ.get("OPENMINDS_UPSTREAM", "https://openminds.one"),
            aliases=("om", "openmind"),
            env_keys=("OPENMINDS_API_KEY", "OPENMINDS_API"),
            catalog_files=(),
            prefer_bearer_auth=True,
            default_instructions="You are a helpful assistant.",
            fallback_models=(
                {"id": "gpt-6.1-sol", "object": "model", "context_window": 272000},
                {"id": "gpt-6-astra", "object": "model", "context_window": 272000},
                {"id": "gpt-6.3-astra", "object": "model", "context_window": 1048576},
            ),
        ),
    ]

    raw_custom = os.environ.get("PROVIDERS_JSON", os.environ.get("UNIVERSAL_PROVIDERS_JSON", "")).strip()
    if raw_custom:
        try:
            parsed = json.loads(raw_custom)
            items = parsed.items() if isinstance(parsed, dict) else []
            if isinstance(parsed, list):
                items = [(str(item.get("id", "")).strip(), item) for item in parsed if isinstance(item, dict)]
            for pid, cfg in items:
                if not pid or not isinstance(cfg, dict) or not cfg.get("upstream"):
                    continue
                specs.append(
                    _make_provider(
                        id=pid.lower(),
                        label=str(cfg.get("label") or pid),
                        upstream=str(cfg["upstream"]),
                        aliases=tuple(str(a).lower() for a in cfg.get("aliases", ()) if a),
                        env_keys=tuple(str(k) for k in cfg.get("env_keys", ()) if k),
                        catalog_files=tuple(str(c) for c in cfg.get("catalog_files", ("custom-models.json",))),
                        unsupported_efforts=dict(cfg["unsupported_efforts"])
                        if isinstance(cfg.get("unsupported_efforts"), dict)
                        else None,
                        prefer_bearer_auth=bool(cfg.get("prefer_bearer_auth", False)),
                        default_instructions=str(cfg.get("default_instructions") or ""),
                    )
                )
        except Exception:
            pass

    by_id: dict[str, ProviderSpec] = {}
    aliases: dict[str, str] = {}
    dns_fallbacks: dict[str, tuple[str, ...]] = {}
    for spec in specs:
        key = spec.id.lower()
        by_id[key] = spec
        aliases[key] = key
        for alias in spec.aliases:
            aliases[alias.lower()] = key
        if spec.static_dns_fallbacks:
            dns_fallbacks.update(spec.static_dns_fallbacks)
    return by_id, aliases, dns_fallbacks


PROVIDERS, PROVIDER_ALIASES, STATIC_DNS_FALLBACKS = build_registry()

_ROUTING_STATE_PATH = Path(__file__).resolve().parent / ".routing_state.json"
_ROUTING_LOCK = threading.RLock()
_RUNTIME_ROUTING: dict[str, Any] = {
    "active_provider": None,
    "disabled": set(),
    "force_active_all": False,
}


def _env_default_provider_id() -> str:
    raw = os.environ.get("DEFAULT_PROVIDER", "xingchi").strip().lower()
    resolved = PROVIDER_ALIASES.get(raw)
    if resolved and resolved in PROVIDERS:
        return resolved
    return next(iter(PROVIDERS), "xingchi")


def _can_persist_routing() -> bool:
    return not os.environ.get("PYTEST_CURRENT_TEST")


def _load_routing_state() -> None:
    if not _can_persist_routing():
        return
    try:
        if not _ROUTING_STATE_PATH.is_file():
            return
        raw = json.loads(_ROUTING_STATE_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return
        disabled = {
            PROVIDER_ALIASES.get(str(item).strip().lower(), "")
            for item in (raw.get("disabled_providers") or [])
        }
        disabled.discard("")
        # Never allow persisted state to disable every provider
        if len(disabled) >= len(PROVIDERS):
            disabled.clear()
        active_raw = str(raw.get("active_provider") or "").strip().lower()
        active_id = PROVIDER_ALIASES.get(active_raw)
        if active_id and active_id in PROVIDERS and active_id not in disabled:
            _RUNTIME_ROUTING["active_provider"] = active_id
        else:
            _RUNTIME_ROUTING["active_provider"] = None
        _RUNTIME_ROUTING["disabled"] = disabled
        _RUNTIME_ROUTING["force_active_all"] = bool(raw.get("force_active_all", False))
    except Exception:
        pass


def _save_routing_state() -> None:
    if not _can_persist_routing():
        return
    try:
        payload = {
            "active_provider": _RUNTIME_ROUTING.get("active_provider"),
            "disabled_providers": sorted(_RUNTIME_ROUTING.get("disabled") or set()),
            "force_active_all": bool(_RUNTIME_ROUTING.get("force_active_all", False)),
        }
        _ROUTING_STATE_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


_load_routing_state()


def get_default_provider_id() -> str:
    with _ROUTING_LOCK:
        disabled = _RUNTIME_ROUTING["disabled"]
        active = _RUNTIME_ROUTING.get("active_provider")
        if active and active in PROVIDERS and active not in disabled:
            return active
        env_def = _env_default_provider_id()
        if env_def in PROVIDERS and env_def not in disabled:
            return env_def
        for pid in PROVIDERS:
            if pid not in disabled:
                return pid
        return env_def


def is_provider_enabled(name: Optional[str]) -> bool:
    spec = resolve_provider(name)
    if spec is None:
        return False
    with _ROUTING_LOCK:
        return spec.id not in _RUNTIME_ROUTING["disabled"]


def is_force_active_all() -> bool:
    with _ROUTING_LOCK:
        return bool(_RUNTIME_ROUTING.get("force_active_all", False))


def get_routing_state() -> dict[str, Any]:
    with _ROUTING_LOCK:
        return {
            "active_provider": get_default_provider_id(),
            "env_default_provider": _env_default_provider_id(),
            "disabled_providers": sorted(_RUNTIME_ROUTING["disabled"]),
            "force_active_all": bool(_RUNTIME_ROUTING.get("force_active_all", False)),
        }


def set_provider_enabled(name: str, enabled: bool) -> tuple[bool, str, dict[str, Any]]:
    spec = resolve_provider(name)
    if spec is None:
        return False, f"Unknown provider '{name}'.", get_routing_state()
    with _ROUTING_LOCK:
        disabled: set[str] = _RUNTIME_ROUTING["disabled"]
        if enabled:
            disabled.discard(spec.id)
        else:
            enabled_others = [pid for pid in PROVIDERS if pid != spec.id and pid not in disabled]
            if not enabled_others:
                return False, "At least one provider must stay enabled.", get_routing_state()
            disabled.add(spec.id)
            if _RUNTIME_ROUTING.get("active_provider") == spec.id or get_default_provider_id() == spec.id:
                _RUNTIME_ROUTING["active_provider"] = enabled_others[0]
        _save_routing_state()
        return True, "", get_routing_state()


def set_active_provider(name: str, *, force_all: Optional[bool] = None) -> tuple[bool, str, dict[str, Any]]:
    spec = resolve_provider(name)
    if spec is None:
        return False, f"Unknown provider '{name}'.", get_routing_state()
    with _ROUTING_LOCK:
        _RUNTIME_ROUTING["disabled"].discard(spec.id)
        _RUNTIME_ROUTING["active_provider"] = spec.id
        if force_all is not None:
            _RUNTIME_ROUTING["force_active_all"] = bool(force_all)
        _save_routing_state()
        return True, "", get_routing_state()


def set_force_active_all(enabled: bool) -> dict[str, Any]:
    with _ROUTING_LOCK:
        _RUNTIME_ROUTING["force_active_all"] = bool(enabled)
        _save_routing_state()
        return get_routing_state()


def resolve_provider(name: Optional[str]) -> Optional[ProviderSpec]:
    if not name:
        return None
    canonical = PROVIDER_ALIASES.get(name.strip().lower())
    return PROVIDERS.get(canonical) if canonical else None


def normalize_api_path(raw_path: str) -> str:
    """Normalize leading slashes, duplicated v1/v1 prefixes, and root endpoints."""
    cleaned = (raw_path or "").strip().lstrip("/")
    while cleaned.lower().startswith("v1/v1/"):
        cleaned = cleaned[3:]
    low = cleaned.lower()
    if low == "v1/v1":
        cleaned = "v1"
    elif low in ("responses", "messages", "models", "chat/completions"):
        cleaned = f"v1/{cleaned}"
    return cleaned


def resolve_route_with_meta(
    request_path: str,
    headers: Optional[Mapping[str, str]] = None,
) -> tuple[Optional[ProviderSpec], str, Optional[str], str, bool]:
    """
    Resolve (provider, normalized_api_path, error_message, error_code, rerouted) for a request.
    """
    path = (request_path or "").strip().lstrip("/")
    lowered_hdrs = {k.lower(): v for k, v in (headers or {}).items()}
    force_all = is_force_active_all()

    # 1. Explicit /p/<provider>/<rest> path prefix
    if path.lower().startswith("p/"):
        parts = path.split("/", 2)
        pname = parts[1].strip() if len(parts) > 1 else ""
        rest = parts[2] if len(parts) > 2 else ""
        spec = resolve_provider(pname)
        if spec is None:
            return None, path, f"Unknown provider '{pname}'.", "not_found_error", False
        norm = normalize_api_path(rest)
        if force_all:
            active_spec = PROVIDERS[get_default_provider_id()]
            return active_spec, norm, None, "", active_spec.id != spec.id
        if not is_provider_enabled(spec.id):
            return None, norm, f"Provider '{spec.label}' ({spec.id}) is disabled.", "provider_disabled", False
        return spec, norm, None, "", False

    # 2. Explicit X-Proxy-Upstream header
    dyn_upstream = (lowered_hdrs.get("x-proxy-upstream") or "").strip()
    if dyn_upstream:
        if _is_unsafe_dynamic_upstream(dyn_upstream):
            return None, path, "Unsafe or invalid X-Proxy-Upstream URL.", "not_found_error", False
        norm, safe, host = _normalize_upstream(dyn_upstream)
        spec = ProviderSpec(
            id=f"custom:{host}",
            label=host,
            upstream=norm,
            upstream_safe=safe,
            upstream_host=host,
        )
        return spec, normalize_api_path(path), None, "", False

    # 3. Explicit X-Proxy-Provider header
    hdr_provider = (lowered_hdrs.get("x-proxy-provider") or "").strip()
    if hdr_provider:
        spec = resolve_provider(hdr_provider)
        if spec is None:
            return None, path, f"Unknown X-Proxy-Provider '{hdr_provider}'.", "not_found_error", False
        norm = normalize_api_path(path)
        if force_all:
            active_spec = PROVIDERS[get_default_provider_id()]
            return active_spec, norm, None, "", active_spec.id != spec.id
        if not is_provider_enabled(spec.id):
            return None, norm, f"Provider '{spec.label}' ({spec.id}) is disabled.", "provider_disabled", False
        return spec, norm, None, "", False

    # 4. Active / default provider
    active_id = get_default_provider_id()
    rerouted = active_id != _env_default_provider_id()
    return PROVIDERS[active_id], normalize_api_path(path), None, "", rerouted


def resolve_route(
    request_path: str,
    headers: Optional[Mapping[str, str]] = None,
) -> tuple[Optional[ProviderSpec], str, Optional[str]]:
    """
    Resolve (provider, normalized_api_path, error_message) for a request.
    """
    spec, norm, err, _, _ = resolve_route_with_meta(request_path, headers)
    return spec, norm, err


def resolve_provider_api_key(spec: ProviderSpec) -> str:
    """Resolve optional env fallback API key for a specific provider (strictly isolated)."""
    for var in spec.env_keys:
        val = (os.environ.get(var) or "").strip()
        if val:
            return val
    return ""


def rebuild_registry() -> None:
    """Refresh module-level registry maps (useful for tests modifying env)."""
    global PROVIDERS, PROVIDER_ALIASES, STATIC_DNS_FALLBACKS
    PROVIDERS, PROVIDER_ALIASES, STATIC_DNS_FALLBACKS = build_registry()
    with _ROUTING_LOCK:
        _RUNTIME_ROUTING["active_provider"] = None
        _RUNTIME_ROUTING["disabled"] = set()
        _RUNTIME_ROUTING["force_active_all"] = False
    _load_routing_state()
