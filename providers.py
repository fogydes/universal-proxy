"""
providers.py -- Provider registry and request routing for the Universal Proxy.

Routes each incoming request to its upstream provider by:
  1. Path prefix: ``/p/<provider>/...`` (aliases such as ``gpt`` -> ``12zx``)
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
from typing import Mapping, Optional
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
            id="12zx",
            label="12zx (GPT)",
            upstream=os.environ.get("ZX12_UPSTREAM", "https://api.12zx.net"),
            aliases=("gpt", "gpt-12zx", "zx12"),
            env_keys=("ZX12_API_KEY", "GPT_API_KEY"),
            catalog_files=("custom-models.json",),
            # Confirmed live: api.12zx.net rejects reasoning.effort='persistent' with HTTP 400 invalid_value.
            unsupported_efforts={"persistent": "xhigh"},
            fallback_models=(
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


def get_default_provider_id() -> str:
    raw = os.environ.get("DEFAULT_PROVIDER", "xingchi").strip().lower()
    return PROVIDER_ALIASES.get(raw, "xingchi")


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


def resolve_route(
    request_path: str,
    headers: Optional[Mapping[str, str]] = None,
) -> tuple[Optional[ProviderSpec], str, Optional[str]]:
    """
    Resolve (provider, normalized_api_path, error_message) for a request.
    """
    path = (request_path or "").strip().lstrip("/")
    lowered_hdrs = {k.lower(): v for k, v in (headers or {}).items()}

    # 1. Explicit /p/<provider>/<rest> path prefix
    if path.lower().startswith("p/"):
        parts = path.split("/", 2)
        pname = parts[1].strip() if len(parts) > 1 else ""
        rest = parts[2] if len(parts) > 2 else ""
        spec = resolve_provider(pname)
        if spec is None:
            return None, path, f"Unknown provider '{pname}'."
        return spec, normalize_api_path(rest), None

    # 2. Explicit X-Proxy-Upstream header
    dyn_upstream = (lowered_hdrs.get("x-proxy-upstream") or "").strip()
    if dyn_upstream:
        if _is_unsafe_dynamic_upstream(dyn_upstream):
            return None, path, "Unsafe or invalid X-Proxy-Upstream URL."
        norm, safe, host = _normalize_upstream(dyn_upstream)
        spec = ProviderSpec(
            id=f"custom:{host}",
            label=host,
            upstream=norm,
            upstream_safe=safe,
            upstream_host=host,
        )
        return spec, normalize_api_path(path), None

    # 3. Explicit X-Proxy-Provider header
    hdr_provider = (lowered_hdrs.get("x-proxy-provider") or "").strip()
    if hdr_provider:
        spec = resolve_provider(hdr_provider)
        if spec is None:
            return None, path, f"Unknown X-Proxy-Provider '{hdr_provider}'."
        return spec, normalize_api_path(path), None

    # 4. Default provider
    default_id = get_default_provider_id()
    return PROVIDERS[default_id], normalize_api_path(path), None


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
