import asyncio
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import claude_engine as ce  # noqa: E402
import codex_engine as xe  # noqa: E402
import model_discovery as md  # noqa: E402
import providers  # noqa: E402
import proxy as p  # noqa: E402


class _FakeResp:
    def __init__(self, status_code: int, headers: dict[str, str], chunks: list[bytes]) -> None:
        self.status_code = status_code
        self.headers = httpx.Headers(headers)
        self._chunks = chunks
        self.is_closed = False

    async def aread(self) -> bytes:
        return b"".join(self._chunks)

    async def aiter_bytes(self):
        for c in self._chunks:
            yield c

    async def aiter_raw(self):
        for c in self._chunks:
            yield c

    async def aclose(self) -> None:
        self.is_closed = True


class _FakeClient:
    def __init__(self, script: list[tuple[int, dict[str, str], list[bytes]]]) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []
        self.is_closed = False

    def build_request(self, method: str, url: str, headers=None, content=None, params=None):
        body = content or b""
        self.requests.append({"method": method, "url": url, "headers": dict(headers or {}), "body": body})
        return httpx.Request(method, url, headers=headers, content=body)

    async def send(self, request: httpx.Request, stream: bool = False):
        status, hdrs, chunks = self.script.pop(0)
        return _FakeResp(status, hdrs, chunks)

    async def aclose(self) -> None:
        self.is_closed = True


def _valid_claude_sse(text: str = "ok") -> list[bytes]:
    return [
        'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-opus-5","stop_reason":null,"usage":{"input_tokens":1,"output_tokens":0}}}\n\n'.encode(),
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'.encode(),
        f'event: content_block_delta\ndata: {{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"{text}"}}}}\n\n'.encode(),
        'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n'.encode(),
        'event: message_stop\ndata: {"type":"message_stop"}\n\n'.encode(),
    ]


@pytest.fixture(autouse=True)
def _reset_state():
    ce.reset_cooldown_state()
    xe.reset_models_cache_for_tests()
    md._reset_cache_for_tests()
    p._PROVIDER_METRICS.clear()
    providers.rebuild_registry()
    yield
    providers.rebuild_registry()


def test_unified_health_providers_and_stats() -> None:
    client = TestClient(p.app)
    r = client.get("/_health")
    assert r.status_code == 200
    d = r.json()
    assert d["proxy"] == "universal-proxy"
    assert d["model_fallback"] is False
    pids = {item["id"] for item in d["providers"]}
    assert {"xingchi", "agentrouter", "adaption", "openminds"} <= pids
    assert "12zx" not in pids

    pr = client.get("/_providers")
    assert pr.status_code == 200
    assert pr.json()["default"] == "xingchi"

    s = client.get("/_stats")
    assert s.status_code == 200
    assert "codex" in s.json() and "claude" in s.json()


def test_multi_provider_prefix_and_header_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cl = _FakeClient([
        (200, {"content-type": "text/event-stream"}, _valid_claude_sse("from-ar")),
    ])
    monkeypatch.setattr(ce, "_SHARED_CLIENT", fake_cl)

    ok_sse = b'data: {"type":"response.created","response":{"id":"r1"}}\n\ndata: {"type":"response.completed","response":{"id":"r1"}}\n\n'
    fake_codex = _FakeClient([
        (200, {"content-type": "text/event-stream"}, [ok_sse]),
        (200, {"content-type": "text/event-stream"}, [ok_sse]),
    ])
    monkeypatch.setattr(xe, "_HTTP_CLIENT", fake_codex)

    client = TestClient(p.app)

    r1 = client.post(
        "/p/agentrouter/v1/messages",
        headers={"authorization": "Bearer sk-ar"},
        json={"model": "claude-opus-5", "max_tokens": 16, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r1.status_code == 200
    assert fake_cl.requests[0]["url"] == "https://agentrouter.org/v1/messages"

    r2 = client.post(
        "/p/xingchi/v1/responses",
        headers={"authorization": "Bearer sk-xc"},
        json={"model": "gpt-6.3-astra", "input": [], "stream": True},
    )
    assert r2.status_code == 200
    assert fake_codex.requests[0]["url"] == "https://api.xingchiapi.com/v1/responses"

    r3 = client.post(
        "/v1/responses",
        headers={"authorization": "Bearer sk-dyn", "X-Proxy-Upstream": "https://relay.example.com/v1"},
        json={"model": "gpt-6.3-astra", "input": [], "stream": True},
    )
    assert r3.status_code == 200
    assert fake_codex.requests[1]["url"] == "https://relay.example.com/v1/responses"


def test_adaption_provider_routing_and_bearer_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADAPTION_API_KEY", "pt_live_env_adaption")
    providers.rebuild_registry()

    fake_cl = _FakeClient([
        (200, {"content-type": "text/event-stream"}, _valid_claude_sse("from-adaption")),
    ])
    monkeypatch.setattr(ce, "_SHARED_CLIENT", fake_cl)

    ok_sse = b'data: {"type":"response.created","response":{"id":"r_ad"}}\n\ndata: {"type":"response.completed","response":{"id":"r_ad"}}\n\n'
    fake_codex = _FakeClient([
        (200, {"content-type": "text/event-stream"}, [ok_sse]),
    ])
    monkeypatch.setattr(xe, "_HTTP_CLIENT", fake_codex)

    client = TestClient(p.app)

    r_msg = client.post(
        "/p/adaption/v1/messages",
        headers={"x-api-key": "local-dummy"},
        json={"model": "qwen4-35b-a3b", "max_tokens": 16, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_msg.status_code == 200
    assert b"from-adaption" in r_msg.content
    assert fake_cl.requests[0]["url"] == "https://api.prod.adaptionlabs.ai/api/v1/messages"
    low_hdrs = {k.lower(): v for k, v in fake_cl.requests[0]["headers"].items()}
    assert low_hdrs.get("authorization") == "Bearer pt_live_env_adaption"

    r_resp = client.post(
        "/p/ad/v1/responses",
        json={"model": "qwen4-35b-a3b", "input": [], "stream": True},
    )
    assert r_resp.status_code == 200
    assert fake_codex.requests[0]["url"] == "https://api.prod.adaptionlabs.ai/api/v1/responses"
    cx_hdrs = {k.lower(): v for k, v in fake_codex.requests[0]["headers"].items()}
    assert cx_hdrs.get("authorization") == "Bearer pt_live_env_adaption"


def test_openminds_provider_injects_default_instructions_and_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENMINDS_API_KEY", "sk-om-test-env")
    providers.rebuild_registry()

    ok_sse = b'data: {"type":"response.created","response":{"id":"r_om"}}\n\ndata: {"type":"response.completed","response":{"id":"r_om"}}\n\n'
    fake_codex = _FakeClient([
        (200, {"content-type": "text/event-stream"}, [ok_sse]),
        (200, {"content-type": "text/event-stream"}, [ok_sse]),
    ])
    monkeypatch.setattr(xe, "_HTTP_CLIENT", fake_codex)

    client = TestClient(p.app)

    r1 = client.post(
        "/p/openminds/v1/responses",
        json={"model": "gpt-6.1-sol", "input": [], "stream": True},
    )
    assert r1.status_code == 200
    assert fake_codex.requests[0]["url"] == "https://openminds.one/v1/responses"
    sent1 = json.loads(fake_codex.requests[0]["body"])
    assert sent1["instructions"] == "You are a helpful assistant."
    assert {k.lower(): v for k, v in fake_codex.requests[0]["headers"].items()}.get("authorization") == "Bearer sk-om-test-env"

    r2 = client.post(
        "/p/om/v1/responses",
        headers={"authorization": "Bearer sk-om-explicit"},
        json={"model": "gpt-6-astra", "instructions": "Custom Codex prompt", "input": [], "stream": True},
    )
    assert r2.status_code == 200
    sent2 = json.loads(fake_codex.requests[1]["body"])
    assert sent2["instructions"] == "Custom Codex prompt"
    assert {k.lower(): v for k, v in fake_codex.requests[1]["headers"].items()}.get("authorization") == "Bearer sk-om-explicit"


def test_claude_messages_502_recovery_and_turn_compaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ce, "BACKOFF_BASE_MS", 1)
    monkeypatch.setattr(ce, "FIVE_XX_COOLDOWN_S", 0.0)
    monkeypatch.setattr(ce, "MAX_ASSISTANT_TURNS", 2)
    monkeypatch.setattr(ce, "COMPACT_STRIDE", 1)

    fake = _FakeClient([
        (502, {"content-type": "application/json"}, [b'{"error":"bad gateway"}']),
        (200, {"content-type": "text/event-stream"}, _valid_claude_sse("xc-ok")),
    ])
    monkeypatch.setattr(ce, "_SHARED_CLIENT", fake)

    messages = []
    for i in range(4):
        messages.append({"role": "user", "content": f"user turn {i}"})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": f"reply {i}"}]})
    messages.append({"role": "user", "content": "latest question"})

    r = TestClient(p.app).post(
        "/p/xingchi/v1/messages",
        headers={"authorization": "Bearer sk-xc-test"},
        json={"model": "claude-opus-4-6", "max_tokens": 16, "stream": True, "messages": messages},
    )
    assert r.status_code == 200
    assert b"xc-ok" in r.content
    assert len(fake.requests) == 2
    sent = json.loads(fake.requests[0]["body"])
    assert sum(1 for m in sent["messages"] if m["role"] == "assistant") <= 2


def test_custom_relay_effort_normalized_and_400_format_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(xe, "RETRY_DELAY_MS", 1)
    monkeypatch.setattr(ce, "BACKOFF_BASE_MS", 1)
    monkeypatch.setenv(
        "PROVIDERS_JSON",
        json.dumps({"myrelay": {"upstream": "https://relay.example.com", "unsupported_efforts": {"persistent": "xhigh"}}}),
    )
    providers.rebuild_registry()

    bad_400 = json.dumps({
        "error": {
            "code": "invalid_value",
            "message": "客户端发来的请求格式有误，请升级客户端或新开对话后重试。",
            "type": "invalid_request_error",
        }
    }).encode("utf-8")
    ok_sse = b'data: {"type":"response.created","response":{"id":"r_ok"}}\n\ndata: {"type":"response.completed","response":{"id":"r_ok"}}\n\n'
    fake = _FakeClient([
        (400, {"content-type": "application/json"}, [bad_400]),
        (200, {"content-type": "text/event-stream"}, [ok_sse]),
    ])
    monkeypatch.setattr(xe, "_HTTP_CLIENT", fake)

    r = TestClient(p.app).post(
        "/p/myrelay/v1/responses",
        headers={"authorization": "Bearer sk-relay-test"},
        json={
            "model": "gpt-6.3-astra",
            "previous_response_id": "resp_stale",
            "reasoning": {"effort": "persistent"},
            "service_tier": "fast",
            "input": [
                {"type": "message", "id": "msg_1", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAAAABstale"},
                {"type": "message", "id": "msg_2", "role": "user", "content": [{"type": "input_text", "text": "go"}]},
            ],
            "stream": True,
        },
    )
    assert r.status_code == 200
    assert b"response.completed" in r.content
    assert len(fake.requests) == 2

    first_sent = json.loads(fake.requests[0]["body"])
    assert first_sent["reasoning"]["effort"] == "xhigh"
    low_hdrs = [k.lower() for k in fake.requests[0]["headers"]]
    assert len(low_hdrs) == len(set(low_hdrs)), "Duplicate case-variant headers trigger relay 400"

    retry_sent = json.loads(fake.requests[1]["body"])
    assert "previous_response_id" not in retry_sent
    assert all(item.get("type") != "reasoning" for item in retry_sent["input"])
    assert all("id" not in item for item in retry_sent["input"])


def test_nginx_503_and_agentrouter_resource_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(xe, "RETRY_DELAY_MS", 1)
    monkeypatch.setattr(ce, "BACKOFF_BASE_MS", 1)
    monkeypatch.setattr(ce, "FIVE_XX_COOLDOWN_S", 0.0)

    nginx_503 = b"<html><title>503 Service Temporarily Unavailable</title>nginx/1.28.3</html>"
    ar_mismatch = b'{"error":{"message":"The requested item was created under a different **** OpenAI resource."}}'
    ok_sse = b'data: {"type":"response.created","response":{"id":"r_2"}}\n\ndata: {"type":"response.completed","response":{"id":"r_2"}}\n\n'
    fake = _FakeClient([
        (503, {"content-type": "text/html"}, [nginx_503]),
        (400, {"content-type": "application/json"}, [ar_mismatch]),
        (200, {"content-type": "text/event-stream"}, [ok_sse]),
    ])
    monkeypatch.setattr(xe, "_HTTP_CLIENT", fake)

    r = TestClient(p.app).post(
        "/p/agentrouter/v1/responses",
        headers={"authorization": "Bearer sk-ar-test"},
        json={
            "model": "gpt-6-astra",
            "previous_response_id": "resp_other",
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hello"}]}],
            "stream": True,
        },
    )
    assert r.status_code == 200
    assert len(fake.requests) == 3
    assert "previous_response_id" not in json.loads(fake.requests[2]["body"])


@pytest.mark.parametrize("terminal", ["response.completed", "response.failed", "response.incomplete", "error", "mid_stream_eof"])
def test_codex_stream_outcome_requires_completion(monkeypatch: pytest.MonkeyPatch, terminal: str) -> None:
    if terminal == "mid_stream_eof":
        data = b'data: {"type":"response.created"}\n\ndata: {"type":"response.output_text.delta","delta":"partial"}\n\n'
    else:
        data = b'data: {"type":"response.created"}\n\ndata: {"type":"response.output_text.delta","delta":"hi"}\n\n'
        data += f'data: {{"type":"{terminal}"}}\n\n'.encode()
    fake = _FakeClient([(200, {"content-type": "text/event-stream"}, [data[:25], data[25:]])])
    monkeypatch.setattr(xe, "_HTTP_CLIENT", fake)
    before = dict(p._CODEX_HTTP)
    engine_before = dict(xe._STATS)
    response = TestClient(p.app).post("/p/xingchi/v1/responses", json={"model": "gpt-6.3-astra", "input": [], "stream": True})
    success = terminal == "response.completed"
    assert p._CODEX_HTTP["http_successful"] - before["http_successful"] == int(success)
    assert p._CODEX_HTTP["http_failed"] - before["http_failed"] == int(not success)
    assert xe._STATS["successful_requests"] - engine_before["successful_requests"] == int(success)
    assert xe._STATS["failed_requests"] - engine_before["failed_requests"] == int(not success)
    if terminal == "mid_stream_eof":
        assert b"upstream_stream_incomplete" in response.content
    else:
        assert response.content == data
    assert len(fake.requests) == 1


def test_codex_precommit_empty_stream_retries_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ce, "BACKOFF_BASE_MS", 1)
    monkeypatch.setattr(ce, "FIVE_XX_COOLDOWN_S", 0.0)
    ok_sse = b'data: {"type":"response.created"}\n\ndata: {"type":"response.output_text.delta","delta":"ok"}\n\ndata: {"type":"response.completed"}\n\n'
    fake = _FakeClient([
        (200, {"content-type": "text/event-stream"}, [b'data: {"type":"response.created"}\n\n']),
        (200, {"content-type": "text/event-stream"}, [ok_sse]),
    ])
    monkeypatch.setattr(xe, "_HTTP_CLIENT", fake)
    r = TestClient(p.app).post("/p/agentrouter/v1/responses", json={"model": "gpt-6.3-astra", "input": [], "stream": True})
    assert r.status_code == 200
    assert b"response.completed" in r.content
    assert len(fake.requests) == 2


def test_codex_ui_serves_panel_html() -> None:
    r = TestClient(p.app).get("/_ui")
    assert r.status_code == 200
    assert "Universal AI Proxy" in r.text
    assert "providerSelect" in r.text
    assert "/_models" in r.text


def test_models_route_dispatches_and_discovery_tracks_health(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(md.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(md, "_collect_credentials", lambda spec: [("env:XINGCHI_API", "sk-xc-discovery-secret")])
    monkeypatch.setattr(md, "_read_local_catalog", lambda *a, **k: {})

    fake_disc = _FakeClient([
        (200, {"content-type": "application/json"}, [b'{"data":[{"id":"gpt-6.3-astra"}]}']),
    ])
    monkeypatch.setattr(ce, "_SHARED_CLIENT", fake_disc)

    client = TestClient(p.app)
    m1 = client.get("/_models?provider=xingchi").json()
    assert m1["status"] == "ok"
    assert m1["provider"] == "xingchi"
    assert "sk-xc-discovery-secret" not in json.dumps(m1)
    assert m1["models"][0]["health_status"] == "listed"

    ok_sse = b'data: {"type":"response.created"}\n\ndata: {"type":"response.completed"}\n\n'
    fake_codex = _FakeClient([
        (200, {"content-type": "text/event-stream"}, [ok_sse]),
        (503, {"content-type": "application/json"}, [b'{"error":{"message":"Service temporarily unavailable"}}']),
    ])
    monkeypatch.setattr(xe, "_HTTP_CLIENT", fake_codex)
    monkeypatch.setattr(xe, "MAX_TRANSIENT_RETRIES", 0)

    r_ok = client.post("/p/xingchi/v1/responses", headers={"authorization": "Bearer sk-xc-live"}, json={"model": "gpt-6.3-astra", "input": [], "stream": True})
    assert r_ok.status_code == 200
    assert client.get("/_models?provider=xingchi").json()["models"][0]["health_status"] == "working"
    prov_ok = {item["id"]: item for item in client.get("/_providers").json()["providers"]}["xingchi"]
    assert prov_ok["requests"] >= 1
    assert prov_ok["ok"] >= 1
    assert "stateless 400 recovery" in prov_ok["guards"]

    r_fail = client.post("/p/xingchi/v1/responses", headers={"authorization": "Bearer sk-xc-live"}, json={"model": "gpt-6.3-astra", "input": [], "stream": True})
    assert r_fail.status_code == 503
    outage = client.get("/_models?provider=xingchi").json()
    assert outage["service_health"]["state"] == "down"
    assert outage["models"][0]["health_status"] == "down"
    prov_fail = {item["id"]: item for item in client.get("/_providers").json()["providers"]}["xingchi"]
    assert prov_fail["failed"] >= 1
    assert prov_fail["http_5xx"] >= 1
    assert len(prov_fail["recent_outcomes"]) >= 2
    assert prov_fail["last_error"]


def test_models_discovery_503_retries_html_clean_and_verify(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(md.Path, "home", lambda: Path("/nonexistent-home-dir"))
    monkeypatch.setattr(md, "_collect_credentials", lambda spec: [("env:AGENTROUTER_API_KEY", "sk-ar-verify")])
    monkeypatch.setattr(md, "_read_local_catalog", lambda *a, **k: {})

    fake_disc = _FakeClient([
        (503, {"content-type": "text/html"}, [b"<html><head><title>503 Service Temporarily Unavailable</title></head><body>nginx/1.28.3</body></html>"]),
        (503, {"content-type": "text/html"}, [b"<html><body>503 Service Temporarily Unavailable</body></html>"]),
        (200, {"content-type": "application/json"}, [b'{"data":[{"id":"gpt-6.2-sol"}]}']),
    ])
    monkeypatch.setattr(ce, "_SHARED_CLIENT", fake_disc)

    client = TestClient(p.app)
    res = client.get("/_models?provider=agentrouter").json()
    assert res["status"] == "ok"
    assert res["models"][0]["id"] == "gpt-6.2-sol"
    assert len(fake_disc.requests) == 3

    ok_sse = b'data: {"type":"response.created"}\n\ndata: {"type":"response.completed"}\n\n'
    fake_verify = _FakeClient([(200, {"content-type": "text/event-stream"}, [ok_sse])])
    monkeypatch.setattr(xe, "_HTTP_CLIENT", fake_verify)
    vres = client.post("/_models/verify", json={"provider": "agentrouter", "model": "gpt-6.2-sol"})
    assert vres.status_code == 200
    assert vres.json()["ok"] is True
    assert fake_verify.requests[0]["headers"].get("user-agent") == "codex_cli_rs/0.150.0"
    assert client.get("/_models?provider=agentrouter").json()["models"][0]["health_status"] == "working"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows transport cleanup")
def test_connection_reset_cleanup_detaches_transport() -> None:
    import asyncio.proactor_events as pe
    from types import SimpleNamespace

    detached = []
    if inspect.signature(asyncio.Server._detach).parameters.keys() == {"self"}:
        server = SimpleNamespace(_detach=lambda: detached.append(True))
    else:
        server = SimpleNamespace(_detach=lambda transport: detached.append(transport))

    def reset(_):
        raise ConnectionResetError(10054, "connection reset")

    sock = SimpleNamespace(shutdown=reset, close=lambda: None, fileno=lambda: 1)
    transport = SimpleNamespace(
        _called_connection_lost=False,
        _sock=sock,
        _server=server,
        _protocol=SimpleNamespace(connection_lost=lambda exc: None),
    )
    pe._ProactorBasePipeTransport._call_connection_lost(transport, None)
    assert detached
    assert transport._sock is None and transport._server is None
    assert transport._called_connection_lost


def test_runtime_routing_disable_and_force_all_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENMINDS_API_KEY", "sk-om-reroute-env")
    ok_sse = b'data: {"type":"response.created"}\n\ndata: {"type":"response.completed"}\n\n'
    fake = _FakeClient([
        (200, {"content-type": "text/event-stream"}, [ok_sse]),
        (200, {"content-type": "text/event-stream"}, [ok_sse]),
        (200, {"content-type": "text/event-stream"}, [ok_sse]),
    ])
    monkeypatch.setattr(xe, "_HTTP_CLIENT", fake)

    client = TestClient(p.app)

    # 1. Disable agentrouter: direct calls return 503 provider_disabled
    res_dis = client.post("/_routing", json={"provider": "agentrouter", "enabled": False})
    assert res_dis.status_code == 200
    assert "agentrouter" in res_dis.json()["disabled_providers"]
    blocked = client.post("/p/agentrouter/v1/responses", json={"model": "gpt-6.3-astra", "input": [], "stream": True})
    assert blocked.status_code == 503
    assert blocked.json()["error"]["type"] == "provider_disabled"

    # 2. Switch active provider to openminds & force_active_all=True
    res_pin = client.post("/_routing", json={"active_provider": "openminds", "force_active_all": True})
    assert res_pin.status_code == 200
    assert res_pin.json()["active_provider"] == "openminds"
    assert res_pin.json()["force_active_all"] is True

    # Calling /p/xingchi/v1/responses AND /v1/responses while carrying old xingchi key
    # must route to openminds.one AND swap Authorization to OPENMINDS_API_KEY
    r1 = client.post(
        "/p/xingchi/v1/responses",
        headers={"authorization": "Bearer sk-old-xingchi-token"},
        json={"model": "gpt-6.3-astra", "input": [{"type": "message", "role": "user", "content": "hi"}], "stream": True},
    )
    assert r1.status_code == 200
    assert fake.requests[0]["url"] == "https://openminds.one/v1/responses"
    hdrs0 = {k.lower(): v for k, v in fake.requests[0]["headers"].items()}
    assert hdrs0["authorization"] == "Bearer sk-om-reroute-env"

    r2 = client.post(
        "/v1/responses",
        headers={"authorization": "Bearer sk-old-xingchi-token"},
        json={"model": "gpt-6.3-astra", "input": [{"type": "message", "role": "user", "content": "hi"}], "stream": True},
    )
    assert r2.status_code == 200
    assert fake.requests[1]["url"] == "https://openminds.one/v1/responses"
    hdrs1 = {k.lower(): v for k, v in fake.requests[1]["headers"].items()}
    assert hdrs1["authorization"] == "Bearer sk-om-reroute-env"

    # 3. Cannot disable every provider
    for pid in ("xingchi", "adaption"):
        client.post("/_routing", json={"provider": pid, "enabled": False})
    last_err = client.post("/_routing", json={"provider": "openminds", "enabled": False})
    assert last_err.status_code == 400

    # 4. Re-enable and clear override
    client.post("/_routing", json={"force_active_all": False})
    client.post("/_routing", json={"provider": "agentrouter", "enabled": True})
    r3 = client.post("/p/agentrouter/v1/responses", json={"model": "gpt-6.3-astra", "input": [], "stream": True})
    assert r3.status_code == 200
    assert fake.requests[2]["url"] == "https://agentrouter.org/v1/responses"


def test_verify_gemini_model_uses_chat_completions_not_codex(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(md, "_collect_credentials", lambda spec: [("env:AGENTROUTER_API_KEY", "sk-ar-gemini")])
    monkeypatch.setattr(md, "_read_local_catalog", lambda *a, **k: {})
    fake = _FakeClient([
        (200, {"content-type": "application/json"}, [b'{"id":"cmpl-1","choices":[{"message":{"content":"OK"}}]}']),
    ])
    monkeypatch.setattr(ce, "_SHARED_CLIENT", fake)
    client = TestClient(p.app)
    vres = client.post(
        "/_models/verify",
        json={"provider": "agentrouter", "model": "gemini-4-neon", "endpoints": ["gemini", "openai"]},
    )
    assert vres.status_code == 200
    assert vres.json()["ok"] is True
    assert fake.requests[0]["url"] == "https://agentrouter.org/v1/chat/completions"
    assert "claude-cli" in fake.requests[0]["headers"].get("user-agent", "")


def test_claude_prime_preserves_trailing_frames_in_same_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    bundled_first_chunk = (
        b'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","role":"assistant","content":[]}}\n\n'
        b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"call_1","name":"Bash","input":{}}}\n\n'
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\\"command\\": \\""}}\n\n'
    )
    second_chunk = (
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"Get-Date\\"}"}}\n\n'
        b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    )
    fake = _FakeClient([(200, {"content-type": "text/event-stream"}, [bundled_first_chunk, second_chunk])])
    monkeypatch.setattr(ce, "_SHARED_CLIENT", fake)

    r = TestClient(p.app).post(
        "/p/adaption/v1/messages",
        headers={"x-api-key": "local-dummy", "anthropic-version": "2023-06-01"},
        json={"model": "qwen3.5-397b", "max_tokens": 128, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200
    assert b'{\\"command\\": \\"' in r.content
    assert b'Get-Date\\"}' in r.content
    assert b"message_stop" in r.content



