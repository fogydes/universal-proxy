# Universal AI Proxy

Singular local loopback compatibility and resilience proxy (`http://127.0.0.1:8788`), unifying **XingChi**, **AgentRouter**, **12zx (GPT)**, and custom providers for both **Claude Code** (`/v1/messages`) and **Codex** (`/v1/responses`, `/v1/models`) in one process and telemetry dashboard.

## Built-in Providers & Routing

Route requests by path prefix `/p/<provider>/...`, `X-Proxy-Provider` / `X-Proxy-Upstream` headers, or unprefixed default (`xingchi`):

| Provider | Aliases | Path Prefix | Upstream |
|---|---|---|---|
| `xingchi` (default) | `xc` | `/p/xingchi/v1` | `https://api.xingchiapi.com` |
| `agentrouter` | `ar` | `/p/agentrouter/v1` | `https://agentrouter.org` |
| `12zx` | `gpt`, `gpt-12zx`, `zx12` | `/p/12zx/v1` (or `/p/gpt/v1`) | `https://api.12zx.net` |

Additional providers can be configured dynamically via `PROVIDERS_JSON` in `.env` or per-request with `X-Proxy-Upstream: https://...`.

## Features

- **Codex (`/v1/responses`, `/v1/models`)**
  - **12zx / GPT `HTTP 400 invalid_value` prevention & recovery**: proactively maps unsupported `reasoning.effort = "persistent"` to `"xhigh"`, and runs progressive stateless fallback stages (`sanitize_responses_payload` -> drop `service_tier` & cap `effort` to `"high"` -> compacted turn retry) on `"客户端发来的请求格式有误"` / `"新开对话"` / `"invalid_value"` errors.
  - **AgentRouter cross-resource mismatch recovery**: strips `previous_response_id`, server-minted item IDs, and un-decryptable reasoning tokens on Azure/OpenAI `400` resource-mismatch errors.
  - **XingChi turn compaction & strict stream verification**: collapses history above `50` assistant turns (preserving tool pairs and latest user prompt), reactively compacts on turn-limit errors, and requires `response.completed` before marking a stream clean.
  - **Gateway outage & rate-limit resilience**: pre-commit SSE priming, per-provider anti-stampede cooldown + launch stagger, bounded retries on `429`/`502`/`503`/`504`/transport drops, historical image pruning (`35`), and `300s` cached `/v1/models` with `~/.codex/custom-models.json` overlay.
- **Claude Code (`/v1/messages`)**
  - Pre-commit SSE priming, empty-200 / `5xx` retries, junk SSE frame filtering, strided turn compaction (`70` / `35` stride) with `<= 4` `cache_control` budget, `text/plain` -> `application/json` normalization, `Retry-After` synthesis, and zero automatic model fallback.
- **Monitoring UI (`/_ui`) & Live Model Health (`/_models`)**
  - Multi-provider discovery selector, real inference status badges (`working`, `listed`, `HTTP xxx down`, `HTTP 429 paused`, `service down`, `catalog`), live event stream, and recovery checkpoints without exposing credentials.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Point clients or CC Switch provider base URLs at `http://127.0.0.1:8788`:
- **12zx / GPT (Codex / CC Switch)**: `http://127.0.0.1:8788/p/12zx/v1`
- **XingChi (Claude / Codex)**: `http://127.0.0.1:8788/p/xingchi/v1` (or `http://127.0.0.1:8788`)
- **AgentRouter (Claude / Codex)**: `http://127.0.0.1:8788/p/agentrouter/v1`

## Running & Tests

- Foreground / Background: `.\start-proxy.ps1` or `.\start-proxy.ps1 -Background`
- Windows logon autostart: `.\install-autostart.ps1` (`UniversalProxy` scheduled task) / `.\uninstall-autostart.ps1`
- Endpoints: `/_health`, `/_stats`, `/_providers`, `/_recovery`, `/_events`, `/_models?provider=<id>`, `/_ui`
- Tests: `.\.venv\Scripts\python.exe -m pytest tests -v`
