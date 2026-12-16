# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Single zero-dependency vanilla HTML/CSS/JS file (`ui/panel.html`) served directly by FastAPI (`GET /_ui`), with no third-party CDN fetches, external fonts, or frontend build step.

## Users

Local AI infrastructure and agent-harness operator running multi-worker Hangar, Codex CLI (`/v1/responses`), and Claude Code (`/v1/messages`) sessions side-by-side on Windows desktop (with occasional mobile checks), diagnosing upstream relay behavior in real time.

## Product Purpose

Give the operator an authoritative, live operations workbench for `Universal AI Proxy` (`127.0.0.1:8788`) that surfaces per-provider upstream health, failure causes (`400`/`429`/`5xx`), automatic recovery counts, and live model availability across **XingChi**, **AgentRouter**, and **12zx (GPT)** on the first screen.

## Positioning

A local multi-provider AI gateway console built specifically for unstable third-party OpenAI Responses and Anthropic Messages relays — connecting passive per-model inference health with per-provider recovery telemetry (compaction, reasoning-effort normalization, stateless fallbacks, and SSE retries) without ever touching third-party networks or inventing fake metrics.

## Operating Context

- Runs on `http://127.0.0.1:8788/_ui` beside terminal/Hangar workspaces (1440px+ desktop primary, responsive down to 390px mobile).
- Reads strictly structural metadata from local proxy endpoints: `/_health`, `/_stats`, `/_providers`, `/_recovery`, `/_events`, `/_models?provider=<id>`.
- Providers currently managed: `xingchi` (`https://api.xingchiapi.com`, `/p/xingchi`), `agentrouter` (`https://agentrouter.org`, `/p/agentrouter`), and `12zx` (`https://api.12zx.net`, `/p/12zx` or `/p/gpt`).

## Capabilities and Constraints

- Zero external network calls from the browser UI (`<link rel="icon" href="data:,">`, system typography/tabular numerals, inline or CSS visuals only).
- Real-time polling (`2.5s`) with pause/resume, dark/light theme persistence, keyboard shortcuts, and automatic disconnect/reconnect handling.
- First screen prioritizes: (1) per-provider live health, error rates (`400`/`429`/`5xx`), and failing route pinpointing; (2) interactive model discovery, provider switching, health-state filtering, and one-click model ID copy.
- Secondary operational panels (recovery telemetry counters, session checkpoints, and searchable/filterable event feed) support deep troubleshooting without cluttering the primary status plane.

## Brand Commitments

- User explicitly rejected overly sparse, toy-like "hobby monitor" layouts; the interface must convey operational seriousness, structured information architecture, and immediate authority.
- Never fabricate uptime percentages, throughput numbers, or working status badges when no real inference response has succeeded.

## Evidence on Hand

- Live backend JSON endpoints in `proxy.py`, `model_discovery.py`, `claude_engine.py`, `codex_engine.py`, and `providers.py`.
- Zero commercial marketing claims, pricing, or fake user testimonials exist or may be fabricated.

## Product Principles

1. **Failure first, never smoothed over:** Outages, `400`/`429`/`5xx` spikes, and failing routes surface immediately on the initial viewport.
2. **Real state over optimistic badges:** Distinguish between `working` (verified `200`), `listed` (only in `/v1/models`), `service down`, `paused` (`429`), and `down`.
3. **Dense where decisions happen, calm everywhere else:** Group metrics by operational question rather than dumping raw counters in equal-weight boxes.
4. **Desktop multi-pane clarity, mobile legibility:** Keep full side-by-side structure at desktop widths while reflowing cleanly at narrow phone viewports.
