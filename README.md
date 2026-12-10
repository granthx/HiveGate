# HiveGate

**Self-maintaining runtime control plane and proof-driven autonomous repair swarm for production AI agent systems.**

HiveGate sits inline on the live HTTP/TCP wire between running AI agents (or fast-changing full-stack apps) and your backend APIs/databases. It enforces sub-2ms deterministic guardrails, shields live failures at the edge in `<50ms`, dispatches the OpenClaw-named **HiveBots** swarm to draft backend + frontend code fixes in an isolated shadow folder, mathematically proves patches by replaying real failing JSONL traces under 30% Chaos Monkey (`pass^3`), and rolls out changes with Dark-Mirror Canary + autonomous SLO auto-rollback.

---

## Quick Start

### 1. Install & Open the Terminal Console
```bash
pip install hivegate-swarm
hivegate                # Opens the centered dark Terminal Console
hivegate doctor         # Verifies Python, pytest, .gitignore hygiene & live LLM providers
```

### 2. Zero-SDK Reverse Proxy (Works with Any Agent Framework)
Point your existing OpenCode, LangGraph, Google ADK, CrewAI, OpenAI Agents SDK, Claude Code, or custom script at HiveGate with zero code changes:
```bash
OPENAI_BASE_URL=http://127.0.0.1:8010/v1/proxy/openai
GEMINI_API_BASE=http://127.0.0.1:8010/v1/proxy/gemini
```
Or wrap any command directly to unmask hidden agents and capture JSONL traces:
```bash
hivegate inspect -- python examples/hidden_swarm.py
hivegate inspect --serve --port 8010
```

### 3. Closed-Loop Self-Healing (`hivegate heal` & `hivegate fix`)
```bash
# Scan Python + TypeScript/React/Next.js + Dockerfile/Compose into .hivegate/proposals/<id>/shadow/
hivegate fix ./my-app

# Closed-loop trace-to-fix: Incident -> RouteMap -> <50ms Edge Shield + Shadow Patch -> Replay + 30% Chaos Proof
hivegate heal traces/incident.jsonl --project ./my-app --auto-shield http://127.0.0.1:8010

# Continuous trace watcher (auto-proposes shadow fixes without touching live code)
hivegate watch --project ./my-app --trace-dir traces

# Human-in-the-loop review, HiveClaw coding chat, selective approval, apply & rollback
hivegate chat <proposal-id>
hivegate approve <proposal-id> --only-finding <f-id> --yes
hivegate apply <proposal-id> --git-branch          # commits with Proof Card on local branch hivebots/<id>
hivegate rollback <proposal-id>
hivegate purge-backups <proposal-id>               # wipes raw secret backups after verification
```

---

## Architecture

```text
Live Agents / Frontend / API Traffic
  │
  ▼
HiveGate Inline Data Plane (<2ms overhead, /v1/proxy/* & /v1/call)
  ├─ Hidden-Agent Auto-Fingerprinter (unmasks unlabelled agents with zero headers)
  ├─ Singleflight In-Flight Coalescing + Deterministic SHA-256 Read Cache
  ├─ TCP-Reno AIMD Admission Control + Deficit Round-Robin Fair Scheduler
  ├─ Kleppmann Monotonic Fencing Tokens + Optimistic CAS (If-Match) State Store
  ├─ Declarative YAML RBAC + Shared-Store Human Approvals + Write Quotas
  ├─ Deterministic Schema Enforcer & Auto-Repair + Sub-20ms Inline Grounding
  ├─ Semantic Ping-Pong Loop Breaker (CRC32 n-gram cosine similarity)
  ├─ Per-Trace SLA Latency Budgeting & Adaptive Model Downgrade + Hedging + Context Slicing
  └─ Layer 1 Atomic Hot-Reload Edge Shields (<50ms, zero dropped connections)
  │
  ▼  (JSONL Flight Recorder + Live IncidentTriggerEngine)
HiveBots Autonomous Repair Swarm (dogfooded through GatewayRuntime)
  ├─ QueenGate  (agent:queengate:main)    — Swarm coordinator & budget guard
  ├─ BuzzScout  (agent:buzz-scout)        — Polyglot Python AST + TS/React/Next.js + Dockerfile scout
  ├─ HiveEye    (agent:hive-eye)          — Deep LLM + runtime trace auditor
  ├─ CombMind   (agent:comb-mind)         — Root-cause ranker & repair planner
  ├─ WaxSmith   (agent:wax-smith)         — Layer 1 Edge Shield + Layer 2 shadow patcher & contract drift healer
  ├─ StingGuard (agent:sting-guard)       — Zero-trust AST/delimiter verifier & secret redactor
  ├─ CombGate   (agent:comb-gate)         — Isolated throwaway pytest (regression-delta) + tsc + HTTP smoke probe
  └─ HiveClaw   (agent:hive-claw:chat)    — Interactive AI coding partner for human shadow edits & sign-off
  │
  ▼
Proof & Progressive Delivery
  ├─ Replay + 30% Chaos Proof Gate (Before vs. After Proof Card + permanent regression test export)
  ├─ Dark-Mirror & Canary Traffic Splitter (10% -> 25% -> 50% -> 100%)
  ├─ Autonomous SLO Rollback Watchdog (2 consecutive breaches -> auto-rollback, Edge Shield stays live)
  └─ Signed HMAC-SHA256 RBAC, W3C traceparent OTLP JSON export & /v1/roi Money/Outages Saved Ledger
```

---

## Python SDK & Framework Wrappers

HiveGate's control plane is dependency-light pure Python `asyncio` (no framework lock-in) and ships drop-in wrappers for all major agent frameworks in [sdk/client.py](sdk/client.py):

```python
from sdk.client import (
    GatewayClient,
    google_adk_tool,
    langgraph_tool,
    crewai_tool,
    openai_tool,
    mcp_tool,
)

gw = GatewayClient("http://127.0.0.1:8010")
await gw.create_goal("order-ops", max_calls=50, max_depth=3, max_cost=10.0)

adk_search = google_adk_tool(gw, "search", "Search catalog safely", goal_id="order-ops", agent_id="adk-worker")
lg_refund = langgraph_tool(gw, "refund", "Guarded refund execution")
```

---

## Repository Layout

| Directory | Purpose |
| :--- | :--- |
| `gateway/` | FastAPI control plane, proxy guardrails, Singleflight, locks/CAS, policy engine, hot-reload edge shields, incident trigger, replay/chaos engine, canary, SLO watchdog, signed RBAC, OTLP exporter, ROI ledger, multi-provider LLM router, `doctor` CLI |
| `hivebots/` | OpenClaw-named autonomous fix & self-healing swarm (`bots.py`, `detectors.py`, `fixers.py`, `orchestrator.py`, `testgate.py`, `proposals.py`, `chat_agent.py`, `gateway_bridge.py`, `route_mapper.py`, `trace_fixer.py`, `shield_generator.py`, `git_ops.py`, `polyglot/`) |
| `cli/` | Centered dark terminal console (`console.py`, `panels.py`, `backend_verifier.py`) |
| `sdk/` | Async `GatewayClient` + LangGraph, Google ADK, CrewAI, OpenAI & MCP tool adapters |
| `test project/` | Interactive scrollable web dashboard (`ui/index.html`) + local API server (`server.py`) |
| `policies/` | Declarative YAML RBAC, write quotas, and generated edge shields |
| `traces/` | Curated baseline JSONL traces and exported CI regression tests (`traces/regressions/`) |
| `examples/` | Sample hidden multi-agent swarm (`hidden_swarm.py`) and vulnerable backend (`broken_backend/`) |
| `tests/` | 7 domain-organized test suites (`224` passing tests) |

---

## Running Locally & Verification

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full test suite (224 tests across 7 domain suites)
pytest -q

# Run exported CI trace regression tests
hivegate test traces/

# Start the interactive web dashboard & local proxy on :8010
uvicorn "test project.server:app" --host 127.0.0.1 --port 8010
```

Configure optional LLM providers in `.env` (see `.env.example`): `GEMINI_API_KEY`, `GROQ_API_KEY`, or local `OLLAMA_HOST`. When no keys are configured, HiveGate and HiveBots run deterministically in zero-key offline mode.

## License

MIT — see [LICENSE](LICENSE).
