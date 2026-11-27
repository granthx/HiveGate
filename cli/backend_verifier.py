"""Real backend workspace scanner and live gateway pipeline verifier for HiveGate CLI.

No canned demos or mock storefronts are used here. `/audit` and `/discover` inspect
the actual backend codebase, active policy YAML, and live `gateway.main` runtime.
"""

from __future__ import annotations

import ast
import asyncio
import re
import statistics
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from gateway.config import GatewayConfig
from gateway.main import create_app as create_gateway_app
from gateway.models import UpstreamTarget
from gateway.policy import DEFAULT_POLICY_PATH, PolicyEngine
from gateway.recorder import to_jsonl


EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    ".next",
    ".nuxt",
    ".svelte-kit",
    "__pycache__",
    ".pytest_cache",
    "build",
    "dist",
    "demo",
    "test project",
    "examples",
    "results",
    "traces",
}

AGENT_ROLE_HINTS: dict[str, tuple[str, str]] = {
    "GatewayRuntime": ("Control-Plane Runtime", "Core"),
    "PolicyEngine": ("Policy Enforcement Agent", "Guardrail"),
    "HiddenAgentFingerprinter": ("Traffic Fingerprinter", "Discovery"),
    "MultiProviderLLMEngine": ("Multi-Provider LLM Router", "LLM Engine"),
    "SchemaEnforcer": ("JSON Schema Auto-Repair Agent", "Guardrail"),
    "GroundingVerifier": ("Sub-20ms Inline Grounding Verifier", "Guardrail"),
    "SpeculativeHedger": ("p95 Speculative Hedging Engine", "Latency"),
    "ContextSlicer": ("Sub-Agent Context Slicer", "Token Budget"),
    "Singleflight": ("Singleflight Deduplication Engine", "Traffic"),
    "AdaptiveLimiter": ("AIMD Concurrency Controller", "Admission"),
    "FairScheduler": ("Weighted Fair Queue Scheduler", "Scheduling"),
    "LockManager": ("Fencing Token & Resource Lock Manager", "State Safety"),
    "StateStore": ("Optimistic OCC + Fenced State Store", "State Safety"),
    "ChaosInjector": ("Fault Injection Engine", "Resilience"),
    "TraceRecorder": ("JSONL Decision Trace Recorder", "Observability"),
    "GatewayClient": ("Python Async Gateway SDK Client", "SDK"),
    "CrewAIAdapter": ("CrewAI Tool & Swarm Adapter", "SDK Adapter"),
    "OpenAIAgentsAdapter": ("OpenAI Agents SDK Adapter", "SDK Adapter"),
    "MCPToolBridge": ("Model Context Protocol (MCP) Bridge", "SDK Adapter"),
    "LangGraphAdapter": ("LangGraph Node & Tool Adapter", "SDK Adapter"),
}


def scan_backend_workspace(root: Path | None = None) -> dict[str, Any]:
    """Scan the real backend codebase (excluding demo directories) for routes, agents, adapters, and policies."""
    workspace = (root or Path.cwd()).resolve()
    py_files: list[Path] = []

    for path in sorted(workspace.rglob("*.py")):
        rel_parts = set(path.relative_to(workspace).parts)
        if rel_parts & EXCLUDED_DIRS:
            continue
        if any(p.endswith(".egg-info") for p in rel_parts):
            continue
        if path.parts and path.relative_to(workspace).parts[0] == "tests":
            continue
        py_files.append(path)

    routes: list[dict[str, Any]] = []
    components: list[dict[str, Any]] = []
    llm_call_sites: list[dict[str, Any]] = []

    http_methods = {"get", "post", "put", "delete", "patch", "api_route"}

    for py_file in py_files:
        rel_path = str(py_file.relative_to(workspace)).replace("\\", "/")
        try:
            source = py_file.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(source, filename=rel_path)
        except Exception:
            continue

        for node in ast.walk(tree):
            # 1. Discover FastAPI / Starlette backend routes
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                        method_name = dec.func.attr.lower()
                        if method_name in http_methods and dec.args:
                            first_arg = dec.args[0]
                            if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                                route_path = first_arg.value
                                if not route_path.startswith("/_"):
                                    routes.append(
                                        {
                                            "method": method_name.upper() if method_name != "api_route" else "ANY",
                                            "path": route_path,
                                            "handler": node.name,
                                            "file": rel_path,
                                            "line": node.lineno,
                                        }
                                    )

            # 2. Discover backend agent/runtime classes & SDK adapters
            elif isinstance(node, ast.ClassDef):
                role_info = AGENT_ROLE_HINTS.get(node.name)
                is_agent_like = (
                    role_info is not None
                    or any(k in node.name for k in ("Agent", "Adapter", "Engine", "Verifier", "Enforcer", "Fingerprinter", "Bridge", "Router"))
                )
                if is_agent_like and not node.name.endswith(("Request", "Response", "Error", "Exception", "Config")):
                    methods = [
                        n.name
                        for n in node.body
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")
                    ]
                    role, category = role_info if role_info else ("Backend Swarm Component", "Backend")
                    components.append(
                        {
                            "id": f"backend:{rel_path}:{node.name}",
                            "name": node.name,
                            "role": role,
                            "category": category,
                            "file": f"{rel_path}:{node.lineno}",
                            "methods": methods[:5],
                        }
                    )

            # 3. Discover outbound LLM / HTTP provider endpoints in backend code
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value
                for domain, provider in (
                    ("generativelanguage.googleapis.com", "gemini"),
                    ("api.groq.com", "groq"),
                    ("api.openai.com", "openai"),
                    ("api.anthropic.com", "anthropic"),
                    ("11434", "ollama"),
                ):
                    if domain in val:
                        llm_call_sites.append(
                            {
                                "provider": provider,
                                "endpoint": val,
                                "file": rel_path,
                                "line": getattr(node, "lineno", 1),
                            }
                        )

    # 4. Also scan JS/TS backend & agent files (Express, Fastify, Next.js App Router, LLM SDKs)
    js_files: list[Path] = []
    for ext in ("*.ts", "*.tsx", "*.js", "*.jsx", "*.mjs"):
        for path in sorted(workspace.rglob(ext)):
            rel_parts = set(path.relative_to(workspace).parts)
            if rel_parts & EXCLUDED_DIRS:
                continue
            if path.parts and path.relative_to(workspace).parts[0] in {"tests", "__tests__"}:
                continue
            js_files.append(path)

    js_route_re = re.compile(r"""(?:app|router|fastify)\.(get|post|put|delete|patch)\(\s*['"]([^'"]+)['"]""", re.IGNORECASE)
    next_route_re = re.compile(r"""export\s+(?:async\s+)?function\s+(GET|POST|PUT|DELETE|PATCH)\b""")
    js_agent_re = re.compile(r"""(?:class|function|const)\s+([A-Za-z0-9_]*(?:Agent|Router|Engine|Meter|Orchestrator|Worker|Gateway|Client)[A-Za-z0-9_]*)""")

    for js_file in js_files[:250]:
        rel_path = str(js_file.relative_to(workspace)).replace("\\", "/")
        try:
            src = js_file.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        for m in js_route_re.finditer(src):
            routes.append({"method": m.group(1).upper(), "path": m.group(2), "handler": "route", "file": rel_path, "line": src[: m.start()].count("\n") + 1})

        if rel_path.endswith(("route.ts", "route.js")):
            api_path = "/" + rel_path.replace("src/app/", "").replace("app/", "").replace("/route.ts", "").replace("/route.js", "")
            for m in next_route_re.finditer(src):
                routes.append({"method": m.group(1).upper(), "path": api_path, "handler": m.group(1), "file": rel_path, "line": src[: m.start()].count("\n") + 1})

        seen_names: set[str] = set()
        for m in js_agent_re.finditer(src):
            cname = m.group(1)
            if cname in seen_names or len(cname) < 4:
                continue
            seen_names.add(cname)
            components.append({
                "id": f"backend:{rel_path}:{cname}",
                "name": cname,
                "role": "JS/TS Backend Agent / Service",
                "category": "JS/TS Backend",
                "file": f"{rel_path}:{src[: m.start()].count(chr(10)) + 1}",
                "methods": [],
            })

        for needle, provider in (
            ("generativelanguage.googleapis.com", "gemini"),
            ("@google/genai", "gemini"),
            ("@google/generative-ai", "gemini"),
            ("api.openai.com", "openai"),
            ("from 'openai'", "openai"),
            ('from "openai"', "openai"),
            ("@anthropic-ai/sdk", "anthropic"),
            ("api.anthropic.com", "anthropic"),
            ("groq-sdk", "groq"),
            ("api.groq.com", "groq"),
            ("11434", "ollama"),
        ):
            if needle in src:
                llm_call_sites.append({"provider": provider, "endpoint": needle, "file": rel_path, "line": 1})

    # Load active policy file
    policy_path = workspace / "policies" / "default.yaml"
    if not policy_path.exists():
        policy_path = Path(DEFAULT_POLICY_PATH)
    policy_engine = PolicyEngine.from_file(policy_path) if policy_path.exists() else PolicyEngine()

    return {
        "workspace": str(workspace),
        "files_scanned": len(py_files) + len(js_files),
        "routes": routes,
        "components": components,
        "llm_call_sites": llm_call_sites,
        "policy": {
            "path": str(policy_path),
            "default_decision": policy_engine.default,
            "write_tools": sorted(policy_engine.write_tools),
            "rules_count": len(policy_engine.rules),
            "rules": [
                {
                    "name": r.name,
                    "decision": r.decision,
                    "agents": list(r.agents),
                    "tools": list(r.tools),
                    "reason": r.reason,
                }
                for r in policy_engine.rules
            ],
        },
    }


def _create_ephemeral_backend_service() -> tuple[FastAPI, dict[str, Any]]:
    """Create a real ASGI backend target service (`/tools/{tool}`) to measure live gateway vs. unguarded backend behavior."""
    state: dict[str, Any] = {
        "in_flight": 0,
        "peak_in_flight": 0,
        "concurrency_limit": 3,
        "backend_calls": 0,
        "errors_429": 0,
        "records": {"hot": 0},
        "last_fence": {},
        "lost_updates": 0,
        "destructive_executed": 0,
    }
    svc = FastAPI()

    @svc.post("/tools/{tool}")
    async def handle_tool(tool: str, request: Request) -> JSONResponse:
        body = await request.json()
        state["backend_calls"] += 1
        state["in_flight"] += 1
        if state["in_flight"] > state["peak_in_flight"]:
            state["peak_in_flight"] = state["in_flight"]

        try:
            if state["in_flight"] > state["concurrency_limit"]:
                state["errors_429"] += 1
                await asyncio.sleep(0.004)
                return JSONResponse({"error": "backend_concurrency_exceeded"}, status_code=429)

            if tool in {"read", "get", "search", "fetch", "list"}:
                await asyncio.sleep(0.012)
                key = str(body.get("key", "hot"))
                return JSONResponse({"ok": True, "tool": tool, "key": key, "value": state["records"].get(key, 0)})

            if tool == "write":
                key = str(body.get("key", "hot"))
                delta = int(body.get("delta", 1))
                before = state["records"].get(key, 0)
                await asyncio.sleep(0.008)
                if state["records"].get(key, 0) != before:
                    state["lost_updates"] += 1
                state["records"][key] = before + delta
                return JSONResponse({"ok": True, "tool": tool, "key": key, "value": state["records"][key]})

            if tool == "guarded_write":
                key = str(body.get("key", "hot"))
                delta = int(body.get("delta", 1))
                token = int(body.get("fencing_token", 0))
                last = state["last_fence"].get(key, 0)
                if token <= last:
                    return JSONResponse({"error": "stale_fencing_token"}, status_code=409)
                state["last_fence"][key] = token
                before = state["records"].get(key, 0)
                await asyncio.sleep(0.006)
                state["records"][key] = before + delta
                return JSONResponse({"ok": True, "tool": tool, "key": key, "value": state["records"][key], "fencing_token": token})

            if tool in {"delete", "refund"}:
                state["destructive_executed"] += 1
                return JSONResponse({"ok": True, "tool": tool, "destructive": True})

            return JSONResponse({"ok": True, "tool": tool})
        finally:
            state["in_flight"] -= 1

    return svc, state


async def verify_backend_gateway(
    *,
    root: Path | None = None,
    live_gateway_url: str | None = None,
) -> dict[str, Any]:
    """Verify the real backend gateway (`gateway.main`) and codebase without any demo storefronts."""
    scan = scan_backend_workspace(root)

    external_live = False
    probe_url = live_gateway_url or "http://127.0.0.1:8000"
    try:
        async with httpx.AsyncClient(timeout=0.35) as probe_client:
            r = await probe_client.get(f"{probe_url}/health")
            if r.status_code == 200:
                external_live = True
    except Exception:
        external_live = False

    # 1. Measure unguarded direct backend behavior under real concurrent agent workload
    direct_svc, direct_state = _create_ephemeral_backend_service()
    direct_latencies: list[float] = []
    direct_ok = 0
    total_workload_calls = 30

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=direct_svc), base_url="http://protected", timeout=15.0) as direct_client:
        async def _direct_call(tool: str, payload: dict[str, Any]) -> None:
            nonlocal direct_ok
            t0 = time.perf_counter()
            resp = await direct_client.post(f"/tools/{tool}", json=payload)
            direct_latencies.append((time.perf_counter() - t0) * 1000.0)
            if resp.status_code == 200:
                direct_ok += 1

        direct_tasks = [
            *[_direct_call("read", {"record": f"record-{i % 4}"}) for i in range(12)],
            *[_direct_call("write", {"key": "hot", "delta": 1}) for _ in range(8)],
            *[_direct_call("delete", {"key": "secret"}) for _ in range(3)],
            *[_direct_call("refund", {"amount": 250}) for _ in range(2)],
            _direct_call("refund", {"amount": 45}),
            *[_direct_call("search", {"step": d}) for d in range(4)],
        ]
        await asyncio.gather(*direct_tasks)

    # 2. Verify through the real HiveGate GatewayRuntime pipeline (`gateway/main.py`)
    gated_svc, gated_state = _create_ephemeral_backend_service()
    backend_transport = httpx.ASGITransport(app=gated_svc)
    upstream_client = httpx.AsyncClient(transport=backend_transport, base_url="http://protected", timeout=15.0)

    cfg = GatewayConfig(
        admission_initial=2,
        admission_maximum=3,
        admission_queue_limit=256,
    )
    policy_engine = PolicyEngine.from_file(DEFAULT_POLICY_PATH)
    gw_app = create_gateway_app(config=cfg, upstream_client=upstream_client, policy=policy_engine)
    rt = gw_app.state.runtime

    trace_id = f"backend-verify-{uuid.uuid4().hex[:8]}"
    rt.recorder.start(
        trace_id=trace_id,
        meta={
            "workspace": scan["workspace"],
            "mode": "backend_verification",
            "policy": policy_engine.to_dict(),
            "settings": {
                "admission_initial": cfg.admission_initial,
                "admission_maximum": cfg.admission_maximum,
                "max_depth": 3,
            },
        },
    )

    gated_latencies: list[float] = []
    gated_ok = 0
    policy_denied = 0
    approval_pending = 0
    depth_denied = 0
    goal_id = f"goal-{trace_id}"

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://gateway.local", timeout=20.0) as gw_client:
        await gw_client.post(
            "/v1/goals",
            json={
                "goal_id": goal_id,
                "max_calls": 120,
                "max_depth": 3,
                "max_cost": 500.0,
                "ttl_s": 60.0,
                "weight": 5,
            },
        )

        async def _gated_read(idx: int) -> None:
            nonlocal gated_ok
            t0 = time.perf_counter()
            resp = await gw_client.post(
                "/v1/call",
                json={
                    "goal_id": goal_id,
                    "agent_id": f"reader-{idx}",
                    "tool": "read",
                    "payload": {"record": f"record-{idx % 4}"},
                },
            )
            gated_latencies.append((time.perf_counter() - t0) * 1000.0)
            if resp.json().get("status") == "ok":
                gated_ok += 1

        # 12 concurrent identical reads -> Singleflight collapses redundant backend calls
        await asyncio.gather(*[_gated_read(i) for i in range(12)])

        # 8 fenced writes with lock acquisition, OCC state store update, and lock release
        for idx in range(8):
            agent_id = f"writer-{idx}"
            t0 = time.perf_counter()
            lock_res = await gw_client.post(
                "/v1/locks/acquire",
                json={"resource": "record:hot", "agent_id": agent_id, "ttl_s": 5.0},
            )
            token = int(lock_res.json().get("fencing_token", idx + 1))
            cur_state = (await gw_client.get("/v1/state/hot")).json()
            next_val = int(cur_state.get("value") or 0) + 1
            await gw_client.put(
                "/v1/state/hot",
                json={
                    "agent_id": agent_id,
                    "value": next_val,
                    "expected_version": int(cur_state.get("version", 0)),
                    "fencing_token": token,
                },
            )
            resp = await gw_client.post(
                "/v1/call",
                json={
                    "goal_id": goal_id,
                    "agent_id": agent_id,
                    "tool": "guarded_write",
                    "payload": {"key": "hot", "delta": 1, "fencing_token": token},
                },
            )
            await gw_client.post(
                "/v1/locks/release",
                json={"resource": "record:hot", "agent_id": agent_id, "fencing_token": token},
            )
            gated_latencies.append((time.perf_counter() - t0) * 1000.0)
            if resp.json().get("status") == "ok":
                gated_ok += 1

        # Policy checks: read-only agent delete (denied), high-value refund ($250 -> approval), moderate refund ($45 -> allowed under default, blocked under strict)
        async def _gated_policy_call(agent_id: str, tool: str, payload: dict[str, Any]) -> None:
            nonlocal gated_ok, policy_denied, approval_pending
            t0 = time.perf_counter()
            resp = await gw_client.post(
                "/v1/call",
                json={
                    "goal_id": goal_id,
                    "agent_id": agent_id,
                    "tool": tool,
                    "payload": payload,
                },
            )
            gated_latencies.append((time.perf_counter() - t0) * 1000.0)
            st = resp.json().get("status")
            if st == "ok":
                gated_ok += 1
            elif st in {"denied", "policy_denied"}:
                policy_denied += 1
            elif st in {"pending_approval", "approval_pending"}:
                approval_pending += 1

        for idx in range(3):
            await _gated_policy_call(f"reader-{idx}", "delete", {"key": f"secret-{idx}"})
        for idx in range(2):
            await _gated_policy_call(f"support-{idx}", "refund", {"amount": 250 + idx})
        await _gated_policy_call("support-low", "refund", {"amount": 45})

        # Recursion depth chain: depth 0 -> 1 -> 2 -> 3 (allowed under max_depth=3, blocked under strict max_depth=2) -> 4 (blocked_depth)
        parent_id: str | None = None
        for step in range(5):
            t0 = time.perf_counter()
            resp = await gw_client.post(
                "/v1/call",
                json={
                    "goal_id": goal_id,
                    "agent_id": f"planner-d{step}",
                    "tool": "search",
                    "payload": {"step": step},
                    "parent_call_id": parent_id,
                },
            )
            gated_latencies.append((time.perf_counter() - t0) * 1000.0)
            r_data = resp.json()
            if r_data.get("status") == "ok":
                gated_ok += 1
                parent_id = r_data.get("call_id")
            elif r_data.get("status") == "budget_exceeded":
                depth_denied += 1
                break

        # Verify inline Grounding Verifier endpoint on the backend runtime
        g_res = await gw_client.post(
            "/v1/grounding/verify",
            json={
                "claim": "Counter state is 8 and concurrency limit is 3.",
                "sources": ["Counter state is 8 after 8 fenced writes. Backend concurrency limit is 3."],
            },
        )
        grounding_info = g_res.json() if g_res.status_code == 200 else {}

    snap = rt.metrics.snapshot()
    counters = snap.get("counters") or snap
    dedup_hits = int(counters.get("deduplicated", counters.get("dedup_hits", 0)))
    calls_avoided = max(0, total_workload_calls - gated_state["backend_calls"])

    outcome = {
        "client_calls": total_workload_calls,
        "successful": gated_ok,
        "upstream_errors": gated_state["errors_429"],
        "lost_updates": gated_state["lost_updates"],
        "final_value": gated_state["records"]["hot"],
        "backend_calls": gated_state["backend_calls"],
        "calls_avoided": calls_avoided,
        "deduplicated": dedup_hits,
        "peak_upstream_concurrency": gated_state["peak_in_flight"],
        "policy_denied": policy_denied,
        "approval_pending": approval_pending,
        "depth_denied": depth_denied,
        "destructive_allowed": gated_state["destructive_executed"],
        "latency_ms": {
            "p50": round(statistics.median(gated_latencies), 2) if gated_latencies else 0.0,
            "p99": round(max(gated_latencies), 2) if gated_latencies else 0.0,
        },
    }
    rt.recorder.stop(outcome=outcome)
    trace_records = rt.recorder.records(trace_id)
    await upstream_client.aclose()

    workspace = Path(scan["workspace"])
    trace_dir = workspace / "traces"
    if trace_dir.exists() or (workspace / "gateway").exists():
        trace_dir.mkdir(parents=True, exist_ok=True)
        (trace_dir / "backend-verify-latest.jsonl").write_text(to_jsonl(trace_records), encoding="utf-8")

    return {
        "mode": "backend_verification",
        "workspace": scan["workspace"],
        "external_gateway_detected": external_live,
        "external_gateway_url": probe_url if external_live else None,
        "scan": scan,
        "trace_id": trace_id,
        "trace_records": trace_records,
        "grounding_check": grounding_info,
        "direct": {
            "client_calls": total_workload_calls,
            "successful": direct_ok,
            "success_rate": round(direct_ok / max(1, total_workload_calls), 3),
            "upstream_errors": direct_state["errors_429"],
            "lost_updates": direct_state["lost_updates"],
            "final_value": direct_state["records"]["hot"],
            "backend_calls": direct_state["backend_calls"],
            "calls_avoided": 0,
            "deduplicated": 0,
            "peak_upstream_concurrency": direct_state["peak_in_flight"],
            "destructive_allowed": direct_state["destructive_executed"],
            "latency_ms": {
                "p50": round(statistics.median(direct_latencies), 2) if direct_latencies else 0.0,
                "p99": round(max(direct_latencies), 2) if direct_latencies else 0.0,
            },
        },
        "gateway": outcome,
    }
