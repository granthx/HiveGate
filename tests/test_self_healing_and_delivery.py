"""End-to-end tests for closed-loop trace-to-fix, hot-reload edge shields, polyglot full-stack contract healing, canary dark-mirror, SLO rollback watchdog, signed RBAC, OTLP, ROI ledger, git branch apply, and SDK wrappers."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import uuid
from io import StringIO
from pathlib import Path
from typing import Any
import httpx
import pytest
from rich.console import Console
from cli.console import HiveGateConsole
from gateway.cli import main as gateway_cli_main
from gateway.incident_trigger import IncidentTriggerEngine
from gateway.main import create_app as create_gateway_app
from gateway.models import UpstreamTarget
from gateway.recorder import load_jsonl, to_jsonl
from hivebots.proposals import ProposalStore
from hivebots.route_mapper import RouteMapper
from hivebots.trace_fixer import format_proof_card_text, heal_from_trace
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from gateway.hot_reload import EdgeShield
from gateway.incident_trigger import RuntimeIncident
from gateway.recorder import to_jsonl
from hivebots.shield_generator import synthesize_edge_shield
from hivebots.trace_fixer import heal_from_trace
from hivebots.orchestrator import run_swarm
from hivebots.testgate import run_http_smoke_probe
import subprocess
from gateway.otel_export import parse_traceparent
from hivebots.git_ops import apply_to_git_branch
from sdk.client import GatewayClient, google_adk_tool, langgraph_tool


REAL_FASTAPI_CRASH_APP = '''"""Real Company X FastAPI backend with runtime crash bugs."""
from fastapi import FastAPI, Request

app = FastAPI(title="Company X Orders API")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/api/orders/{order_id}/refund")
async def refund_order(order_id: str, request: Request):
    body = await request.json()
    # Bug 1: KeyError 500 when caller omits optional "currency"
    currency = body["currency"]
    # Bug 2: ZeroDivisionError 500 when caller sends splits=0
    per_split = body.get("amount", 100) / body.get("splits", 0)
    return {
        "order_id": order_id,
        "currency": currency,
        "per_split": round(per_split, 2),
        "status": "refunded",
    }
'''


def _load_fastapi_app(py_file: Path) -> Any:
    mod_name = f"_test_company_x_{uuid.uuid4().hex[:8]}"
    spec = importlib.util.spec_from_file_location(mod_name, str(py_file))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.app


async def _capture_failing_trace_against_real_app(proj: Path) -> tuple[Path, list[dict[str, Any]], list[dict[str, Any]]]:
    """Send live HTTP calls through HiveGate proxy to the real failing FastAPI app and save JSONL."""
    app_file = proj / "app.py"
    real_app = _load_fastapi_app(app_file)

    proxy_http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=real_app, raise_app_exceptions=False),
        base_url="http://company-x",
    )
    gw_app = create_gateway_app(proxy_client=proxy_http)
    rt = gw_app.state.runtime
    trace_dir = proj / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    rt.recorder.trace_dir = trace_dir
    rt.register_target(
        UpstreamTarget(target_id="company-x", base_url="http://company-x", allowed_methods=["GET", "POST"])
    )
    rt.recorder.start(trace_id="inc-company-x")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://gw") as client:
        # Healthy health check
        r0 = await client.get("/v1/proxy/company-x/health")
        assert r0.status_code == 200

        # Valid call (has currency and non-zero splits) -> 200
        r1 = await client.post(
            "/v1/proxy/company-x/api/orders/ord-1/refund",
            json={"amount": 80, "currency": "USD", "splits": 2},
        )
        assert r1.status_code == 200

        # Failing Call A: missing "currency" + splits=0 -> HTTP 500!
        r2 = await client.post(
            "/v1/proxy/company-x/api/orders/ord-2/refund",
            json={"amount": 50, "splits": 0},
        )
        assert r2.status_code == 500

        # Failing Call B: missing "currency" + splits=0 -> HTTP 500!
        r3 = await client.post(
            "/v1/proxy/company-x/api/orders/ord-3/refund",
            json={"amount": 90, "splits": 0},
        )
        assert r3.status_code == 500

        inc_resp = await client.get("/v1/incidents")
        assert inc_resp.status_code == 200
        live_incidents = inc_resp.json()["incidents"]

    stop_info = rt.recorder.stop()
    records = rt.recorder.records(stop_info["trace_id"]) or []
    trace_file = trace_dir / "incident-company-x.jsonl"
    trace_file.write_text(to_jsonl(records), encoding="utf-8")
    await proxy_http.aclose()
    return trace_file, records, live_incidents


class TestRouteMapper:
    """Polyglot AST & File-System RouteMapper."""

    def test_maps_fastapi_apirouter_express_and_nextjs_routes(self, tmp_path: Path) -> None:
        (tmp_path / "orders.py").write_text(
            "from fastapi import APIRouter\n"
            "router = APIRouter(prefix='/api/v2')\n"
            "@router.post('/orders/{order_id}/refund')\n"
            "async def refund_order(order_id: str):\n"
            "    return {'ok': True}\n",
            encoding="utf-8",
        )
        (tmp_path / "server.ts").write_text(
            "import express from 'express';\n"
            "const app = express();\n"
            "app.post('/billing/:custId/charge', async (req, res) => res.json({}));\n",
            encoding="utf-8",
        )
        nx = tmp_path / "app" / "api" / "users" / "[id]"
        nx.mkdir(parents=True)
        (nx / "route.ts").write_text("export async function GET() { return Response.json({}); }\n", encoding="utf-8")

        mapper = RouteMapper(tmp_path)
        b_py = mapper.match("POST", "/api/v2/orders/ord-99/refund")
        assert b_py is not None and b_py.file == "orders.py" and b_py.handler_name == "refund_order"

        b_ts = mapper.match("POST", "/billing/cus_42/charge")
        assert b_ts is not None and b_ts.file == "server.ts" and b_ts.framework == "express"

        b_nx = mapper.match("GET", "/api/users/u-123")
        assert b_nx is not None and b_nx.framework == "nextjs" and b_nx.file.endswith("route.ts")


class TestTraceHealAndProofGate:
    """End-to-End Trace-to-Fix + Replay & 30% Chaos Proof Gate on a Real FastAPI App."""

    @pytest.mark.asyncio
    async def test_live_500_trace_healed_and_proven_under_replay_and_30pct_chaos(self, tmp_path: Path) -> None:
        proj = tmp_path / "company_x"
        proj.mkdir()
        (proj / "app.py").write_text(REAL_FASTAPI_CRASH_APP, encoding="utf-8")
        orig_bytes = (proj / "app.py").read_bytes()

        # 1. Capture live HTTP 500 failures through HiveGate proxy
        trace_file, records, live_incidents = await _capture_failing_trace_against_real_app(proj)
        assert len(live_incidents) >= 1
        assert live_incidents[0]["kind"] == "http_5xx"
        assert live_incidents[0]["occurrence_count"] == 2

        # 2. Run closed-loop heal_from_trace (deterministic zero-key mode)
        res = await heal_from_trace(trace_file, proj, llm=None, chaos_rate=0.30, pass_k=3)
        assert res["status"] == "proven"
        assert res["proposal_id"] is not None

        # 3. Verify mathematical Before vs. After Proof Card
        pc = res["proof_card"]
        assert pc["executed"] is True
        assert pc["proven"] is True
        assert pc["before"]["http_5xx"] == 2
        assert pc["after_clean"]["http_5xx"] == 0
        assert pc["chaos"]["fault_rate_pct"] == 30
        assert pc["chaos"]["pass_k_passed"] == 3
        assert pc["chaos"]["pass_k_total"] == 3
        assert "PROVEN" in format_proof_card_text(pc)

        # 4. Permanent regression test exported
        reg_path = Path(res["regression_path"])
        assert reg_path.is_file()
        reg_data = json.loads(reg_path.read_text(encoding="utf-8"))
        assert reg_data["format"] == "hivegate-regression-test/1"

        # 5. Live code was NEVER modified yet!
        assert (proj / "app.py").read_bytes() == orig_bytes

        # 6. Human approves & applies -> live app now returns HTTP 200 on the exact crashing payload!
        st = ProposalStore(proj)
        st.approve(res["proposal_id"], by="founder")
        st.apply(res["proposal_id"])
        assert (proj / "app.py").read_bytes() != orig_bytes

        healed_app = _load_fastapi_app(proj / "app.py")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=healed_app, raise_app_exceptions=False),
            base_url="http://healed",
        ) as c:
            r_fixed = await c.post("/api/orders/ord-99/refund", json={"amount": 50, "splits": 0})
            assert r_fixed.status_code == 200
            assert r_fixed.json()["status"] == "refunded"

    @pytest.mark.asyncio
    async def test_llm_trace_grounded_heal_for_custom_logic_crash(self, tmp_path: Path) -> None:
        proj = tmp_path / "logic_svc"
        proj.mkdir()
        (proj / "app.py").write_text(
            "from fastapi import FastAPI, Request\n"
            "app = FastAPI()\n"
            "@app.post('/api/discount')\n"
            "async def apply_discount(request: Request):\n"
            "    body = await request.json()\n"
            "    pct = body.get('pct', 0)\n"
            "    if pct < 0:\n"
            "        raise ValueError('negative discount')\n"
            "    return {'price': 100 * (1 - pct / 100.0)}\n",
            encoding="utf-8",
        )
        records = [
            {"kind": "meta", "trace_id": "t-logic", "policy": {"default": "allow", "rules": []}},
            {
                "kind": "call",
                "seq": 1,
                "agent_id": "pricing-bot",
                "goal_id": "g-logic",
                "request": {"method": "POST", "path": "/api/discount", "tool": "proxy:pricing", "body": {"pct": -10}},
                "decision": "upstream_error",
                "upstream": {"status": 500, "latency_ms": 5.0},
                "status": "error",
            },
        ]

        async def fake_waxsmith_llm(prompt: str) -> str:
            assert "negative" in prompt or "pct" in prompt
            return json.dumps(
                {
                    "old": "    if pct < 0:\n        raise ValueError('negative discount')",
                    "new": "    if pct < 0:\n        pct = 0",
                    "reason": "Clamp negative discount pct to 0 instead of crashing with 500 ValueError",
                }
            )

        res = await heal_from_trace(records, proj, llm=fake_waxsmith_llm, chaos_rate=0.30, pass_k=2)
        assert res["status"] == "proven"
        assert res["proof_card"]["before"]["http_5xx"] == 1
        assert res["proof_card"]["after_clean"]["http_5xx"] == 0
        assert res["proof_card"]["chaos"]["pass_k_passed"] == 2

    def test_cli_heal_watch_and_tui_proof_card(self, tmp_path: Path) -> None:
        proj = tmp_path / "cli_svc"
        proj.mkdir()
        (proj / "app.py").write_text(REAL_FASTAPI_CRASH_APP, encoding="utf-8")
        trace_file, _, _ = asyncio.run(_capture_failing_trace_against_real_app(proj))

        # 1. `hivegate heal` CLI
        rc_heal = gateway_cli_main(["heal", str(trace_file), "--project", str(proj), "--no-llm", "--pass-k", "2"])
        assert rc_heal == 0

        # 2. `hivegate watch --once` CLI
        rc_watch = gateway_cli_main(
            ["watch", "--project", str(proj), "--trace-dir", str(proj / "traces"), "--no-llm", "--once"]
        )
        assert rc_watch == 0

        # 3. TUI `/heal` renders dark Rich Proof Card
        buf = StringIO()
        con = Console(file=buf, force_terminal=False, width=100)
        tui = HiveGateConsole(console=con)
        assert tui.execute_line(f"/heal {trace_file} {proj} --no-llm", interactive=False) is True
        out = buf.getvalue()
        assert "Trace-to-Fix Proof Card" in out
        assert "PROVEN" in out


class TestDualLayerEdgeShield:
    """Layer 1 (<50ms Edge Shield) + Layer 2 (Shadow Code Patch) synchronized remediation."""

    @pytest.mark.asyncio
    async def test_instant_edge_shield_stops_500s_under_50ms_while_code_patch_waits_in_shadow(
        self, tmp_path: Path
    ) -> None:
        proj = tmp_path / "prod_orders"
        proj.mkdir()
        (proj / "app.py").write_text(REAL_FASTAPI_CRASH_APP, encoding="utf-8")
        orig_bytes = (proj / "app.py").read_bytes()

        live_app = _load_fastapi_app(proj / "app.py")
        proxy_http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=live_app, raise_app_exceptions=False),
            base_url="http://orders-prod",
        )
        gw_app = create_gateway_app(proxy_client=proxy_http)
        rt = gw_app.state.runtime
        rt.recorder.trace_dir = proj / "traces"
        rt.register_target(
            UpstreamTarget(target_id="orders", base_url="http://orders-prod", allowed_methods=["GET", "POST"])
        )
        rt.recorder.start(trace_id="inc-2am")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://gw") as client:
            # 1. Healthy call succeeds, malformed calls crash unpatched backend with HTTP 500
            r_ok = await client.post(
                "/v1/proxy/orders/api/orders/ord-1/refund",
                json={"amount": 80, "currency": "USD", "splits": 2},
            )
            assert r_ok.status_code == 200

            r_bad1 = await client.post(
                "/v1/proxy/orders/api/orders/ord-2/refund",
                json={"amount": 50, "splits": 0},
            )
            r_bad2 = await client.post(
                "/v1/proxy/orders/api/orders/ord-3/refund",
                json={"amount": 90, "splits": 0},
            )
            assert r_bad1.status_code == 500 and r_bad2.status_code == 500

            stop_info = rt.recorder.stop()
            recs = rt.recorder.records(stop_info["trace_id"]) or []
            trace_file = proj / "traces" / "inc-2am.jsonl"
            trace_file.parent.mkdir(parents=True, exist_ok=True)
            trace_file.write_text(to_jsonl(recs), encoding="utf-8")

            # 2. Dual-Layer heal: auto-shields live GatewayRuntime in <50ms AND builds Layer 2 shadow patch
            res = await heal_from_trace(
                trace_file,
                proj,
                llm=None,
                pass_k=2,
                auto_shield_runtime=rt,
            )
            assert res["status"] == "proven"
            assert res["proposal_id"] is not None

            es = res["edge_shield"]
            assert es is not None
            assert es["replay_verification"]["verified_zero_regressions"] is True
            assert es["replay_verification"]["before_5xx"] == 2
            assert es["replay_verification"]["after_5xx"] == 0
            assert es["hot_reloaded"] is True
            assert es["reload_latency_ms"] < 50.0
            assert Path(es["yaml_path"]).is_file()

            # 3. Live app.py is STILL UNTOUCHED (Layer 2 waiting in shadow/), YET production is already saved!
            assert (proj / "app.py").read_bytes() == orig_bytes

            r_saved = await client.post(
                "/v1/proxy/orders/api/orders/ord-999/refund",
                json={"amount": 50, "splits": 0},
            )
            assert r_saved.status_code == 200
            assert r_saved.headers.get("x-schema-repaired") == "true"
            assert r_saved.json()["status"] == "refunded"

            # Healthy calls continue working identically (0 regressions)
            r_healthy = await client.post(
                "/v1/proxy/orders/api/orders/ord-1000/refund",
                json={"amount": 80, "currency": "EUR", "splits": 4},
            )
            assert r_healthy.status_code == 200
            assert r_healthy.json()["currency"] == "EUR"
            assert r_healthy.json()["per_split"] == 20.0

            # 4. Retire the temporary Layer 1 shield via API
            sid = es["shield"]["shield_id"]
            r_list = await client.get("/v1/shields", params={"active_only": True})
            assert r_list.status_code == 200 and r_list.json()["count"] == 1

            r_ret = await client.post(f"/v1/shields/{sid}/retire")
            assert r_ret.status_code == 200
            assert r_ret.json()["reload_latency_ms"] < 50.0

            # Once retired (without applying Layer 2), the unpatched backend crashes again—proving clean rollback of shield
            r_after_retire = await client.post(
                "/v1/proxy/orders/api/orders/ord-1001/refund",
                json={"amount": 50, "splits": 0},
            )
            assert r_after_retire.status_code == 500

        await proxy_http.aclose()

    @pytest.mark.asyncio
    async def test_zero_dropped_connections_during_concurrent_hot_reload(self) -> None:
        async def slow_ok(request: Any) -> JSONResponse:
            await asyncio.sleep(0.015)
            return JSONResponse({"ok": True})

        upstream_app = Starlette(routes=[Route("/work", slow_ok, methods=["POST"])])
        proxy_http = httpx.AsyncClient(transport=httpx.ASGITransport(app=upstream_app), base_url="http://svc")
        gw_app = create_gateway_app(proxy_client=proxy_http)
        rt = gw_app.state.runtime
        rt.register_target(UpstreamTarget(target_id="svc", base_url="http://svc", allowed_methods=["POST"]))

        shield = EdgeShield(
            shield_id="shield-concurrent-1",
            incident_id="inc-burst",
            kind="admission_cap",
            description="Cap concurrency to 3 during burst",
            admission_maximum=3,
        )

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://gw") as client:
            async def one_req(i: int) -> int:
                r = await client.post("/v1/proxy/svc/work", json={"req": i}, headers={"X-Agent-Id": f"worker-{i}"})
                return r.status_code

            async def reload_midflight() -> float:
                await asyncio.sleep(0.005)
                res = await rt.hot_reload.apply_shield(shield)
                await asyncio.sleep(0.005)
                await rt.hot_reload.retire_shield(shield.shield_id)
                return float(res["reload_latency_ms"])

            tasks = [one_req(i) for i in range(20)]
            results, reload_ms = await asyncio.gather(asyncio.gather(*tasks), reload_midflight())
            assert all(code == 200 for code in results)
            assert reload_ms < 50.0

        await proxy_http.aclose()

    @pytest.mark.asyncio
    async def test_loop_breaker_shield_quarantines_offending_agent_only(self) -> None:
        async def ok_handler(request: Any) -> JSONResponse:
            return JSONResponse({"ok": True})

        upstream_app = Starlette(routes=[Route("/run", ok_handler, methods=["POST"])])
        proxy_http = httpx.AsyncClient(transport=httpx.ASGITransport(app=upstream_app), base_url="http://svc")
        gw_app = create_gateway_app(proxy_client=proxy_http)
        rt = gw_app.state.runtime
        rt.register_target(UpstreamTarget(target_id="svc", base_url="http://svc", allowed_methods=["POST"]))

        inc = RuntimeIncident(
            incident_id="inc-loop-9",
            kind="semantic_loop",
            severity="high",
            method="POST",
            path="/run",
            tool="proxy:svc",
            status_code=429,
            agent_id="runaway-bot-7",
            occurrence_count=5,
            sample_request_body={"prompt": "retry forever"},
            sample_reason="semantic_ping_pong",
            max_latency_ms=12.0,
        )
        shield = synthesize_edge_shield(inc)
        assert shield.kind == "loop_breaker"

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://gw") as client:
            r_apply = await client.post("/v1/shields/apply", json={"shield": shield.to_dict()})
            assert r_apply.status_code == 200
            assert r_apply.json()["reload_latency_ms"] < 50.0

            # Offending looping agent is blocked immediately (HTTP 403)
            r_blocked = await client.post("/v1/proxy/svc/run", headers={"X-Agent-Id": "runaway-bot-7"}, json={"prompt": "x"})
            assert r_blocked.status_code == 403
            assert r_blocked.json()["reason"] == "edge_shield_loop_quarantined"

            # Innocent healthy agent is completely unaffected (0 regressions!)
            r_innocent = await client.post("/v1/proxy/svc/run", headers={"X-Agent-Id": "healthy-bot-1"}, json={"prompt": "x"})
            assert r_innocent.status_code == 200

        await proxy_http.aclose()


BROKEN_REACT_TSX = """import React, { useEffect, useState } from "react";

const OPENAI_API_KEY = "sk-live-secret-token-1234567890";
const stripeKey = process.env.NEXT_PUBLIC_STRIPE_SECRET;

export function RefundButton({ orderId }: { orderId: string }) {
  const [status, setStatus] = useState("idle");

  useEffect(() => {
    fetch("/api/health");
  });

  async function triggerRefund() {
    const res = await fetch(`/api/orders/${orderId}/refund`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ amount: 50, splits: 0 })
    });
    setStatus(res.ok ? "done" : "error");
  }

  return <button onClick={triggerRefund}>{status}</button>;
}
"""

BROKEN_EXPRESS_TS = """import express from "express";
import cors from "cors";
const app = express();
app.use(cors({ origin: "*", credentials: true }));
"""

BROKEN_DOCKERFILE = """FROM python:3.12-slim
WORKDIR /app
COPY . .
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
"""

BROKEN_COMPOSE = """services:
  api:
    build: .
    environment:
      - DEBUG=true
"""


class TestPolyglotFullStack:
    """Polyglot TS/JS/React/Next.js + Python + Dockerfile/Compose Swarm + Contract Drift."""

    def test_polyglot_swarm_fixes_react_express_python_dockerfile_and_compose(self, tmp_path: Path) -> None:
        proj = tmp_path / "fullstack_app"
        (proj / "frontend").mkdir(parents=True)
        (proj / "backend").mkdir(parents=True)
        (proj / "tests").mkdir(parents=True)

        (proj / "frontend" / "RefundButton.tsx").write_text(BROKEN_REACT_TSX, encoding="utf-8")
        (proj / "frontend" / "cors_server.ts").write_text(BROKEN_EXPRESS_TS, encoding="utf-8")
        (proj / "backend" / "client.py").write_text(
            "import requests\ndef ping():\n    return requests.get('https://api.example.com')\n",
            encoding="utf-8",
        )
        (proj / "Dockerfile").write_text(BROKEN_DOCKERFILE, encoding="utf-8")
        (proj / "docker-compose.yml").write_text(BROKEN_COMPOSE, encoding="utf-8")
        (proj / "tests" / "test_smoke.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")

        res = asyncio.run(run_swarm(proj, run_tests=True))
        pid = res["proposal_id"]
        assert pid is not None
        st = ProposalStore(proj)
        shadow = proj / ".hivegate" / "proposals" / pid / "shadow"

        # 1. React TSX fixed: hardcoded secret removed, NEXT_PUBLIC secret stripped, useEffect loop fixed, fetch timeout added
        tsx_new = (shadow / "frontend" / "RefundButton.tsx").read_text(encoding="utf-8")
        assert "sk-live-secret-token-1234567890" not in tsx_new
        assert "process.env.OPENAI_API_KEY" in tsx_new
        assert "NEXT_PUBLIC_STRIPE_SECRET" not in tsx_new
        assert "process.env.STRIPE_SECRET" in tsx_new
        assert "AbortSignal.timeout(10000)" in tsx_new
        assert "}, []);" in tsx_new

        # Secret was redacted from review diff!
        diff_txt = st.diff(pid)
        assert "sk-live-secret-token-1234567890" not in diff_txt

        # .env.example generated with both JS & Next.js env var names
        env_ex = (shadow / ".env.example").read_text(encoding="utf-8")
        assert "OPENAI_API_KEY=" in env_ex
        assert "STRIPE_SECRET=" in env_ex

        # 2. Express CORS wildcard + credentials fixed
        cors_new = (shadow / "frontend" / "cors_server.ts").read_text(encoding="utf-8")
        assert "credentials: false" in cors_new

        # 3. Python backend fixed
        py_new = (shadow / "backend" / "client.py").read_text(encoding="utf-8")
        assert "timeout=10" in py_new

        # 4. Dockerfile & docker-compose fixed
        df_new = (shadow / "Dockerfile").read_text(encoding="utf-8")
        assert "USER 10001:10001" in df_new
        assert "HEALTHCHECK" in df_new
        dc_new = (shadow / "docker-compose.yml").read_text(encoding="utf-8")
        assert "DEBUG=false" in dc_new

    @pytest.mark.asyncio
    async def test_heal_fixes_both_fastapi_backend_and_react_frontend_contract_drift_plus_smoke_probe(
        self, tmp_path: Path
    ) -> None:
        proj = tmp_path / "contract_fullstack"
        (proj / "frontend").mkdir(parents=True)
        (proj / "app.py").write_text(REAL_FASTAPI_CRASH_APP, encoding="utf-8")
        (proj / "frontend" / "RefundButton.tsx").write_text(BROKEN_REACT_TSX, encoding="utf-8")

        # 1. Capture live 500s caused by frontend sending {amount: 50, splits: 0} (missing currency, zero splits)
        trace_file, _, _ = await _capture_failing_trace_against_real_app(proj)

        # 2. Heal heals Layer 1 Edge Shield + Layer 2 FastAPI app.py + Layer 2 React RefundButton.tsx!
        res = await heal_from_trace(trace_file, proj, llm=None, pass_k=2)
        assert res["status"] == "proven"
        pid = res["proposal_id"]
        assert pid is not None

        corrected = res["manifest"]["corrected_files"]
        assert "app.py" in corrected
        assert "frontend/RefundButton.tsx" in corrected

        shadow = proj / ".hivegate" / "proposals" / pid / "shadow"
        fe_fixed = (shadow / "frontend" / "RefundButton.tsx").read_text(encoding="utf-8")
        assert 'currency: "USD"' in fe_fixed
        assert "splits: 1" in fe_fixed

        # 3. Live HTTP Smoke Probe confirms /health returns 200 on the patched shadow FastAPI app!
        smoke = await run_http_smoke_probe(shadow, "app.py:app", routes=("/health",))
        assert smoke["ok"] is True
        assert smoke["results"][0]["status_code"] == 200


class TestCanaryAndWatchdog:
    """Canary Dark-Mirror, Progressive Rollout & Autonomous SLO Auto-Rollback."""

    @pytest.mark.asyncio
    async def test_dark_mirror_and_progressive_canary_rollout_and_halt(self) -> None:
        async def primary_ok(request: Any) -> JSONResponse:
            return JSONResponse({"version": "v1", "price": 100})

        async def canary_ok(request: Any) -> JSONResponse:
            return JSONResponse({"version": "v2", "price": 100, "extra_field": True})

        async def router_app(scope: Any, receive: Any, send: Any) -> None:
            host = next((v.decode() for k, v in scope.get("headers", []) if k.lower() == b"host"), "")
            app = canary_ok if "canary" in host else primary_ok
            target = Starlette(routes=[Route("/items", app, methods=["GET"])])
            await target(scope, receive, send)

        proxy_http = httpx.AsyncClient(transport=httpx.ASGITransport(app=router_app), base_url="http://primary")
        gw_app = create_gateway_app(proxy_client=proxy_http)
        rt = gw_app.state.runtime
        rt.register_target(UpstreamTarget(target_id="svc", base_url="http://primary", allowed_methods=["GET"]))
        rt.register_target(UpstreamTarget(target_id="svc-canary", base_url="http://canary", allowed_methods=["GET"]))

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://gw") as client:
            # 1. Configure Dark-Mirror mode
            rc = await client.post(
                "/v1/canary/configure",
                json={"primary_target_id": "svc", "canary_target_id": "svc-canary", "mode": "dark_mirror"},
            )
            assert rc.status_code == 200

            # Live user gets Primary v1 response AND W3C traceparent header
            r1 = await client.get("/v1/proxy/svc/items")
            assert r1.status_code == 200
            assert r1.json()["version"] == "v1"
            assert parse_traceparent(r1.headers.get("traceparent", "")) is not None

            await client.post("/v1/canary/flush")
            st = (await client.get("/v1/canary/status", params={"target_id": "svc"})).json()["canary"]
            assert st["metrics"]["mirror_comparisons"] == 1
            assert st["metrics"]["mirror_mismatches"] == 1  # caught extra_field schema diff silently!

            # 2. Promote dark_mirror -> 10% -> 25% -> 50% -> 100%
            for expected_pct in (10, 25, 50, 100):
                rp = await client.post("/v1/canary/promote", json={"primary_target_id": "svc"})
                assert rp.status_code == 200
                assert rp.json()["config"]["weight_pct"] == expected_pct

            r_full = await client.get("/v1/proxy/svc/items?q=2")
            assert r_full.status_code == 200
            assert r_full.json()["version"] == "v2"
            assert r_full.headers.get("x-hivegate-canary") == "svc-canary"

            # 3. Halt snaps immediately back to primary v1
            rh = await client.post("/v1/canary/halt", json={"primary_target_id": "svc"})
            assert rh.status_code == 200 and rh.json()["config"]["mode"] == "off"
            r_back = await client.get("/v1/proxy/svc/items?q=3")
            assert r_back.json()["version"] == "v1"

        await proxy_http.aclose()

    @pytest.mark.asyncio
    async def test_autonomous_slo_watchdog_auto_rolls_back_after_two_breaches(self, tmp_path: Path) -> None:
        proj = tmp_path / "prod_svc"
        proj.mkdir()
        orig_src = "import requests\ndef get_user():\n    return requests.get('https://u.example')\n"
        (proj / "service.py").write_text(orig_src, encoding="utf-8")

        res = await run_swarm(proj, run_tests=False)
        pid = res["proposal_id"]
        assert pid is not None
        st = ProposalStore(proj)
        st.approve(pid, by="ops")
        st.apply(pid)
        assert "timeout=10" in (proj / "service.py").read_text(encoding="utf-8")

        gw_app = create_gateway_app(upstream_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=Starlette()), base_url="http://u"))
        rt = gw_app.state.runtime
        # Keep Layer 1 Edge Shield active during rollout
        sh = EdgeShield(shield_id="sh-rollout-1", incident_id="inc-1", kind="admission_cap", description="Guard", admission_maximum=2)
        await rt.hot_reload.apply_shield(sh)
        rt.canary.configure("svc", "svc-canary", mode="split", weight_pct=25, proposal_id=pid)

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://gw") as client:
            reg = await client.post(
                "/v1/watchdog/register",
                json={
                    "proposal_id": pid,
                    "project_root": str(proj),
                    "target_id": "svc",
                    "shield_id": "sh-rollout-1",
                    "baseline_p99_ms": 50.0,
                    "consecutive_breach_limit": 2,
                },
            )
            assert reg.status_code == 200
            dep_id = reg.json()["deployment"]["deployment_id"]

            # Window 1 breach -> warning only (consecutive_breaches == 1)
            w1 = (await client.post("/v1/watchdog/check", json={"deployment_id": dep_id, "errors_5xx": 2, "p99_latency_ms": 95.0})).json()
            assert w1["breached"] is True
            assert w1["triggered_rollback"] is False

            # Window 2 consecutive breach -> AUTONOMOUS ROLLBACK!
            w2 = (await client.post("/v1/watchdog/check", json={"deployment_id": dep_id, "errors_5xx": 3, "p99_latency_ms": 120.0})).json()
            assert w2["triggered_rollback"] is True
            assert w2["status"] == "rolled_back"
            assert w2["edge_shield_retained"] == "sh-rollout-1"

        # Original file automatically restored, canary halted, AND Layer 1 shield STILL active!
        assert (proj / "service.py").read_text(encoding="utf-8") == orig_src
        assert st.load(pid)["status"] == "rolled_back"
        assert rt.canary.get_config("svc").mode == "off"
        assert rt.hot_reload.list_shields(active_only=True)[0]["shield_id"] == "sh-rollout-1"


class TestEnterpriseAuthOtelGitAndSDK:
    """Signed RBAC, OTLP Export, ROI Ledger, Proof-Backed --git-branch, ADK/LangGraph & Browser API."""

    @pytest.mark.asyncio
    async def test_signed_rbac_otel_export_and_roi_ledger(self, tmp_path: Path) -> None:
        proj = tmp_path / "rbac_proj"
        proj.mkdir()
        (proj / "app.py").write_text("import requests\nrequests.get('https://x.example')\n", encoding="utf-8")
        res = await run_swarm(proj, run_tests=False)
        pid = res["proposal_id"]
        assert pid is not None

        gw_app = create_gateway_app(upstream_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=Starlette()), base_url="http://u"))
        rt = gw_app.state.runtime
        rt.auth.enforce_rbac = True
        await rt.metrics.record("deduplicated", goal_id="g1")
        await rt.metrics.record("loop_detected", goal_id="g1")
        rt.recorder.start(trace_id="t-otel")
        rt.recorder.record("call", agent_id="a1", goal_id="g1", request={"method": "POST", "path": "/tools/read", "tool": "read"}, decision="admitted", status="ok")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://gw") as client:
            tok_viewer = (await client.post("/v1/auth/token", json={"actor": "intern", "role": "viewer"})).json()["token"]
            tok_approver = (await client.post("/v1/auth/token", json={"actor": "cto", "role": "approver"})).json()["token"]

            # Missing token -> 403
            r_no = await client.post(f"/v1/proposals/{pid}/approve", json={"path": str(proj)})
            assert r_no.status_code == 403

            # Viewer token -> 403 insufficient_role
            r_view = await client.post(
                f"/v1/proposals/{pid}/approve",
                headers={"Authorization": f"Bearer {tok_viewer}"},
                json={"path": str(proj)},
            )
            assert r_view.status_code == 403
            assert "insufficient_role" in r_view.json()["reason"]

            # Approver token -> 200 + cryptographically signed audit entry
            r_ok = await client.post(
                f"/v1/proposals/{pid}/approve",
                headers={"Authorization": f"Bearer {tok_approver}"},
                json={"path": str(proj)},
            )
            assert r_ok.status_code == 200
            signed_audit = r_ok.json()["signed_audit"]
            assert rt.auth.verify_audit_entry(signed_audit) is True

            # OTLP JSON export includes both gateway & hivebots spans
            otel = (await client.get("/v1/otel/export", params={"path": str(proj)})).json()
            assert otel["summary"]["gateway_spans"] >= 1
            assert otel["summary"]["hivebots_spans"] >= 1
            assert len(otel["resourceSpans"]) == 1

            # ROI Ledger computes real USD saved & incidents prevented
            roi = (await client.get("/v1/roi", params={"path": str(proj)})).json()
            assert roi["total_usd_saved"] > 0.0
            assert roi["reliability"]["duplicate_calls_avoided"] >= 1
            assert roi["swarm_velocity"]["total_proposals"] >= 1

    def test_git_branch_proof_backed_commit_in_isolated_repo(self, tmp_path: Path) -> None:
        repo = tmp_path / "git_proj"
        repo.mkdir()
        subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "ci@hivegate.test"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "HiveGate Test"], cwd=repo, check=True)
        (repo / ".gitignore").write_text(".hivegate/\n", encoding="utf-8")
        (repo / "api.py").write_text("import requests\nrequests.get('https://a.example')\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
        base_branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()

        res = asyncio.run(run_swarm(repo, run_tests=False))
        pid = res["proposal_id"]
        assert pid is not None
        ProposalStore(repo).approve(pid, by="founder")

        git_res = apply_to_git_branch(repo, pid)
        assert git_res["branch"] == f"hivebots/{pid}"
        assert git_res["base_branch"] == base_branch
        log_msg = subprocess.run(["git", "log", "-1", "--pretty=%B"], cwd=repo, capture_output=True, text=True).stdout
        assert pid in log_msg

    @pytest.mark.asyncio
    async def test_google_adk_and_langgraph_sdk_wrappers_and_browser_workbench_api(self, tmp_path: Path) -> None:
        async def ok_tool(request: Any) -> JSONResponse:
            body = await request.json()
            return JSONResponse({"echo": body})

        backend = Starlette(routes=[Route("/tools/search", ok_tool, methods=["POST"])])
        gw_app = create_gateway_app(upstream_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://b"))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://gw") as hc:
            client = GatewayClient(base_url="http://gw", client=hc)
            await client.create_goal("g-sdk", max_calls=10)

            adk_fn = google_adk_tool(client, "search", "Search docs safely", goal_id="g-sdk", agent_id="adk-agent")
            assert adk_fn.__name__ == "search" and "Search" in adk_fn.__doc__
            adk_out = await adk_fn(query="hivegate")
            assert adk_out == {"echo": {"query": "hivegate"}}

            lg_spec = langgraph_tool(client, "search", "LangGraph search")
            lg_out = await lg_spec["coroutine"]({"query": "langgraph"}, goal_id="g-sdk", agent_id="lg-agent")
            assert lg_out == {"echo": {"query": "langgraph"}}

        # Browser Section 11 APIs on test project/server.py
        server_path = Path(__file__).resolve().parent.parent / "test project" / "server.py"
        spec = importlib.util.spec_from_file_location("_test_ui_server_workbench", str(server_path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ui_app = mod.create_projects_app()

        sample_proj = tmp_path / "ui_target"
        sample_proj.mkdir()
        (sample_proj / "mod.py").write_text("import requests\nrequests.get('https://u.example')\n", encoding="utf-8")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=ui_app), base_url="http://ui") as uc:
            r_fix = await uc.post("/api/hivebots/fix", json={"path": str(sample_proj), "llm": False, "run_tests": False})
            assert r_fix.status_code == 200
            pid = r_fix.json()["proposal_id"]
            assert pid is not None

            r_app = await uc.post(f"/api/hivebots/proposals/{pid}/approve", json={"path": str(sample_proj)})
            assert r_app.status_code == 200
            r_ap = await uc.post(f"/api/hivebots/proposals/{pid}/apply", json={"path": str(sample_proj)})
            assert r_ap.status_code == 200
            r_rb = await uc.post(f"/api/hivebots/proposals/{pid}/rollback", json={"path": str(sample_proj)})
            assert r_rb.status_code == 200
            r_roi = await uc.get("/api/roi", params={"path": str(sample_proj)})
            assert r_roi.status_code == 200 and r_roi.json()["status"] == "ok"
