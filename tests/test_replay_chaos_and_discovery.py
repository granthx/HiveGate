"""Trace recording, policy replay & diff, chaos fault sweeps, regression export, hidden-agent auto-fingerprinting, and multi-provider LLM router tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import httpx
import pytest
from gateway.cli import main as cli_main
from gateway.recorder import ALLOWED_DECISIONS, load_jsonl
from gateway.replay import (
    diff_traces,
    export_regression_test,
    replay_trace,
    run_chaos_matrix,
    run_regression_test,
)
import sys
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from gateway.discovery import HiddenAgentFingerprinter, normalize_system_prompt
from gateway.llm_provider import LLMProviderConfig, MultiProviderLLMEngine
from gateway.main import create_app as create_gateway_app
from gateway.models import UpstreamTarget
from gateway.recorder import load_jsonl


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStep0MeasuredAudit:
    """Verify real measured Exposed vs Gated audit numbers and saved proof."""

    def test_saved_aegis_measured_audit_json_and_trace_exist(self) -> None:
        audit_path = REPO_ROOT / "results" / "aegis_commerce_measured_audit.json"
        trace_path = REPO_ROOT / "traces" / "aegis-commerce-latest.jsonl"
        svg_path = REPO_ROOT / "results" / "aegis_commerce_measured_audit.svg"

        assert audit_path.exists(), "Saved measured audit JSON must exist in results/"
        assert trace_path.exists(), "Saved JSONL trace must exist in traces/"
        assert svg_path.exists(), "Saved SVG screenshot proof must exist in results/"

        data = json.loads(audit_path.read_text(encoding="utf-8"))
        direct = data["direct"]
        gateway = data["gateway"]

        # Exposed pass has real overload 429s and lost writes; Gated pass has 0
        assert direct["upstream_errors"] > 0
        assert direct["lost_updates"] > 0
        assert gateway["upstream_errors"] == 0
        assert gateway["lost_updates"] == 0
        assert gateway["deduplicated"] > 0
        assert gateway["calls_avoided"] > 0


class TestStep1TraceRecording:
    """Verify JSONL trace record schema and download endpoint."""

    def test_trace_jsonl_records_match_roadmap_schema(self) -> None:
        trace_path = REPO_ROOT / "traces" / "aegis-commerce-latest.jsonl"
        records = load_jsonl(trace_path)
        call_records = [r for r in records if r.get("kind") == "call"]
        assert len(call_records) >= 50

        decisions_seen = {r["decision"] for r in call_records}
        # Must capture gateway decisions, not just HTTP status
        assert "admitted" in decisions_seen
        assert ("deduped" in decisions_seen) or ("cache_hit" in decisions_seen)
        assert "blocked_policy" in decisions_seen
        assert "needs_approval" in decisions_seen
        assert "blocked_depth" in decisions_seen

        sample = call_records[0]
        assert "trace_id" in sample
        assert "seq" in sample
        assert "ts" in sample
        assert "agent_id" in sample
        assert "goal_id" in sample
        assert "depth" in sample
        assert "request" in sample and "body_hash" in sample["request"]
        assert "decision" in sample
        assert "upstream" in sample

        # Check state_version recorded on fenced writer calls
        writer_calls = [r for r in call_records if r.get("agent_id", "").startswith("writer-") and r.get("status") == "ok"]
        assert len(writer_calls) == 8
        assert all("state_version" in w and "before" in w["state_version"] and "after" in w["state_version"] for w in writer_calls)


class TestStep2ReplayAndPolicyDiff:
    """Replay a trace against a new policy or config and compute the diff."""

    @pytest.mark.asyncio
    async def test_policy_tightening_blocks_more_calls(self) -> None:
        records = load_jsonl(REPO_ROOT / "traces" / "aegis-commerce-latest.jsonl")
        strict_yaml = """
version: 1
default: allow
write_tools: [write, guarded_write, delete, refund]
rules:
  - name: read-only-agents-cannot-mutate
    agents: ["reader-*", "readonly-*"]
    tools: [write, guarded_write, delete, refund]
    decision: deny
    reason: read_only_agent
  - name: high-value-refund-needs-approval
    agents: ["support-*"]
    tools: [refund]
    decision: require_approval
    reason: high_value_refund
    when:
      field: amount
      gte: 20
"""
        replay_res = await replay_trace(records, policy_yaml=strict_yaml, max_depth=2)
        diff = diff_traces(records, replay_res)

        assert diff["status"] == "ok"
        assert len(diff["newly_blocked"]) >= 9  # $25 refund + 8 depth-3 tracer calls
        assert "This policy change blocks" in diff["summary"]
        assert "lost writes 0 to 0" in diff["summary"]

    @pytest.mark.asyncio
    async def test_policy_relaxation_and_unfenced_writes_diff(self) -> None:
        records = load_jsonl(REPO_ROOT / "traces" / "aegis-commerce-latest.jsonl")
        lax_yaml = """
version: 1
default: allow
write_tools: [write, guarded_write, delete, refund]
rules:
  - name: high-value-refund-needs-approval
    agents: ["support-*"]
    tools: [refund]
    decision: require_approval
    reason: high_value_refund
    when:
      field: amount
      gte: 500
"""
        replay_res = await replay_trace(records, policy_yaml=lax_yaml, bypass_fencing=True)
        diff = diff_traces(records, replay_res)

        assert len(diff["newly_allowed"]) >= 2  # delete + $280 refund now allowed!
        assert diff["metrics_diff"]["lost_writes"]["before"] == 0
        assert diff["metrics_diff"]["lost_writes"]["after"] > 0
        assert "allows" in diff["summary"]


class TestChaosMode:
    """Chaos fault injection at 0%, 10%, 30% fault rates."""

    @pytest.mark.asyncio
    async def test_chaos_survival_sweep_0_10_30(self) -> None:
        records = load_jsonl(REPO_ROOT / "traces" / "aegis-commerce-latest.jsonl")
        matrix = await run_chaos_matrix(records, fault_rates=(0.0, 0.10, 0.30), seed=42)

        assert matrix["status"] == "ok"
        pts = matrix["points"]
        assert [p["fault_rate_pct"] for p in pts] == [0, 10, 30]
        # Gated pass maintains 0 lost writes and >90% survival even at 30% fault rate
        for p in pts:
            assert p["gated_lost_writes"] == 0
            assert p["gated_survival_pct"] >= 90.0
            assert p["gated_survival_pct"] > p["exposed_survival_pct"]


class TestStep4RegressionTestExportAndCLI:
    """Export failed/blocked trace records as regression tests and run via CLI."""

    @pytest.mark.asyncio
    async def test_export_and_run_regression_test(self, tmp_path: Path) -> None:
        records = load_jsonl(REPO_ROOT / "traces" / "aegis-commerce-latest.jsonl")
        spec = export_regression_test(records, seq=86, save_dir=tmp_path)
        assert spec["format"] == "hivegate-regression-test/1"
        assert Path(spec["path"]).exists()

        res = await run_regression_test(spec)
        assert res["passed"] is True
        assert res["outcome"]["lost_writes"] == 0

    def test_cli_test_runner_passes_on_traces_dir(self) -> None:
        exit_code = cli_main(["test", str(REPO_ROOT / "traces")])
        assert exit_code == 0




class TestMultiProviderLLMEngine:
    """Gemini-first LLM engine with Groq, Ollama, and Zero-Key Offline fallback."""

    def test_auto_priority_gemini_over_groq_over_ollama_over_offline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.delenv("OLLAMA_HOST", raising=False)

        # 1. Zero keys -> offline deterministic
        cfg_off = LLMProviderConfig(provider="auto", gemini_api_key="", groq_api_key="", ollama_host="")
        assert cfg_off.resolve_provider()[0] == "offline"
        assert cfg_off.configured is False

        # 2. Ollama host only -> ollama
        cfg_ol = LLMProviderConfig(provider="auto", gemini_api_key="", groq_api_key="", ollama_host="http://127.0.0.1:11434")
        assert cfg_ol.resolve_provider()[0] == "ollama"

        # 3. Groq + Ollama -> groq
        cfg_gq = LLMProviderConfig(provider="auto", gemini_api_key="", groq_api_key="gsk_test", ollama_host="http://127.0.0.1:11434")
        assert cfg_gq.resolve_provider()[0] == "groq"

        # 4. Gemini + Groq + Ollama -> gemini wins
        cfg_gm = LLMProviderConfig(provider="auto", gemini_api_key="AIza_test", groq_api_key="gsk_test", ollama_host="http://127.0.0.1:11434")
        prov, endpoint, key, model = cfg_gm.resolve_provider()
        assert prov == "gemini"
        assert "generativelanguage.googleapis.com" in endpoint
        assert key == "AIza_test"
        assert "gemini" in model

    @pytest.mark.asyncio
    async def test_gemini_chat_json_parses_fenced_json_and_tracks_usage(self) -> None:
        async def fake_gemini(request: Any) -> JSONResponse:
            body = await request.json()
            assert body["model"] == "gemini-2.5-flash"
            return JSONResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": '```json\n{"verdict": "protected", "risk": "low"}\n```',
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250},
                }
            )

        mock_api = Starlette(routes=[Route("/v1beta/openai/chat/completions", fake_gemini, methods=["POST"])])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_api)) as mock_http:
            cfg = LLMProviderConfig(provider="gemini", gemini_api_key="AIza_mock_key", gemini_model="gemini-2.5-flash")
            engine = MultiProviderLLMEngine(config=cfg, http_client=mock_http)
            parsed, lat_ms, live, model_label = await engine.chat_json(
                "You are a security evaluator.",
                "Summarize trace.",
                fallback={"verdict": "fallback"},
            )
            assert live is True
            assert parsed["verdict"] == "protected"
            assert parsed["_provider"] == "gemini"
            assert parsed["_usage"]["total_tokens"] == 250
            assert "gemini" in model_label

    @pytest.mark.asyncio
    async def test_offline_zero_key_mode_succeeds_deterministically(self) -> None:
        cfg = LLMProviderConfig(provider="offline")
        engine = MultiProviderLLMEngine(config=cfg)
        parsed, lat_ms, live, model_label = await engine.chat_json(
            "System",
            "User",
            fallback={"executive_verdict": "deterministic ok"},
        )
        assert live is False
        assert parsed["executive_verdict"] == "deterministic ok"
        assert parsed["_provider"] == "offline"
        assert "offline" in model_label


class TestHiddenAgentDiscovery:
    """Unmask hidden backend agents from OpenAI, Gemini, Anthropic & MCP payloads."""

    def test_fingerprinter_unmasks_four_formats_and_collapses_dynamic_ids(self) -> None:
        fp = HiddenAgentFingerprinter()

        # 1 & 2: Two calls from the SAME OpenAI reader agent with different dynamic session IDs
        r1 = json.dumps({
            "model": "gemini-2.5-flash",
            "messages": [{"role": "system", "content": "You are an Inventory SQL Reader for session_101."}],
            "tools": [{"type": "function", "function": {"name": "read_inventory_sql"}}],
        }).encode()
        r2 = json.dumps({
            "model": "gemini-2.5-flash",
            "messages": [{"role": "system", "content": "You are an Inventory SQL Reader for session_999."}],
            "tools": [{"type": "function", "function": {"name": "read_inventory_sql"}}],
        }).encode()
        a1 = fp.inspect_request(r1, path="/chat/completions")
        a2 = fp.inspect_request(r2, path="/chat/completions")
        assert a1 is not None and a2 is not None
        assert a1.fingerprint_id == a2.fingerprint_id
        assert a1.call_count == 2
        assert a1.peak_concurrency == 2
        fp.finish_request(a1, json.dumps({"choices": [{"message": {"tool_calls": [{"function": {"name": "read_inventory_sql"}}]}}]}).encode())
        fp.finish_request(a2, None)

        # 3: Google Gemini native payload
        gem = json.dumps({
            "systemInstruction": {"parts": [{"text": "You are a Billing & Refund Agent for order_55."}]},
            "contents": [{"parts": [{"text": "Refund $280"}]}],
            "tools": [{"functionDeclarations": [{"name": "stripe_refund"}, {"name": "delete_audit_log"}]}],
        }).encode()
        a3 = fp.inspect_request(gem, path="/models/gemini-2.5-flash:generateContent")
        assert a3 is not None
        assert "destructive_tool_access" in a3.risk_flags
        fp.finish_request(a3, json.dumps({"candidates": [{"content": {"parts": [{"functionCall": {"name": "stripe_refund"}}]}}]}).encode())
        assert a3.emitted_tool_calls.get("stripe_refund") == 1

        # 4: Anthropic payload
        anth = json.dumps({
            "model": "claude-3-5-sonnet",
            "system": "You are a Swarm Orchestrator routing tickets.",
            "messages": [{"role": "user", "content": "Route ticket"}],
            "tools": [{"name": "dispatch_worker"}],
        }).encode()
        a4 = fp.inspect_request(anth, path="/v1/messages")
        assert a4 is not None
        fp.finish_request(a4, json.dumps({"content": [{"type": "tool_use", "name": "dispatch_worker"}]}).encode())
        assert a4.emitted_tool_calls.get("dispatch_worker") == 1

        # 5: MCP JSON-RPC payload
        mcp = json.dumps({"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "delete_customer_record"}}).encode()
        a5 = fp.inspect_request(mcp, path="/mcp")
        assert a5 is not None
        assert "destructive_tool_access" in a5.risk_flags
        fp.finish_request(a5, None)

        summary = fp.summary()
        assert summary["total_hidden_agents"] == 4
        assert summary["total_calls_observed"] == 5

    @pytest.mark.asyncio
    async def test_proxy_automatically_tags_hidden_agent_and_records_jsonl(self, tmp_path: Path) -> None:
        async def fake_upstream(request: Any) -> JSONResponse:
            return JSONResponse({
                "choices": [{"message": {"tool_calls": [{"function": {"name": "stripe_refund"}}]}}],
            })

        upstream_app = Starlette(routes=[Route("/chat/completions", fake_upstream, methods=["POST"])])
        proxy_http = httpx.AsyncClient(transport=httpx.ASGITransport(app=upstream_app), base_url="http://mock-llm")
        gw_app = create_gateway_app(proxy_client=proxy_http)
        rt = gw_app.state.runtime
        rt.recorder.trace_dir = tmp_path
        rt.register_target(UpstreamTarget(target_id="mock-llm", base_url="http://mock-llm", allowed_methods=["POST"]))
        rt.recorder.start(trace_id="hidden-proxy-test")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://gw") as client:
            payload = {
                "model": "gemini-2.5-flash",
                "messages": [{"role": "system", "content": "You are a Billing & Refund Executor."}],
                "tools": [{"type": "function", "function": {"name": "stripe_refund"}}],
            }
            # No X-Agent-Id header sent at all!
            resp = await client.post("/v1/proxy/mock-llm/chat/completions", json=payload)
            assert resp.status_code == 200
            assert resp.headers.get("x-discovered-agent-id", "").startswith("hidden-agent-")
            assert "Billing" in resp.headers.get("x-discovered-agent-role", "")

            disc = (await client.get("/v1/discovered")).json()
            assert disc["total_hidden_agents"] == 1
            assert disc["agents"][0]["emitted_tool_calls"]["stripe_refund"] == 1

        stop_info = rt.recorder.stop()
        recs = load_jsonl(stop_info["path"])
        call_recs = [r for r in recs if r.get("kind") == "call"]
        assert len(call_recs) == 1
        assert call_recs[0]["agent_id"].startswith("hidden-agent-")
        await proxy_http.aclose()


class TestCliInspectAndDiscoveryUIEndpoints:
    """control plane & 4: CLI `hivegate inspect` end-to-end + Unified UI API endpoints."""

    def test_cli_inspect_wraps_hidden_swarm_and_writes_jsonl_trace(self, tmp_path: Path) -> None:
        exit_code = cli_main([
            "inspect",
            "--mock",
            "--trace-dir",
            str(tmp_path),
            "--",
            sys.executable,
            str(REPO_ROOT / "examples" / "hidden_swarm.py"),
        ])
        assert exit_code == 0

        trace_files = list(tmp_path.glob("inspect-*.jsonl"))
        assert len(trace_files) == 1
        records = load_jsonl(trace_files[0])
        call_records = [r for r in records if r.get("kind") == "call"]
        assert len(call_records) == 12
        unique_agents = {r["agent_id"] for r in call_records}
        assert len(unique_agents) == 4

    @pytest.mark.asyncio
    async def test_ui_server_llm_config_and_discovered_endpoints(self) -> None:
        tp_dir = str(REPO_ROOT / "test project")
        if tp_dir not in sys.path:
            sys.path.insert(0, tp_dir)
        from server import create_projects_app  # type: ignore

        app = create_projects_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            # Configure offline mode
            r_off = await client.post("/api/config/llm", json={"provider": "offline"})
            assert r_off.status_code == 200
            assert r_off.json()["llm"]["provider"] == "offline"

            # Configure Gemini mode
            r_gem = await client.post("/api/config/llm", json={"provider": "gemini", "api_key": "AIza_demo_key", "model": "gemini-2.5-flash"})
            assert r_gem.status_code == 200
            assert r_gem.json()["llm"]["provider"] == "gemini"
            assert r_gem.json()["llm"]["model"] == "gemini-2.5-flash"

            # Simulate hidden swarm discovery and verify /api/discovered
            sim = await client.post("/api/discovered/simulate")
            assert sim.status_code == 200
            assert sim.json()["total_hidden_agents"] == 4

            disc = await client.get("/api/discovered")
            assert disc.status_code == 200
            assert disc.json()["total_hidden_agents"] == 4
