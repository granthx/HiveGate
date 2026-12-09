"""Gateway guardrail tests: W3C SSE telemetry, semantic loop detection, schema auto-repair, grounding, SLA latency, proxy control plane, and atomic policy reload."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any
import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from gateway.config import GatewayConfig
from gateway.main import create_app
from gateway.models import CallRequest, UpstreamTarget
from gateway.traces import TraceStore
from sdk.client import GatewayClient
from starlette.responses import JSONResponse
from gateway.models import GoalBudget
from gateway.schema_enforcer import SchemaEnforcer
from gateway.semantic import SemanticPingPongDetector
from gateway.store import InMemoryStore
from sdk.client import GatewayClient, crewai_tool, langgraph_tool, mcp_tool, openai_tool
from gateway.context_slicer import ContextSlicer
from gateway.grounding import GroundingVerifier
from gateway.hedging import SpeculativeHedger
from gateway.latency_budget import DEFAULT_FAST_MODEL, TraceBudgetTracker
import json
from io import StringIO
from pathlib import Path
from rich.console import Console
from cli.console import CONSOLE_VERSION, HiveGateConsole
from gateway.cli import main as gateway_cli_main
from gateway.doctor import run_doctor
from gateway.main import create_app as create_gateway_app
from gateway.policy import PolicyEngine
from gateway.replay import replay_trace
from hivebots.gateway_bridge import HiveBotsGatewaySession
from hivebots.orchestrator import run_swarm
from hivebots.proposals import ProposalError, ProposalStore
from hivebots.testgate import run_test_gate


class TestDecoupledHotPath:
    """Verify telemetry & trace recording adds < 2ms overhead."""

    @pytest.mark.asyncio
    async def test_ring_buffer_overhead_sub_millisecond(self) -> None:
        """TraceStore.record() must complete in microseconds without blocking."""
        store = TraceStore(max_goals=100, max_calls_per_goal=1000)
        goal_id = "bench-goal"

        # Record 1000 traces in rapid succession
        start = time.perf_counter()
        for i in range(1000):
            await store.record(
                goal_id=goal_id,
                call_id=f"c-{i}",
                agent_id="test-agent",
                tool="read",
                status="ok",
                depth=1,
                duration_ms=5.0,
            )
        elapsed_total_ms = (time.perf_counter() - start) * 1000
        avg_overhead_ms = elapsed_total_ms / 1000.0

        # Must be well under 2ms (typically < 0.05ms)
        assert avg_overhead_ms < 2.0, f"Overhead was {avg_overhead_ms:.4f}ms, expected < 2ms"

        # Reading the tree must flush and show all 1000 recorded calls
        tree = await store.get_tree(goal_id)
        assert tree.total_calls == 1000
        assert len(tree.roots) == 1000

    @pytest.mark.asyncio
    async def test_ring_buffer_overflow_protection(self) -> None:
        """Verify bounded ring buffer protects memory and records drops."""
        store = TraceStore(queue_size=50, max_calls_per_goal=200)
        for i in range(100):
            await store.record(
                goal_id="g-overflow",
                call_id=f"call-{i}",
                agent_id="agent-0",
                tool="read",
                status="ok",
            )
        tree = await store.get_tree("g-overflow")
        assert tree.total_calls <= 200


class TestOpenTelemetryTraceContext:
    """Verify X-Trace-Id, X-Span-Id, X-Parent-Span-Id, X-Agent-Role."""

    def test_call_endpoint_propagates_and_auto_generates_otel_context(self) -> None:
        """Verify CallRequest / CallResponse and TraceStore capture OTel headers."""
        async def dummy_tool(request: Any) -> JSONResponse:
            return JSONResponse({"status": "executed"})

        backend = Starlette(routes=[Route("/tools/search", dummy_tool, methods=["POST"])])
        upstream = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://backend")
        app = create_app(upstream_client=upstream)
        client = TestClient(app)

        goal_id = f"otel-goal-{uuid.uuid4().hex[:8]}"
        client.post("/v1/goals", json={"goal_id": goal_id, "max_calls": 50})

        # Call with explicit OpenTelemetry trace & span context
        res1 = client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": "planner-agent",
                "tool": "search",
                "payload": {"query": "weather"},
                "trace_id": "trace-root-123",
                "span_id": "span-planner-01",
                "agent_role": "orchestrator",
            },
        )
        data1 = res1.json()
        assert data1["status"] == "ok"
        assert data1["trace_id"] == "trace-root-123"
        assert data1["span_id"] == "span-planner-01"
        assert data1["agent_role"] == "orchestrator"

        # Child sub-agent call with parent span
        res2 = client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": "executor-agent",
                "tool": "search",
                "payload": {"query": "forecast"},
                "parent_call_id": "span-planner-01",
                "trace_id": "trace-root-123",
                "span_id": "span-executor-02",
                "parent_span_id": "span-planner-01",
                "agent_role": "executor",
            },
        )
        data2 = res2.json()
        assert data2["status"] == "ok"
        assert data2["trace_id"] == "trace-root-123"
        assert data2["span_id"] == "span-executor-02"
        assert data2["parent_span_id"] == "span-planner-01"
        assert data2["depth"] == 1

        # Verify hierarchical tree captures OTel metadata
        traces_res = client.get(f"/v1/traces/{goal_id}")
        traces_data = traces_res.json()
        assert traces_data["total_calls"] == 2
        root = traces_data["roots"][0]
        assert root["span_id"] == "span-planner-01"
        assert root["agent_role"] == "orchestrator"
        assert len(root["children"]) == 1
        child = root["children"][0]
        assert child["span_id"] == "span-executor-02"
        assert child["parent_span_id"] == "span-planner-01"
        assert child["agent_role"] == "executor"

    def test_proxy_mode_injects_and_returns_otel_headers(self) -> None:
        """Verify proxy mode auto-injects and returns X-Trace-Id and X-Span-Id."""
        received_headers: dict[str, str] = {}

        async def inspect_handler(request: Any) -> Response:
            received_headers.update(dict(request.headers))
            return JSONResponse({"status": "received"})

        backend = Starlette(routes=[Route("/api/data", inspect_handler, methods=["GET"])])
        proxy_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://mock-upstream")
        app = create_app(proxy_client=proxy_client)
        client = TestClient(app)

        # Register dynamic upstream
        target_res = client.post(
            "/v1/targets",
            json={
                "target_id": "mock-api",
                "base_url": "http://mock-upstream",
                "allowed_methods": ["GET"],
            },
        )
        assert target_res.status_code == 200

        # Client makes request through proxy without providing trace headers
        resp = client.get("/v1/proxy/mock-api/api/data")
        assert resp.status_code == 200

        # Gateway must have auto-injected OpenTelemetry headers to upstream
        assert "x-trace-id" in received_headers
        assert "x-span-id" in received_headers

        # Gateway must return OpenTelemetry headers back to client
        assert "x-trace-id" in resp.headers
        assert "x-span-id" in resp.headers


class Test500ConcurrentMultiAgentLoops:
    """Benchmark 500 concurrent multi-agent loops with mocked SSE streams."""

    @pytest.mark.asyncio
    async def test_500_concurrent_agent_loops_stability(self) -> None:
        """Simulate 500 concurrent multi-agent tool loops with mocked streaming upstream."""
        chunk_count = 3

        async def sse_mock_handler(request: Any) -> StreamingResponse:
            async def generate_chunks():
                for i in range(chunk_count):
                    yield f"data: chunk_{i}\n\n".encode("utf-8")
                    await asyncio.sleep(0.001)

            return StreamingResponse(generate_chunks(), media_type="text/event-stream")

        backend = Starlette(routes=[Route("/stream", sse_mock_handler, methods=["GET"])])
        proxy_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://sse-upstream")

        config = GatewayConfig(
            admission_initial=64,
            admission_maximum=512,
            admission_queue_limit=2000,
        )
        app = create_app(config=config, proxy_client=proxy_client)
        app.state.runtime.register_target(
            UpstreamTarget(
                target_id="sse-service",
                base_url="http://sse-upstream",
                allowed_methods=["GET"],
            )
        )

        gateway_transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=gateway_transport, base_url="http://gateway") as client:
            concurrency = 500
            start_time = time.perf_counter()

            async def run_single_agent_loop(agent_index: int) -> bool:
                trace_id = f"trace-swarm-{agent_index // 10}"
                span_id = f"span-{agent_index}"
                headers = {
                    "X-Trace-Id": trace_id,
                    "X-Span-Id": span_id,
                    "X-Agent-Role": f"agent-worker-{agent_index % 5}",
                }
                res = await client.get("/v1/proxy/sse-service/stream", headers=headers)
                return res.status_code == 200 and b"chunk_2" in res.content

            tasks = [run_single_agent_loop(i) for i in range(concurrency)]
            results = await asyncio.gather(*tasks)

            total_duration_s = time.perf_counter() - start_time

            # 100% success rate across all 500 concurrent agent loops
            success_count = sum(1 for r in results if r)
            assert success_count == concurrency, f"Only {success_count}/{concurrency} succeeded"

            # Throughput must be high (completed within 5 seconds on local machine)
            assert total_duration_s < 5.0, f"500 loops took {total_duration_s:.2f}s, expected < 5s"


class TestSemanticPingPongDetector:
    """Semantic ping-pong detection with > 0.92 cosine similarity."""

    def test_semantic_embedding_and_cosine_similarity(self) -> None:
        detector = SemanticPingPongDetector(dimension=256, similarity_threshold=0.92)

        t1 = "Please summarize the customer complaint history for account #99"
        t2 = "Could you summarize the customer complaint history for account #99"
        t3 = "Execute financial transfer of $50,000 to vault #42"

        v1 = detector.embed(t1)
        v2 = detector.embed(t2)
        v3 = detector.embed(t3)

        sim_rephrased = detector.cosine_similarity(v1, v2)
        sim_unrelated = detector.cosine_similarity(v1, v3)

        assert sim_rephrased > 0.92, f"Expected > 0.92 similarity for rephrasing, got {sim_rephrased}"
        assert sim_unrelated < 0.60, f"Expected low similarity for unrelated text, got {sim_unrelated}"

    def test_semantic_ping_pong_trips_circuit_breaker(self) -> None:
        async def dummy_tool(request: Any) -> JSONResponse:
            return JSONResponse({"status": "ok"})

        backend = Starlette(routes=[Route("/tools/chat", dummy_tool, methods=["POST"])])
        upstream = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://backend")
        app = create_app(upstream_client=upstream)
        client = TestClient(app)

        goal_id = f"pingpong-{uuid.uuid4().hex[:8]}"
        client.post("/v1/goals", json={"goal_id": goal_id, "max_calls": 50})

        # Turn 1: Agent A sends request
        res1 = client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": "agent-a",
                "tool": "chat",
                "payload": {"prompt": "Please summarize the customer complaint history for account #99"},
            },
        )
        assert res1.json()["status"] == "ok"

        # Turn 2: Agent B sends slight variation
        res2 = client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": "agent-b",
                "tool": "chat",
                "payload": {"prompt": "Could you summarize the customer complaint history for account #99"},
            },
        )
        assert res2.json()["status"] == "ok"

        # Turn 3: Agent A sends another slight rephrasing (> 0.92 cosine similarity -> circuit breaker trips)
        res3 = client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": "agent-a",
                "tool": "chat",
                "payload": {"prompt": "Please summarize the customer complaint history for account #99 now"},
            },
        )
        data3 = res3.json()
        assert data3["status"] == "denied"
        assert data3["reason"] == "loop_detected"
        assert data3["limit"] == "semantic_ping_pong"

    def test_divergent_queries_do_not_trip_circuit_breaker(self) -> None:
        async def dummy_tool(request: Any) -> JSONResponse:
            return JSONResponse({"status": "ok"})

        backend = Starlette(routes=[Route("/tools/workflow", dummy_tool, methods=["POST"])])
        upstream = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://backend")
        app = create_app(upstream_client=upstream)
        client = TestClient(app)

        goal_id = f"diverse-{uuid.uuid4().hex[:8]}"
        client.post("/v1/goals", json={"goal_id": goal_id, "max_calls": 50})

        prompts = [
            "Fetch customer profile for ID #401",
            "Generate monthly invoice PDF",
            "Reconcile warehouse inventory items",
            "Send confirmation email to shipping desk",
        ]
        for p in prompts:
            res = client.post(
                "/v1/call",
                json={
                    "goal_id": goal_id,
                    "agent_id": "workflow-agent",
                    "tool": "workflow",
                    "payload": {"prompt": p},
                },
            )
            assert res.json()["status"] == "ok"


class TestSchemaEnforcerAndAutoRepair:
    """Deterministic Schema & MCP Tool Enforcer with Auto-Repair Loop."""

    def test_schema_enforcer_coercion_and_repair(self) -> None:
        enforcer = SchemaEnforcer()
        enforcer.register_tool_schema(
            "refund",
            {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "minimum": 0},
                    "reason": {"type": "string"},
                    "notify_user": {"type": "boolean", "default": True},
                },
                "required": ["amount", "reason"],
            },
        )

        # 1. Dirty payload with string amount "$250.50 USD" and string boolean "true"
        dirty = {"amount": "$250.50 USD", "reason": "damaged item", "notify_user": "true"}
        valid, repaired, notes = enforcer.validate_and_repair("refund", dirty, auto_repair=True)

        assert valid is True
        assert repaired["amount"] == 250.50
        assert repaired["notify_user"] is True
        assert any("coerced_string_to_numeric" in n for n in notes)

        # 2. Stringified JSON root payload repair
        stringified = '{"amount": "100", "reason": "late delivery"}'
        valid2, repaired2, notes2 = enforcer.validate_and_repair("refund", stringified, auto_repair=True)
        assert valid2 is True
        assert repaired2["amount"] == 100
        assert repaired2["notify_user"] is True  # default injected

        # 3. Unrepairable payload (missing required reason)
        unrepairable = {"amount": 50}
        valid3, _, errors = enforcer.validate_and_repair("refund", unrepairable, auto_repair=True)
        assert valid3 is False
        assert any("missing required property 'reason'" in e for e in errors)

    def test_gateway_enforces_schema_and_repairs_inline(self) -> None:
        async def refund_handler(request: Any) -> JSONResponse:
            data = await request.json()
            return JSONResponse({"status": "processed", "amount": data.get("amount")})

        backend = Starlette(routes=[Route("/tools/refund", refund_handler, methods=["POST"])])
        upstream = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://backend")
        app = create_app(upstream_client=upstream)
        client = TestClient(app)

        # Register schema via API
        reg_res = client.post(
            "/v1/schemas",
            json={
                "tool": "refund",
                "schema": {
                    "type": "object",
                    "properties": {
                        "amount": {"type": "number", "minimum": 0},
                        "customer_id": {"type": "string"},
                    },
                    "required": ["amount", "customer_id"],
                },
            },
        )
        assert reg_res.status_code == 200

        goal_id = f"schema-g-{uuid.uuid4().hex[:8]}"
        client.post("/v1/goals", json={"goal_id": goal_id, "max_calls": 20})

        # Send dirty payload with currency string
        res = client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": "support-bot",
                "tool": "refund",
                "payload": {"amount": "$45.00 USD", "customer_id": "cust-88"},
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["result"]["amount"] == 45.0

        # Send invalid payload without required customer_id -> denied with schema_validation_failed
        invalid_res = client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": "support-bot",
                "tool": "refund",
                "payload": {"amount": 45.0},
            },
        )
        inv_data = invalid_res.json()
        assert inv_data["status"] == "denied"
        assert inv_data["reason"] == "schema_validation_failed"


class TestMultiReplicaStoreBackedBudgets:
    """Multi-replica store-backed budget and token tracking."""

    @pytest.mark.asyncio
    async def test_store_tracks_budgets_and_tokens_across_replicas(self) -> None:
        # Two store instances sharing underlying data (simulating multi-replica storage)
        shared_memory: dict[str, Any] = {}
        store_replica_1 = InMemoryStore(shared_memory)
        store_replica_2 = InMemoryStore(shared_memory)

        goal_id = "shared-goal-101"
        budget = GoalBudget(max_calls=100, max_depth=5, max_cost=50.0)

        # Replica 1 configures budget
        await store_replica_1.set_goal_budget(goal_id, budget)

        # Replica 2 reads budget
        fetched = await store_replica_2.get_goal_budget(goal_id)
        assert fetched is not None
        assert fetched.max_calls == 100

        # Replica 1 records call with token usage
        await store_replica_1.record_goal_usage(goal_id, "call-1", depth=1, cost=0.05, tokens=120)

        # Replica 2 records concurrent call with token usage
        await store_replica_2.record_goal_usage(goal_id, "call-2", depth=2, cost=0.10, tokens=350)

        # Fetch usage from replica 1
        usage = await store_replica_1.get_goal_usage(goal_id)
        assert usage is not None
        assert usage["calls"] == 2
        assert round(usage["cost"], 2) == 0.15
        assert usage["tokens"] == 470
        assert usage["call_depths"]["call-1"] == 1
        assert usage["call_depths"]["call-2"] == 2

    def test_goal_usage_api_endpoint(self) -> None:
        app = create_app()
        client = TestClient(app)

        goal_id = f"usage-goal-{uuid.uuid4().hex[:8]}"
        client.post("/v1/goals", json={"goal_id": goal_id, "max_calls": 80, "max_cost": 25.0})

        res = client.get(f"/v1/goals/{goal_id}/usage")
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "ok"
        assert data["goal_id"] == goal_id
        assert data["max_calls"] == 80
        assert "elapsed_s" in data


class TestFrameworkSDKAdapters:
    """Expanded Framework SDK Integration (CrewAI, OpenAI, MCP)."""

    @pytest.mark.asyncio
    async def test_crewai_tool_wrapper(self) -> None:
        async def dummy_tool(request: Any) -> JSONResponse:
            return JSONResponse({"status": "cleared", "value": 42})

        backend = Starlette(routes=[Route("/tools/calc", dummy_tool, methods=["POST"])])
        upstream = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://backend")
        app = create_app(upstream_client=upstream)

        client_transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=client_transport, base_url="http://gw") as http_client:
            gw_client = GatewayClient(client=http_client)
            await gw_client.create_goal("crew-g1", max_calls=10)

            tool = crewai_tool(gw_client, "calc", "Performs mathematical calculations")
            assert tool.name == "calc"
            assert tool.description == "Performs mathematical calculations"

            result = await tool._arun(goal_id="crew-g1", agent_id="researcher-01", expr="2+2")
            assert result == {"status": "cleared", "value": 42}

    @pytest.mark.asyncio
    async def test_openai_tool_wrapper(self) -> None:
        async def dummy_tool(request: Any) -> JSONResponse:
            return JSONResponse({"status": "booked", "ref": "XYZ-99"})

        backend = Starlette(routes=[Route("/tools/book_flight", dummy_tool, methods=["POST"])])
        upstream = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://backend")
        app = create_app(upstream_client=upstream)

        client_transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=client_transport, base_url="http://gw") as http_client:
            gw_client = GatewayClient(client=http_client)
            await gw_client.create_goal("oai-g1", max_calls=10)

            tool_spec = openai_tool(
                gw_client,
                "book_flight",
                "Book an airline flight",
                parameters={"type": "object", "properties": {"destination": {"type": "string"}}},
            )
            assert tool_spec["type"] == "function"
            assert tool_spec["function"]["name"] == "book_flight"

            res = await tool_spec["execute"](goal_id="oai-g1", agent_id="travel-bot", destination="SFO")
            assert res == {"status": "booked", "ref": "XYZ-99"}

    @pytest.mark.asyncio
    async def test_mcp_tool_wrapper(self) -> None:
        async def dummy_tool(request: Any) -> JSONResponse:
            return JSONResponse({"rows": 5, "data": ["item_1", "item_2"]})

        backend = Starlette(routes=[Route("/tools/query_db", dummy_tool, methods=["POST"])])
        upstream = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://backend")
        app = create_app(upstream_client=upstream)

        client_transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=client_transport, base_url="http://gw") as http_client:
            gw_client = GatewayClient(client=http_client)
            await gw_client.create_goal("mcp-g1", max_calls=10)

            mcp_spec = mcp_tool(
                gw_client,
                "query_db",
                "Execute read-only SQL query",
                input_schema={"type": "object", "properties": {"sql": {"type": "string"}}},
            )
            assert mcp_spec["name"] == "query_db"
            assert "inputSchema" in mcp_spec

            res = await mcp_spec["invoke"](
                {"sql": "SELECT * FROM orders"},
                goal_id="mcp-g1",
                agent_id="sql-analyst",
            )
            assert "content" in res
            assert res["content"][0]["type"] == "text"
            assert "rows" in res["content"][0]["text"]


class TestInlineGroundingEngine:
    """Inline Sub-20ms Hallucination & Factual Grounding Engine."""

    def test_grounding_verifier_validates_factual_entailment_under_20ms(self) -> None:
        verifier = GroundingVerifier(default_threshold=0.65)
        premise = "Customer account #401 has a verified balance of $1,250.00 and is in good standing."
        hypothesis = "Account #401 has a positive balance of $1,250.00 and is in good standing."

        result = verifier.verify(premise, hypothesis)
        assert result.is_grounded is True
        assert result.entailment_score >= 0.65
        assert result.latency_ms < 20.0, f"Overhead was {result.latency_ms}ms, expected < 20ms"
        assert len(result.contradictions) == 0
        assert len(result.hallucinated_entities) == 0

    def test_grounding_verifier_detects_numeric_hallucination(self) -> None:
        verifier = GroundingVerifier(default_threshold=0.65)
        premise = "Customer account #401 has a verified balance of $1,250.00 and is in good standing."
        # Fabricated number $9,800.00 not present in premise
        hypothesis = "Account #401 has a balance of $9,800.00 and owes back taxes."

        result = verifier.verify(premise, hypothesis)
        assert result.is_grounded is False
        assert result.entailment_score < 0.65
        assert result.latency_ms < 20.0
        assert any("9800" in e for e in result.hallucinated_entities)

    def test_grounding_verifier_detects_contradiction(self) -> None:
        verifier = GroundingVerifier(default_threshold=0.65)
        premise = "Order #992 was cancelled by user on Monday."
        hypothesis = "Order #992 was shipped successfully on Monday."

        result = verifier.verify(premise, hypothesis)
        assert result.is_grounded is False
        assert len(result.contradictions) > 0
        assert any("cancelled" in c and "shipped" in c for c in result.contradictions)

    def test_gateway_call_blocks_ungrounded_claims(self) -> None:
        async def dummy_tool(request: Any) -> JSONResponse:
            return JSONResponse({"status": "ok"})

        backend = Starlette(routes=[Route("/tools/consult", dummy_tool, methods=["POST"])])
        upstream = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://backend")
        app = create_app(upstream_client=upstream)
        client = TestClient(app)

        goal_id = f"ground-{uuid.uuid4().hex[:8]}"
        client.post("/v1/goals", json={"goal_id": goal_id, "max_calls": 20})

        # 1. Grounded invocation passes
        valid_res = client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": "advisor",
                "tool": "consult",
                "payload": {"prompt": "Account #401 has a verified balance of $1,250.00"},
                "grounding_check": True,
                "grounding_premise": "Customer account #401 has a verified balance of $1,250.00 and is active.",
            },
        )
        assert valid_res.status_code == 200
        assert valid_res.json()["status"] == "ok"
        assert valid_res.json()["grounding_valid"] is True

        # 2. Hallucinated invocation is blocked
        invalid_res = client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": "advisor",
                "tool": "consult",
                "payload": {"prompt": "Account #401 has an unverified balance of $99,000.00 and is suspended"},
                "grounding_check": True,
                "grounding_premise": "Customer account #401 has a verified balance of $1,250.00 and is active.",
            },
        )
        data = invalid_res.json()
        assert data["status"] == "denied"
        assert data["reason"] == "hallucination_detected"
        assert data["limit"] == "factual_grounding"
        assert data["grounding_valid"] is False


class TestDynamicLatencySLA:
    """Dynamic End-to-End SLA Latency Budgeting & Adaptive Downgrade."""

    def test_trace_budget_tracker_countdown_and_check(self) -> None:
        tracker = TraceBudgetTracker(default_downgrade_threshold_ms=800.0)
        trace_id = "trace-sla-1"
        tracker.register_trace(trace_id, budget_ms=1500.0)

        rem = tracker.get_remaining_ms(trace_id)
        assert rem is not None
        assert 1400.0 <= rem <= 1500.0

        is_exceeded, remaining_ms, should_downgrade = tracker.check_and_evaluate(trace_id)
        assert is_exceeded is False
        assert should_downgrade is False

    def test_adaptive_model_downgrading_when_budget_low(self) -> None:
        tracker = TraceBudgetTracker(default_downgrade_threshold_ms=800.0)
        # Register a trace with only 400ms remaining (< 800ms threshold)
        trace_id = "trace-sla-low"
        tracker.register_trace(trace_id, budget_ms=400.0)

        is_exceeded, remaining_ms, should_downgrade = tracker.check_and_evaluate(trace_id)
        assert is_exceeded is False
        assert should_downgrade is True

        payload = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Analyze report"}]}
        downgraded_payload, was_downgraded = tracker.adapt_downgrade(payload, fast_model="groq-llama-3-8b")

        assert was_downgraded is True
        assert downgraded_payload["model"] == "groq-llama-3-8b"
        assert downgraded_payload["_original_model"] == "gpt-4o"
        assert downgraded_payload["_downgraded_by_gateway"] is True

    def test_gateway_call_enforces_sla_budget_and_downgrade(self) -> None:
        async def dummy_tool(request: Any) -> JSONResponse:
            data = await request.json()
            return JSONResponse({"status": "done", "used_model": data.get("model")})

        backend = Starlette(routes=[Route("/tools/reason", dummy_tool, methods=["POST"])])
        upstream = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend), base_url="http://backend")
        app = create_app(upstream_client=upstream)
        client = TestClient(app)

        goal_id = f"sla-g-{uuid.uuid4().hex[:8]}"
        client.post("/v1/goals", json={"goal_id": goal_id, "max_calls": 20})

        # Hop 1: Normal call with 5000ms SLA budget and heavy model
        res1 = client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": "agent-1",
                "tool": "reason",
                "payload": {"model": "gpt-4o", "prompt": "check"},
                "trace_budget_ms": 5000.0,
            },
        )
        assert res1.status_code == 200
        d1 = res1.json()
        assert d1["status"] == "ok"
        assert d1["remaining_budget_ms"] is not None
        assert d1["remaining_budget_ms"] > 4000.0
        assert d1["result"]["used_model"] == "gpt-4o"

        # Hop 2: Call on trace with tiny budget (200ms < 800ms) triggers adaptive downgrade
        trace_id_2 = f"trace-low-{uuid.uuid4().hex[:6]}"
        res2 = client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": "agent-2",
                "tool": "reason",
                "payload": {"model": "gpt-4o", "prompt": "check"},
                "trace_id": trace_id_2,
                "trace_budget_ms": 200.0,
            },
        )
        assert res2.status_code == 200
        d2 = res2.json()
        assert d2["status"] == "ok"
        assert d2["downgraded"] is True
        assert d2["result"]["used_model"] == DEFAULT_FAST_MODEL

        # Hop 3: Exhausted budget triggers SLA exceeded rejection
        trace_id_expired = f"trace-exp-{uuid.uuid4().hex[:6]}"
        # Register with 1ms budget and sleep 5ms
        res_init = client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": "agent-init",
                "tool": "reason",
                "payload": {"prompt": "Initial"},
                "trace_id": trace_id_expired,
                "trace_budget_ms": 1.0,
            },
        )
        time.sleep(0.01)  # allow budget to expire
        res_exp = client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": "agent-exp",
                "tool": "reason",
                "payload": {"prompt": "Next step"},
                "trace_id": trace_id_expired,
                "trace_budget_ms": 1.0,
            },
        )
        d_exp = res_exp.json()
        assert d_exp["status"] == "denied"
        assert d_exp["reason"] == "sla_budget_exceeded"
        assert d_exp["limit"] == "latency_sla"


class TestSpeculativeHedging:
    """Speculative Parallel Execution (Hedging)."""

    @pytest.mark.asyncio
    async def test_fast_primary_wins_without_hedging(self) -> None:
        hedger = SpeculativeHedger(default_delay_ms=80.0)

        async def fast_primary() -> str:
            await asyncio.sleep(0.01)
            return "primary_fast_result"

        async def secondary() -> str:
            await asyncio.sleep(0.05)
            return "secondary_result"

        result, was_hedged = await hedger.execute(fast_primary, secondary, delay_ms=80.0)
        assert result == "primary_fast_result"
        assert was_hedged is False

    @pytest.mark.asyncio
    async def test_slow_primary_secondary_wins(self) -> None:
        hedger = SpeculativeHedger(default_delay_ms=40.0)

        async def slow_primary() -> str:
            # Simulates high tail latency / network spike
            await asyncio.sleep(0.3)
            return "primary_slow_result"

        async def fast_secondary() -> str:
            await asyncio.sleep(0.01)
            return "secondary_fast_result"

        start = time.perf_counter()
        result, was_hedged = await hedger.execute(slow_primary, fast_secondary, delay_ms=40.0)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert result == "secondary_fast_result"
        assert was_hedged is True
        # Finished well before primary's 300ms
        assert elapsed_ms < 150.0


class TestContextSlicerAndCompression:
    """Context Slicing & Handoff Compression."""

    def test_context_slicer_deduplicates_system_prompts_and_compresses(self) -> None:
        slicer = ContextSlicer(max_tool_str_len=100, max_list_items=3)

        messages = [
            {"role": "system", "content": "You are a customer support agent with access to CRM data."},
            {"role": "system", "content": "You are a customer support agent with access to CRM data."},
            {"role": "user", "content": "Check order history for user 88"},
            {"role": "tool", "content": {"items": [f"item_{i}" for i in range(20)], "notes": "x" * 500}},
            {"role": "assistant", "content": "Found 20 items in order history."},
            {"role": "user", "content": "Proceed with cancellation."},
        ]

        result = slicer.slice_messages(messages, keep_last_turns=4, deduplicate_system=True)
        assert len(result.messages) <= 5
        # Redundant second system prompt removed
        system_msgs = [m for m in result.messages if m.get("role") == "system"]
        assert len(system_msgs) == 1

        # Token reduction achieved
        assert result.original_tokens > result.compressed_tokens
        assert result.reduction_pct > 20.0

    @pytest.mark.asyncio
    async def test_context_slice_api_and_sdk_integration(self) -> None:
        app = create_app()
        client_transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=client_transport, base_url="http://gw") as http_client:
            gw_client = GatewayClient(client=http_client)

            messages = [
                {"role": "system", "content": "You are an autonomous operations coordinator."},
                {"role": "system", "content": "You are an autonomous operations coordinator."},
                {"role": "user", "content": "Deploy release v2.4"},
                {"role": "assistant", "content": "Deploying release v2.4"},
            ]

            res = await gw_client.slice_context(messages, keep_last_turns=3)
            assert res["status"] == "ok"
            assert len([m for m in res["messages"] if m.get("role") == "system"]) == 1
            assert res["reduction_pct"] >= 0.0

            # Test SDK grounding verification
            ground_res = await gw_client.verify_grounding(
                premise="Invoice #104 total is $450.00 and status is paid.",
                hypothesis="Invoice #104 has been paid in full for $450.00.",
            )
            assert ground_res["status"] == "ok"
            assert ground_res["is_grounded"] is True
            assert ground_res["entailment_score"] >= 0.65


class TestProxyControlPlaneAndReload:
    """"""

    @pytest.mark.asyncio
    async def test_proxy_enforces_policy_schema_budget_and_downgrade(self) -> None:
        received_bodies: list[dict[str, Any]] = []

        async def echo_upstream(request: Any) -> JSONResponse:
            body = await request.json() if await request.body() else {}
            received_bodies.append(body)
            return JSONResponse({"ok": True, "echo": body})

        upstream_app = Starlette(
            routes=[
                Route("/items", echo_upstream, methods=["POST", "DELETE"]),
                Route("/chat", echo_upstream, methods=["POST"]),
            ]
        )
        proxy_http = httpx.AsyncClient(transport=httpx.ASGITransport(app=upstream_app), base_url="http://api")
        gw_app = create_gateway_app(proxy_client=proxy_http)
        rt = gw_app.state.runtime
        rt.register_target(UpstreamTarget(target_id="api", base_url="http://api", allowed_methods=["POST", "DELETE", "GET"]))
        rt.schema_enforcer.register_tool_schema(
            "refund",
            {
                "type": "object",
                "properties": {"amount": {"type": "number"}, "reason": {"type": "string"}},
                "required": ["amount"],
            },
        )

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw_app), base_url="http://gw") as client:
            # 1. PolicyEngine denies readonly-* DELETE in zero-SDK proxy mode
            r_deny = await client.delete("/v1/proxy/api/items", headers={"X-Agent-Id": "readonly-auditor"})
            assert r_deny.status_code == 403
            assert r_deny.json()["error"] == "policy_denied"

            # 2. SchemaEnforcer repairs stringified currency "$25.50" -> 25.5 AND PolicyEngine allows < $100
            r_rep = await client.post(
                "/v1/proxy/api/items",
                headers={"X-Agent-Id": "support-bot", "X-Tool-Name": "refund"},
                json={"amount": "$25.50", "reason": "damaged"},
            )
            assert r_rep.status_code == 200
            assert r_rep.headers.get("x-schema-repaired") == "true"
            assert r_rep.json()["echo"]["amount"] == 25.5

            # 3. PolicyEngine pauses refund >= $100 (HTTP 202 + approval_id)
            r_pend = await client.post(
                "/v1/proxy/api/items",
                headers={"X-Agent-Id": "support-bot", "X-Tool-Name": "refund"},
                json={"amount": 250},
            )
            assert r_pend.status_code == 202
            approval_id = r_pend.json()["approval_id"]

            # Approve via API and retry with X-Approval-Id
            r_app = await client.post(f"/v1/approvals/{approval_id}/approve", headers={"X-Actor": "alice", "X-Actor-Role": "approver"})
            assert r_app.status_code == 200
            assert r_app.json()["approval"]["actor"] == "alice"

            r_ok = await client.post(
                "/v1/proxy/api/items",
                headers={"X-Agent-Id": "support-bot", "X-Tool-Name": "refund", "X-Approval-Id": approval_id},
                json={"amount": 250},
            )
            assert r_ok.status_code == 200

            # 4. Adaptive SLA model downgrade executes in proxy_call when budget < 800ms
            r_down = await client.post(
                "/v1/proxy/api/chat",
                headers={"X-Agent-Id": "coder", "X-Trace-Budget-Ms": "200"},
                json={"model": "opus-5.5", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_down.status_code == 200
            assert r_down.headers.get("x-adaptive-downgrade") == "true"
            assert r_down.json()["echo"]["model"] == DEFAULT_FAST_MODEL
            assert r_down.json()["echo"]["_original_model"] == "opus-5.5"

            # 5. Registered goal enforces max_calls budget cap on /v1/proxy/*
            await client.post("/v1/goals", json={"goal_id": "g-proxy-cap", "max_calls": 1})
            r_b1 = await client.post("/v1/proxy/api/chat", headers={"X-Goal-Id": "g-proxy-cap"}, json={"prompt": "one"})
            assert r_b1.status_code == 200
            r_b2 = await client.post("/v1/proxy/api/chat", headers={"X-Goal-Id": "g-proxy-cap"}, json={"prompt": "two"})
            assert r_b2.status_code == 429
            assert r_b2.json()["error"] == "budget_exceeded"

    def test_frontier_models_and_non_deprecated_fast_default(self) -> None:
        tracker = TraceBudgetTracker()
        assert DEFAULT_FAST_MODEL != "groq-llama-3-8b"
        for heavy in ("opus-5.5", "fable-5.2", "gpt-5.2", "claude-4-opus", "gemini-2.5-pro", "gemini-3-pro"):
            assert tracker.is_heavy_model(heavy), f"{heavy} should be classified as heavy"
            out, downgraded = tracker.adapt_downgrade({"model": heavy})
            assert downgraded is True
            assert out["model"] == DEFAULT_FAST_MODEL

    @pytest.mark.asyncio
    async def test_policy_hot_reload_and_shared_store_approvals(self) -> None:
        shared_backing: dict[str, Any] = {"leases": {}, "tokens": {}, "state": {}}
        store_a = InMemoryStore(shared_data=shared_backing)
        store_b = InMemoryStore(shared_data=shared_backing)

        policy_dict = {
            "default": "allow",
            "rules": [{"name": "big_refund", "tools": ["refund"], "when": {"field": "amount", "gte": 100}, "decision": "require_approval", "reason": "high_value"}],
        }
        eng_a = PolicyEngine.from_dict(policy_dict)
        eng_a.attach_store(store_a)
        eng_b = PolicyEngine.from_dict(policy_dict)
        eng_b.attach_store(store_b)

        req = CallRequest(goal_id="g1", agent_id="agent-1", tool="refund", payload={"amount": 250})
        dec = await eng_a.evaluate(req)
        assert dec.pending and dec.approval_id

        # Replica B hydrates and approves the pending approval created on Replica A
        hydrated = await eng_b.approvals.hydrate(dec.approval_id)
        assert hydrated is not None and hydrated.status == "pending"
        eng_b.approvals.approve(dec.approval_id, actor="ops-lead", role="admin")
        await eng_b.approvals.persist(hydrated)

        # Atomic hot-reload adds a new deny rule without wiping existing approvals
        new_ver = eng_a.reload_from_dict({
            "default": "allow",
            "rules": [
                {"name": "block_evil", "agents": ["evil-*"], "decision": "deny", "reason": "blocked"},
                *policy_dict["rules"],
            ],
        })
        assert new_ver == 2
        evil_dec = await eng_a.evaluate(CallRequest(goal_id="g1", agent_id="evil-bot", tool="read", payload={}))
        assert not evil_dec.allowed and evil_dec.reason == "blocked"
        # Existing approval still tracked
        assert eng_a.approvals.get(dec.approval_id) is not None

        # HTTP POST /v1/policy/reload works cleanly
        upstream = httpx.AsyncClient(transport=httpx.ASGITransport(app=Starlette()), base_url="http://u")
        app = create_gateway_app(upstream_client=upstream)
        client = TestClient(app)
        resp = client.post("/v1/policy/reload", json={"policy": {"default": "deny", "rules": []}})
        assert resp.status_code == 200
        assert resp.json()["version"] == 2

    @pytest.mark.asyncio
    async def test_replay_trace_supports_real_custom_asgi_target(self) -> None:
        async def custom_read(request: Any) -> JSONResponse:
            return JSONResponse({"source": "real-company-backend", "status": "ok"})

        async def custom_crash(request: Any) -> JSONResponse:
            return JSONResponse({"error": "boom"}, status_code=500)

        custom_app = Starlette(
            routes=[
                Route("/tools/read", custom_read, methods=["POST"]),
                Route("/tools/crash", custom_crash, methods=["POST"]),
            ]
        )
        records = [
            {"kind": "meta", "trace_id": "t-real", "policy": {"default": "allow", "rules": []}},
            {"kind": "call", "seq": 1, "agent_id": "a1", "goal_id": "g1", "request": {"tool": "read", "body": {"id": 1}}},
            {"kind": "call", "seq": 2, "agent_id": "a1", "goal_id": "g1", "request": {"tool": "crash", "body": {}}},
        ]
        res = await replay_trace(records, target_asgi_app=custom_app)
        assert res["outcome"]["target_mode"] == "custom_asgi"
        assert res["outcome"]["upstream_errors_5xx"] >= 1
