"""FastAPI application and ordered request pipeline for Agent Gateway."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from .admission import AdmissionRejected, AdaptiveLimiter
from .auth import AuthManager
from .budgets import BudgetDenied, BudgetManager, LoopDetected
from .canary import CanaryRouter
from .config import GatewayConfig
from .context_slicer import ContextSlicer
from .dedup import Singleflight, call_key
from .discovery import HiddenAgentFingerprinter
from .forward import CircuitOpen, Forwarder
from .grounding import GroundingVerifier
from .hedging import SpeculativeHedger
from .hot_reload import EdgeShield, HotReloadManager
from .incident_trigger import IncidentTriggerEngine
from .latency_budget import TraceBudgetTracker
from .locks import LockManager
from .metrics import Metrics
from .otel_export import build_traceparent, export_otlp_json
from .roi import compute_roi_ledger
from .watchdog import SLORollbackWatchdog
from .models import (
    CallRequest,
    CallResponse,
    ContextSliceRequest,
    ContextSliceResponse,
    GoalCreateRequest,
    GoalResponse,
    GoalTracesResponse,
    GroundingVerifyRequest,
    GroundingVerifyResponse,
    LockAcquireRequest,
    LockReleaseRequest,
    StateWriteRequest,
    TargetRegisterResponse,
    TraceNode,
    UpstreamTarget,
)
from .policy import DEFAULT_POLICY_PATH, PolicyEngine
from .recorder import TraceRecorder, body_hash, classify_call, load_jsonl, to_jsonl
from .replay import (
    diff_traces,
    export_regression_test,
    replay_trace,
    run_chaos_matrix,
    run_regression_test,
)
from .scheduler import FairScheduler, QueueOverflow
from .schema_enforcer import SchemaEnforcer
from .state import StateConflict, StateStore
from .store import BaseStore, InMemoryStore, create_store
from .traces import TraceStore

READ_TOOLS = {"read", "get", "search", "fetch", "list"}
DISPATCH_EVENT_MIN_MS = 100.0
STARVATION_MIN_MS = 1000.0


class GatewayRuntime:
    """All stateful components for one gateway process."""

    def __init__(
        self,
        upstream_client: httpx.AsyncClient,
        policy: PolicyEngine | None = None,
        config: GatewayConfig | None = None,
        store: BaseStore | None = None,
        proxy_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config or GatewayConfig.from_env()
        self.store = store or InMemoryStore()
        self.policy = policy or PolicyEngine.from_file(os.getenv("AGENT_GATEWAY_POLICY") or DEFAULT_POLICY_PATH)
        self.policy.attach_store(self.store)
        self.budgets = BudgetManager()
        self.dedup = Singleflight()
        self.admission = AdaptiveLimiter(
            initial=self.config.admission_initial,
            maximum=self.config.admission_maximum,
            queue_limit=self.config.admission_queue_limit,
        )
        self.scheduler = FairScheduler(self.admission)
        self.locks = LockManager(self.store)
        self.state = StateStore(self.store)
        self.traces = TraceStore()
        self.metrics = Metrics()
        self.forwarder = Forwarder(
            upstream_client,
            timeout_s=self.config.upstream_timeout_s,
            retries=self.config.upstream_retries,
            proxy_client=proxy_client,
        )
        self.schema_enforcer = SchemaEnforcer()
        self.grounding = GroundingVerifier()
        self.latency_budget = TraceBudgetTracker(default_fast_model=self.config.fast_downgrade_model)
        self.hedger = SpeculativeHedger()
        self.slicer = ContextSlicer()
        self.recorder = TraceRecorder()
        self.incidents = IncidentTriggerEngine()
        self.hot_reload = HotReloadManager(self)
        self.canary = CanaryRouter()
        self.watchdog = SLORollbackWatchdog(self)
        self.auth = AuthManager()
        self.discovery = HiddenAgentFingerprinter()
        self.upstreams: dict[str, UpstreamTarget] = {}
        self.started_at = time.time()

    def register_target(self, target: UpstreamTarget) -> None:
        """Register a dynamic upstream target."""
        self.upstreams[target.target_id] = target

    async def reset(self) -> None:
        """Reset mutable demo state while keeping SSE subscribers alive."""

        self.policy.reset()
        self.schema_enforcer.reset()
        self.grounding = GroundingVerifier()
        self.latency_budget.clear()
        self.hedger = SpeculativeHedger()
        self.slicer = ContextSlicer()
        self.incidents.reset()
        self.hot_reload.reset()
        self.canary.reset()
        self.watchdog.reset()
        self.discovery.reset()
        self.budgets = BudgetManager()
        self.dedup = Singleflight()
        await self.locks.reset()
        await self.state.reset()
        self.admission.reset()
        self.scheduler.reset()
        self.forwarder.reset()
        self.upstreams.clear()
        await self.traces.reset()
        await self.metrics.reset()

    async def proxy_call(
        self,
        target_id: str,
        method: str,
        path: str,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        goal_id: str = "proxy-default",
        agent_id: str = "proxy-agent",
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        agent_role: str | None = None,
    ) -> tuple[int, dict[str, str], bytes, bool]:
        """Execute a proxied HTTP call through admission control and singleflight dedup."""
        target = self.upstreams.get(target_id)
        if target is None:
            raise KeyError(f"Unknown target_id '{target_id}'")

        if method.upper() not in [m.upper() for m in target.allowed_methods]:
            raise PermissionError(f"Method '{method}' not allowed for target '{target_id}'")

        is_idempotent = method.upper() in {"GET", "HEAD"}

        # Parse JSON body once for policy/schema/budget/downgrade inspection
        parsed_req_body: Any = None
        if content:
            try:
                parsed_req_body = json.loads(content.decode("utf-8"))
            except Exception:
                parsed_req_body = None

        # Standardize OpenTelemetry / W3C Trace & Span Context headers
        resolved_trace_id = trace_id or goal_id or uuid.uuid4().hex
        resolved_span_id = span_id or uuid.uuid4().hex
        resolved_parent_span_id = parent_span_id
        resolved_agent_role = agent_role or agent_id
        effective_agent_id = agent_id

        # Hidden-Agent Auto-Fingerprinting (works even with zero X-Agent-Id headers)
        proxy_started = time.perf_counter()
        discovered_agent = self.discovery.inspect_request(
            content,
            path=path,
            explicit_agent_id=agent_id,
        )
        if discovered_agent is not None:
            if not agent_id or agent_id in {"proxy-agent", "default", "unknown"}:
                effective_agent_id = discovered_agent.fingerprint_id
            if not agent_role or agent_role in {"proxy-agent", "default", "unknown"}:
                resolved_agent_role = discovered_agent.role

        lower_headers = {k.lower(): v for k, v in (headers or {}).items()}
        proxy_tool = (
            lower_headers.get("x-tool-name")
            or (parsed_req_body.get("tool") if isinstance(parsed_req_body, dict) and isinstance(parsed_req_body.get("tool"), str) else None)
            or ("delete" if method.upper() == "DELETE" else f"proxy:{target_id}")
        )
        proxy_payload: dict[str, Any] = parsed_req_body if isinstance(parsed_req_body, dict) else {}

        # 1. Unified PolicyEngine enforcement on zero-SDK proxy calls
        policy_rule_used: str | None = None
        if self.config.proxy_enforce_policy:
            policy_req = CallRequest(
                goal_id=goal_id,
                agent_id=effective_agent_id,
                tool=proxy_tool,
                payload=proxy_payload,
                approval_id=lower_headers.get("x-approval-id"),
                trace_id=resolved_trace_id,
                span_id=resolved_span_id,
                parent_span_id=resolved_parent_span_id,
                agent_role=resolved_agent_role,
            )
            decision = await self.policy.evaluate(policy_req)
            policy_rule_used = decision.rule
            if not decision.allowed:
                self.discovery.finish_request(discovered_agent, None)
                if decision.pending:
                    await self.metrics.record(
                        "approval_pending",
                        goal_id=goal_id,
                        agent_id=effective_agent_id,
                        tool=proxy_tool,
                        approval_id=decision.approval_id,
                    )
                    if self.recorder.active:
                        self.recorder.record(
                            "call",
                            agent_id=effective_agent_id,
                            goal_id=goal_id,
                            depth=0,
                            request={"method": method.upper(), "path": f"/{path.lstrip('/')}", "tool": proxy_tool, "body": proxy_payload},
                            decision="needs_approval",
                            policy_rule=decision.rule,
                            status="approval_required",
                            reason=decision.reason,
                        )
                    err_body = json.dumps({
                        "status": "approval_required",
                        "reason": decision.reason,
                        "rule": decision.rule,
                        "approval_id": decision.approval_id,
                    }).encode("utf-8")
                    return 202, {"content-type": "application/json", "x-trace-id": resolved_trace_id}, err_body, False
                await self.metrics.record(
                    "policy_denied",
                    goal_id=goal_id,
                    agent_id=effective_agent_id,
                    tool=proxy_tool,
                    reason=decision.reason,
                )
                if self.recorder.active:
                    self.recorder.record(
                        "call",
                        agent_id=effective_agent_id,
                        goal_id=goal_id,
                        depth=0,
                        request={"method": method.upper(), "path": f"/{path.lstrip('/')}", "tool": proxy_tool, "body": proxy_payload},
                        decision="blocked_policy",
                        policy_rule=decision.rule,
                        status="denied",
                        reason=decision.reason,
                    )
                err_body = json.dumps({
                    "error": "policy_denied",
                    "reason": decision.reason,
                    "rule": decision.rule,
                }).encode("utf-8")
                return 403, {"content-type": "application/json", "x-trace-id": resolved_trace_id}, err_body, False

        # 2. Deterministic Schema Enforcer + Auto-Repair on registered proxy tools or path-scoped Edge Shields
        schema_repaired = False
        matched_schema_key = (
            self.schema_enforcer.resolve_schema_key(proxy_tool, path=path)
            if isinstance(parsed_req_body, dict)
            else None
        )
        if isinstance(parsed_req_body, dict) and matched_schema_key is not None:
            is_valid, repaired_payload, schema_notes = self.schema_enforcer.validate_and_repair(
                matched_schema_key, parsed_req_body, auto_repair=True
            )
            if not is_valid:
                self.discovery.finish_request(discovered_agent, None)
                await self.metrics.record("schema_violation", tool=matched_schema_key, goal_id=goal_id)
                err_body = json.dumps({"error": "schema_validation_failed", "details": schema_notes}).encode("utf-8")
                return 422, {"content-type": "application/json", "x-trace-id": resolved_trace_id}, err_body, False
            if schema_notes:
                parsed_req_body = repaired_payload
                proxy_payload = repaired_payload
                content = json.dumps(repaired_payload).encode("utf-8")
                schema_repaired = True
                await self.metrics.record("schema_repaired", tool=matched_schema_key, goal_id=goal_id)

        # 3. Goal-scoped BudgetManager + Semantic Ping-Pong enforcement (when goal is registered)
        if self.budgets.get(goal_id) is not None:
            fp_key = call_key(proxy_tool, proxy_payload or {"path": path, "method": method.upper()})
            try:
                self.budgets.reserve(
                    goal_id,
                    resolved_span_id,
                    depth=0,
                    cost=float(lower_headers.get("x-estimated-cost", "0.0") or "0.0"),
                    fingerprint=fp_key,
                    agent_id=effective_agent_id,
                    tool=proxy_tool,
                    payload=proxy_payload if not is_idempotent else None,
                )
            except LoopDetected as loop_exc:
                self.discovery.finish_request(discovered_agent, None)
                reason_detail = getattr(loop_exc, "reason", "loop_detected")
                await self.metrics.record("loop_detected", reason=reason_detail, goal_id=goal_id, agent_id=effective_agent_id)
                err_body = json.dumps({"error": "loop_detected", "reason": reason_detail}).encode("utf-8")
                return 429, {"content-type": "application/json", "x-trace-id": resolved_trace_id}, err_body, False
            except BudgetDenied as exc:
                self.discovery.finish_request(discovered_agent, None)
                await self.metrics.record("budget_cancelled", reason=exc.limit, goal_id=goal_id)
                err_body = json.dumps({"error": "budget_exceeded", "limit": exc.limit}).encode("utf-8")
                return 429, {"content-type": "application/json", "x-trace-id": resolved_trace_id}, err_body, False

        # 4. Dynamic SLA latency budget + Adaptive Model Downgrade
        was_downgraded = False
        downgraded_model_name: str | None = None
        trace_budget_val = lower_headers.get("x-trace-budget-ms")
        if trace_budget_val:
            try:
                b_ms = float(trace_budget_val)
                is_exceeded, rem_ms, should_down = self.latency_budget.check_and_evaluate(
                    resolved_trace_id, budget_ms_hint=b_ms
                )
                if is_exceeded:
                    self.discovery.finish_request(discovered_agent, None)
                    await self.metrics.record("sla_budget_exceeded", goal_id=goal_id, trace_id=resolved_trace_id)
                    return 504, {"x-trace-budget-remaining-ms": "0.0", "x-trace-id": resolved_trace_id}, b'{"error":"sla_budget_exceeded"}', False
                if should_down and isinstance(parsed_req_body, dict):
                    downgraded_body, was_downgraded = self.latency_budget.adapt_downgrade(parsed_req_body)
                    if was_downgraded:
                        parsed_req_body = downgraded_body
                        downgraded_model_name = str(downgraded_body.get("model", ""))
                        content = json.dumps(downgraded_body).encode("utf-8")
                        await self.metrics.record("model_downgraded", goal_id=goal_id, trace_id=resolved_trace_id)
            except ValueError:
                pass

        # Progressive Canary Traffic Split (10% -> 25% -> 50% -> 100%)
        effective_target_id, is_canary_routed = self.canary.choose_target(target_id)
        active_target = self.upstreams.get(effective_target_id) if is_canary_routed else target
        if active_target is None:
            active_target = target
            is_canary_routed = False

        # Deterministic SHA-256 Singleflight / cache key (safe across restarts & replicas)
        content_hash = hashlib.sha256(content).hexdigest()[:16] if content else "empty"
        params_key = tuple(sorted((params or {}).items()))
        key = f"proxy:{active_target.target_id}:{method.upper()}:{path}:{params_key}:{content_hash}"

        # Forward W3C traceparent & trace context headers to upstream
        w3c_tp = build_traceparent(resolved_trace_id, resolved_span_id)
        out_headers = dict(headers or {})
        out_headers["x-trace-id"] = resolved_trace_id
        out_headers["x-span-id"] = resolved_span_id
        out_headers["traceparent"] = w3c_tp
        if resolved_parent_span_id:
            out_headers["x-parent-span-id"] = resolved_parent_span_id
        if resolved_agent_role:
            out_headers["x-agent-role"] = resolved_agent_role

        speculative_hedge = out_headers.get("x-speculative-hedge", "").lower() == "true"

        async def _execute() -> tuple[int, dict[str, str], bytes]:
            async def _forward_op() -> tuple[int, dict[str, str], bytes]:
                resp = await self.forwarder.forward_request(
                    target=active_target,
                    method=method,
                    subpath=path,
                    content=content,
                    headers=out_headers,
                    params=params,
                    idempotent=is_idempotent,
                )
                filtered_headers = {
                    k: v
                    for k, v in resp.headers.items()
                    if k.lower() not in {"content-length", "content-encoding", "transfer-encoding", "connection"}
                }
                return resp.status_code, filtered_headers, resp.content

            if speculative_hedge:
                async def _primary() -> tuple[int, dict[str, str], bytes]:
                    return await self.admission.run(_forward_op)

                async def _secondary() -> tuple[int, dict[str, str], bytes]:
                    return await self.admission.run(_forward_op)

                res, hedged_won = await self.hedger.execute(_primary, _secondary, delay_ms=100.0)
                sc, hdrs, bdy = res
                if hedged_won:
                    hdrs["x-speculative-hedge"] = "secondary-won"
                return sc, hdrs, bdy

            return await self.admission.run(_forward_op)

        resp_body_for_discovery: bytes | None = None
        try:
            result, dedup_mode = await self.dedup.run_ex(key, _execute, cache_read=is_idempotent)
            shared = dedup_mode != "owner"
            status_code, resp_headers, body = result
            resp_body_for_discovery = body
        finally:
            emitted_tools = self.discovery.finish_request(discovered_agent, resp_body_for_discovery)

        proxy_latency_ms = round((time.perf_counter() - proxy_started) * 1000, 2)
        self.canary.record_result(
            target_id,
            is_canary=is_canary_routed,
            status_code=status_code,
            latency_ms=proxy_latency_ms,
        )
        if is_canary_routed:
            resp_headers["x-hivegate-canary"] = active_target.target_id
        elif self.canary.get_config(target_id) is not None:
            async def _mirror_call(canary_tid: str) -> tuple[int, bytes, float]:
                c_tgt = self.upstreams.get(canary_tid)
                if c_tgt is None:
                    return 502, b'{"error":"canary_target_not_registered"}', 0.0
                mt0 = time.perf_counter()
                m_resp = await self.forwarder.forward_request(
                    target=c_tgt,
                    method=method,
                    subpath=path,
                    content=content,
                    headers=out_headers,
                    params=params,
                    idempotent=True,
                )
                return m_resp.status_code, m_resp.content, round((time.perf_counter() - mt0) * 1000, 2)

            self.canary.schedule_dark_mirror(
                target_id,
                method=method,
                path=path,
                primary_status=status_code,
                primary_body=body,
                primary_latency_ms=proxy_latency_ms,
                mirror_coro_factory=_mirror_call,
            )

        resp_headers["traceparent"] = w3c_tp
        if shared:
            await self.metrics.record("deduplicated", goal_id=goal_id, tool=f"proxy:{target_id}")
            resp_headers["x-gateway-dedup"] = "coalesced"

        # Record proxied call into active JSONL trace & live IncidentTriggerEngine
        proxy_rec = {
            "kind": "call",
            "agent_id": effective_agent_id,
            "goal_id": goal_id,
            "depth": 0,
            "request": {
                "method": method.upper(),
                "path": f"/{path.lstrip('/')}",
                "tool": emitted_tools[0] if emitted_tools else proxy_tool,
                "body_hash": body_hash(parsed_req_body if parsed_req_body is not None else path),
                "body": parsed_req_body if isinstance(parsed_req_body, dict) else {},
            },
            "decision": "cache_hit" if dedup_mode == "cache" else ("deduped" if dedup_mode == "inflight" else ("admitted" if status_code < 400 else "upstream_error")),
            "policy_rule": policy_rule_used or (discovered_agent.role if discovered_agent else None),
            "upstream": {"status": status_code, "latency_ms": proxy_latency_ms},
            "emitted_tools": emitted_tools or None,
            "status": "ok" if status_code < 400 else "error",
        }
        self.incidents.observe_record(proxy_rec, trace_id=resolved_trace_id)
        if self.recorder.active:
            self.recorder.record(
                "call",
                agent_id=proxy_rec["agent_id"],
                goal_id=proxy_rec["goal_id"],
                depth=0,
                request=proxy_rec["request"],
                decision=proxy_rec["decision"],
                policy_rule=proxy_rec["policy_rule"],
                upstream=proxy_rec["upstream"],
                emitted_tools=proxy_rec["emitted_tools"],
                status=proxy_rec["status"],
            )

        # Return standardized trace context & discovered agent headers
        resp_headers["x-trace-id"] = resolved_trace_id
        resp_headers["x-span-id"] = resolved_span_id
        if resolved_parent_span_id:
            resp_headers["x-parent-span-id"] = resolved_parent_span_id
        if resolved_agent_role:
            resp_headers["x-agent-role"] = resolved_agent_role
        if discovered_agent is not None:
            resp_headers["x-discovered-agent-id"] = discovered_agent.fingerprint_id
            resp_headers["x-discovered-agent-role"] = discovered_agent.role
        if schema_repaired:
            resp_headers["x-schema-repaired"] = "true"
        if was_downgraded:
            resp_headers["x-adaptive-downgrade"] = "true"
            if downgraded_model_name:
                resp_headers["x-downgraded-model"] = downgraded_model_name

        rem_ms = self.latency_budget.get_remaining_ms(resolved_trace_id)
        if rem_ms is not None:
            resp_headers["x-trace-budget-remaining-ms"] = str(round(rem_ms, 1))

        return status_code, resp_headers, body, shared

    async def call(self, request: CallRequest) -> CallResponse:
        call_started = time.perf_counter()
        depth = 0

        # OpenTelemetry / W3C Trace & Span Context Standard
        trace_id = request.trace_id or request.goal_id
        span_id = request.span_id or uuid.uuid4().hex
        call_id = span_id  # call_id is the unique span_id
        parent_span_id = request.parent_span_id or request.parent_call_id
        agent_role = request.agent_role or request.agent_id
        policy_rule_used: str | None = None
        dedup_mode_used: str | None = None
        wait_ms_used: float = 0.0
        upstream_status_used: int | None = None
        upstream_latency_ms_used: float = 0.0

        async def _finish(response: CallResponse) -> CallResponse:
            # The trace keeps the internal call_id for every outcome, but only
            # successful calls expose it to clients (it is a valid parent id).
            duration_ms = (time.perf_counter() - call_started) * 1000
            resolved_depth = response.depth if response.depth is not None else depth
            await self.traces.record(
                goal_id=request.goal_id,
                call_id=call_id,
                agent_id=request.agent_id,
                tool=request.tool,
                status=response.status,
                parent_call_id=parent_span_id,
                depth=resolved_depth,
                duration_ms=round(duration_ms, 2),
                reason=response.reason,
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                agent_role=agent_role,
            )
            decision_label = classify_call(
                response.status,
                response.reason,
                response.limit,
                dedup_mode=dedup_mode_used,
                wait_ms=wait_ms_used,
            )
            fencing_tok = request.payload.get("fencing_token") if isinstance(request.payload, dict) else None
            state_ver_obj = (
                {"before": max(0, int(fencing_tok) - 1), "after": int(fencing_tok)}
                if fencing_tok is not None and response.status == "ok"
                else None
            )
            call_rec = {
                "kind": "call",
                "agent_id": request.agent_id,
                "goal_id": request.goal_id,
                "depth": resolved_depth,
                "request": {
                    "method": "POST",
                    "path": f"/tools/{request.tool}",
                    "tool": request.tool,
                    "body_hash": body_hash(request.payload),
                    "body": request.payload,
                    "call_id": call_id,
                    "parent_call_id": parent_span_id,
                },
                "decision": decision_label,
                "policy_rule": policy_rule_used or response.limit or response.reason,
                "upstream": {
                    "status": upstream_status_used,
                    "latency_ms": round(upstream_latency_ms_used, 2),
                },
                "state_version": state_ver_obj,
                "status": response.status,
                "reason": response.reason,
            }
            self.incidents.observe_record(call_rec, trace_id=trace_id)
            self.recorder.record(
                "call",
                agent_id=call_rec["agent_id"],
                goal_id=call_rec["goal_id"],
                depth=resolved_depth,
                request=call_rec["request"],
                decision=decision_label,
                policy_rule=call_rec["policy_rule"],
                upstream=call_rec["upstream"],
                state_version=state_ver_obj,
                status=response.status,
                reason=response.reason,
            )
            response.trace_id = trace_id
            response.span_id = span_id
            response.parent_span_id = parent_span_id
            response.agent_role = agent_role
            if request.trace_budget_ms is not None:
                rem = self.latency_budget.get_remaining_ms(trace_id)
                response.remaining_budget_ms = round(rem, 2) if rem is not None else None
            return response

        usage = self.budgets.get(request.goal_id)
        if usage is None:
            await self.metrics.record("budget_denied", reason="unknown_goal", goal_id=request.goal_id)
            return await _finish(CallResponse(status="budget_exceeded", reason="unknown_goal", limit="unknown_goal"))

        if parent_span_id and parent_span_id not in usage.call_depths:
            await self.metrics.record(
                "call_tree_invalid",
                reason="unknown_parent",
                goal_id=request.goal_id,
                parent_call_id=parent_span_id,
            )
            return await _finish(CallResponse(status="denied", reason="unknown_parent", depth=0))

        depth = usage.call_depths.get(parent_span_id, -1) + 1 if parent_span_id else 0

        # Dynamic End-to-End SLA Latency Budget Check
        was_downgraded = False
        if request.trace_budget_ms is not None:
            is_sla_exceeded, remaining_ms, should_downgrade = self.latency_budget.check_and_evaluate(
                trace_id, budget_ms_hint=request.trace_budget_ms
            )
            if is_sla_exceeded:
                await self.metrics.record("sla_budget_exceeded", goal_id=request.goal_id, trace_id=trace_id)
                return await _finish(CallResponse(
                    status="denied",
                    reason="sla_budget_exceeded",
                    limit="latency_sla",
                    depth=depth,
                    remaining_budget_ms=0.0,
                ))
            if should_downgrade:
                request.payload, was_downgraded = self.latency_budget.adapt_downgrade(request.payload)
                if was_downgraded:
                    await self.metrics.record("model_downgraded", goal_id=request.goal_id, trace_id=trace_id)

        # Inline Sub-20ms Factual Grounding Verification
        if request.grounding_check and request.grounding_premise is not None:
            hypothesis_text = (
                request.payload.get("prompt")
                or request.payload.get("claim")
                or request.payload.get("message")
                or request.payload.get("query")
                or str(request.payload)
            )
            g_verdict = self.grounding.verify(
                premise=request.grounding_premise,
                hypothesis=hypothesis_text,
                threshold=request.grounding_threshold,
            )
            if not g_verdict.is_grounded:
                await self.metrics.record("hallucination_blocked", goal_id=request.goal_id, score=g_verdict.entailment_score)
                return await _finish(CallResponse(
                    status="denied",
                    reason="hallucination_detected",
                    limit="factual_grounding",
                    depth=depth,
                    grounding_score=g_verdict.entailment_score,
                    grounding_valid=False,
                    result=g_verdict.to_dict(),
                ))

        # Deterministic Schema & MCP Tool Enforcer + Auto-Repair Loop
        is_schema_valid, repaired_payload, schema_notes = self.schema_enforcer.validate_and_repair(
            request.tool, request.payload, auto_repair=True
        )
        if not is_schema_valid:
            await self.metrics.record("schema_violation", tool=request.tool, goal_id=request.goal_id)
            return await _finish(CallResponse(
                status="denied",
                reason="schema_validation_failed",
                limit="schema_enforcer",
                depth=depth,
                result={"errors": schema_notes},
            ))
        if schema_notes:
            request.payload = repaired_payload
            await self.metrics.record("schema_repaired", tool=request.tool, goal_id=request.goal_id)

        fingerprint = call_key(request.tool, request.payload)
        try:
            self.budgets.reserve(
                request.goal_id,
                call_id,
                depth,
                request.estimated_cost,
                fingerprint=fingerprint,
                agent_id=request.agent_id,
                tool=request.tool,
                # Approved retries intentionally repeat the exact paused payload
                payload=None if request.approval_id else request.payload,
            )
        except LoopDetected as loop_exc:
            reason_detail = getattr(loop_exc, "reason", "loop_detected")
            await self.metrics.record("loop_detected", reason=reason_detail, goal_id=request.goal_id, agent_id=request.agent_id)
            return await _finish(CallResponse(status="denied", reason="loop_detected", limit=reason_detail, depth=depth))
        except BudgetDenied as exc:
            event = "depth_denied" if exc.limit == "max_depth" else "budget_cancelled"
            await self.metrics.record(event, reason=exc.limit, goal_id=request.goal_id)
            return await _finish(CallResponse(status="budget_exceeded", reason=exc.limit, limit=exc.limit, depth=depth))

        decision = await self.policy.evaluate(request)
        policy_rule_used = decision.rule
        if decision.pending:
            await self.metrics.record(
                "approval_pending",
                goal_id=request.goal_id,
                agent_id=request.agent_id,
                tool=request.tool,
                approval_id=decision.approval_id,
            )
            return await _finish(CallResponse(
                status="pending_approval",
                reason=decision.reason,
                approval_id=decision.approval_id,
                depth=depth,
            ))
        if not decision.allowed:
            await self.metrics.record(
                "policy_denied",
                goal_id=request.goal_id,
                agent_id=request.agent_id,
                tool=request.tool,
                reason=decision.reason,
            )
            return await _finish(CallResponse(status="denied", reason=decision.reason, depth=depth))

        idempotent = request.idempotency_key is not None or request.tool in READ_TOOLS
        key = request.idempotency_key or fingerprint
        if not idempotent:
            key = f"{key}:{call_id}"

        async def operation() -> dict[str, Any]:
            nonlocal wait_ms_used, upstream_status_used, upstream_latency_ms_used
            started = time.perf_counter()
            await self.metrics.start_call()
            try:
                async with self.scheduler.slot(request.goal_id, usage.budget.weight) as queued:
                    wait_ms = (time.perf_counter() - started) * 1000
                    wait_ms_used = wait_ms
                    if wait_ms >= DISPATCH_EVENT_MIN_MS:
                        await self.metrics.record(
                            "scheduler_dispatched",
                            goal_id=request.goal_id,
                            wait_ms=round(wait_ms, 1),
                            queue_len=queued.queue_len_at_grant,
                        )
                    if wait_ms >= STARVATION_MIN_MS:
                        await self.metrics.record(
                            "starvation_detected",
                            goal_id=request.goal_id,
                            reason="queue_wait_exceeded",
                            wait_ms=round(wait_ms, 1),
                        )
                    up_t0 = time.perf_counter()
                    response = await self.admission.run(
                        lambda: self.forwarder.call(request.tool, request.payload, idempotent=idempotent)
                    )
                    upstream_latency_ms_used = (time.perf_counter() - up_t0) * 1000
                    upstream_status_used = response.status_code
                if response.status_code >= 400:
                    raise RuntimeError(f"upstream_status_{response.status_code}")
                return response.json()
            except Exception:
                await self.metrics.finish_call((time.perf_counter() - started) * 1000, False)
                raise
            else:
                await self.metrics.finish_call((time.perf_counter() - started) * 1000, True)

        try:
            result, dedup_mode = await self.dedup.run_ex(key, operation, cache_read=idempotent)
            dedup_mode_used = dedup_mode
            shared = dedup_mode != "owner"
        except QueueOverflow:
            await self.metrics.record("throttled", goal_id=request.goal_id, reason="fair_queue_full")
            return await _finish(CallResponse(status="throttled", reason="fair_queue_full", retry_after_ms=100, depth=depth))
        except AdmissionRejected:
            await self.metrics.record("throttled", goal_id=request.goal_id, reason="queue_full")
            return await _finish(CallResponse(status="throttled", reason="queue_full", retry_after_ms=100, depth=depth))
        except CircuitOpen:
            await self.metrics.record("upstream_error", reason="circuit_open", goal_id=request.goal_id)
            return await _finish(CallResponse(status="error", reason="circuit_open", retry_after_ms=250, depth=depth))
        except Exception as exc:
            await self.metrics.record(
                "upstream_error",
                reason=str(exc),
                goal_id=request.goal_id,
                agent_id=request.agent_id,
            )
            return await _finish(CallResponse(
                status="error",
                reason="upstream_unavailable",
                retry_after_ms=50,
                depth=depth,
            ))

        if shared:
            await self.metrics.record("deduplicated", goal_id=request.goal_id, tool=request.tool)
        await self.metrics.record(
            "call_completed",
            call_id=call_id,
            parent_call_id=request.parent_call_id,
            depth=depth,
            goal_id=request.goal_id,
            agent_id=request.agent_id,
            tool=request.tool,
        )
        ok_response = CallResponse(status="ok", call_id=call_id, result=result, depth=depth)
        if was_downgraded:
            ok_response.downgraded = True
        if request.grounding_check:
            ok_response.grounding_valid = True
            ok_response.grounding_score = 1.0
        return await _finish(ok_response)


def create_app(
    upstream_client: httpx.AsyncClient | None = None,
    *,
    policy: PolicyEngine | None = None,
    config: GatewayConfig | None = None,
    store: BaseStore | None = None,
    proxy_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Create the gateway app, optionally with an injected async HTTP client."""

    owns_client = upstream_client is None
    client = upstream_client or httpx.AsyncClient(
        base_url=os.getenv("AGENT_GATEWAY_UPSTREAM", "http://127.0.0.1:9001")
    )
    runtime = GatewayRuntime(client, policy=policy, config=config, store=store, proxy_client=proxy_client)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        if owns_client:
            await client.aclose()
        await runtime.forwarder.aclose()
        await runtime.traces.close()
        await runtime.store.close()

    app = FastAPI(title="Agent Gateway", lifespan=lifespan)
    app.state.runtime = runtime

    @app.get("/health")
    @app.get("/v1/health")
    async def health() -> dict[str, Any]:
        uptime = round(time.time() - runtime.started_at, 2)
        return {"status": "ok", "uptime_s": uptime}

    @app.get("/ready")
    @app.get("/v1/ready")
    async def ready() -> JSONResponse:
        store_ok = True
        try:
            await runtime.store.get_state("ready_check", "test")
        except Exception:
            store_ok = False
        status_code = 200 if store_ok else 503
        return JSONResponse(
            {
                "status": "ready" if store_ok else "degraded",
                "store_connected": store_ok,
                "policy_rules": len(runtime.policy.rules),
                "upstreams_registered": len(runtime.upstreams),
                "failure_policy": runtime.config.failure_policy,
            },
            status_code=status_code,
        )

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        snapshot = runtime.metrics.snapshot()
        active = runtime.admission.active
        waiting = runtime.admission.waiting
        lines = [
            "# HELP agent_gateway_calls_total Total calls processed by Agent Gateway",
            "# TYPE agent_gateway_calls_total counter",
            f'agent_gateway_calls_total {snapshot.get("calls", 0)}',
            "# HELP agent_gateway_upstream_errors_total Total upstream 429 or 5xx errors",
            "# TYPE agent_gateway_upstream_errors_total counter",
            f'agent_gateway_upstream_errors_total {snapshot.get("upstream_errors", 0)}',
            "# HELP agent_gateway_calls_avoided_total Total backend calls avoided via singleflight",
            "# TYPE agent_gateway_calls_avoided_total counter",
            f'agent_gateway_calls_avoided_total {snapshot.get("calls_avoided", 0)}',
            "# HELP agent_gateway_lost_updates_total Total lost updates detected by CAS",
            "# TYPE agent_gateway_lost_updates_total counter",
            f'agent_gateway_lost_updates_total {snapshot.get("lost_updates", 0)}',
            "# HELP agent_gateway_concurrency_active Current active in-flight calls to upstream",
            "# TYPE agent_gateway_concurrency_active gauge",
            f'agent_gateway_concurrency_active {active}',
            "# HELP agent_gateway_queue_waiting Current waiting calls in admission queue",
            "# TYPE agent_gateway_queue_waiting gauge",
            f'agent_gateway_queue_waiting {waiting}',
        ]
        return Response(content="\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    @app.post("/v1/targets", response_model=TargetRegisterResponse)
    async def register_upstream_target(target: UpstreamTarget) -> TargetRegisterResponse:
        runtime.register_target(target)
        return TargetRegisterResponse(status="ok", target=target)

    @app.get("/v1/targets")
    async def list_upstream_targets() -> dict[str, Any]:
        return {"status": "ok", "targets": runtime.upstreams}

    @app.get("/v1/discovered")
    async def list_discovered_hidden_agents() -> dict[str, Any]:
        return runtime.discovery.summary()

    @app.post("/v1/discovered/reset")
    async def reset_discovered_hidden_agents() -> dict[str, Any]:
        runtime.discovery.reset()
        return {"status": "ok"}

    @app.api_route(
        "/v1/proxy/{target_id}/{path:path}",
        methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"],
    )
    async def proxy_to_target(
        target_id: str,
        path: str,
        request: Request,
    ) -> Response:
        try:
            body = await request.body()
            req_headers = dict(request.headers)
            trace_id = req_headers.get("x-trace-id") or req_headers.get("x-goal-id") or uuid.uuid4().hex
            span_id = req_headers.get("x-span-id") or uuid.uuid4().hex
            parent_span_id = req_headers.get("x-parent-span-id")
            agent_role = req_headers.get("x-agent-role") or req_headers.get("x-agent-id") or "proxy-agent"
            goal_id = req_headers.get("x-goal-id") or "proxy-default"
            agent_id = req_headers.get("x-agent-id") or agent_role

            status_code, headers, content, shared = await runtime.proxy_call(
                target_id=target_id,
                method=request.method,
                path=path,
                content=body if body else None,
                headers=req_headers,
                params=dict(request.query_params),
                goal_id=goal_id,
                agent_id=agent_id,
                trace_id=trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                agent_role=agent_role,
            )
            return Response(content=content, status_code=status_code, headers=headers)
        except KeyError:
            return JSONResponse({"status": "not_found", "reason": f"target '{target_id}' not found"}, status_code=404)
        except PermissionError as e:
            return JSONResponse({"status": "denied", "reason": str(e)}, status_code=403)
        except AdmissionRejected:
            return JSONResponse({"status": "throttled", "reason": "queue_full", "retry_after_ms": 100}, status_code=429)
        except Exception as exc:
            return JSONResponse({"status": "error", "reason": str(exc)}, status_code=502)

    @app.post("/v1/goals", response_model=GoalResponse)
    async def create_goal(request: GoalCreateRequest) -> GoalResponse:
        goal_id = request.goal_id or uuid.uuid4().hex
        budget = request.model_copy(update={"goal_id": None})
        runtime.budgets.create(goal_id, budget)
        runtime.recorder.record(
            "goal_create",
            goal_id=goal_id,
            budget=budget.model_dump(),
        )
        return GoalResponse(goal_id=goal_id, budget=budget)

    @app.post("/v1/call", response_model=CallResponse)
    async def call(request: CallRequest) -> CallResponse:
        return await runtime.call(request)

    @app.post("/v1/schemas")
    async def register_schema(data: dict[str, Any]) -> dict[str, Any]:
        """Register a tool JSON Schema or MCP tool specification."""
        if "inputSchema" in data or ("name" in data and "description" in data):
            name = runtime.schema_enforcer.register_mcp_tool(data)
            return {"status": "ok", "registered": name, "type": "mcp"}
        tool_name = data.get("tool")
        schema = data.get("schema")
        if not tool_name or not schema:
            return JSONResponse({"status": "error", "reason": "missing 'tool' or 'schema'"}, status_code=400)
        runtime.schema_enforcer.register_tool_schema(tool_name, schema)
        return {"status": "ok", "registered": tool_name, "type": "json_schema"}

    @app.get("/v1/schemas")
    async def list_schemas() -> dict[str, Any]:
        return {"status": "ok", "schemas": runtime.schema_enforcer.list_schemas()}

    @app.post("/v1/context/slice", response_model=ContextSliceResponse)
    async def slice_context(req: ContextSliceRequest) -> ContextSliceResponse:
        res = runtime.slicer.slice_messages(
            messages=req.messages,
            keep_last_turns=req.keep_last_turns,
            deduplicate_system=req.deduplicate_system,
        )
        return ContextSliceResponse(
            status="ok",
            messages=res.messages,
            original_tokens=res.original_tokens,
            compressed_tokens=res.compressed_tokens,
            reduction_pct=res.reduction_pct,
        )

    @app.post("/v1/grounding/verify", response_model=GroundingVerifyResponse)
    async def verify_grounding(req: GroundingVerifyRequest) -> GroundingVerifyResponse:
        res = runtime.grounding.verify(
            premise=req.premise,
            hypothesis=req.hypothesis,
            threshold=req.threshold,
        )
        return GroundingVerifyResponse(
            status="ok",
            is_grounded=res.is_grounded,
            entailment_score=res.entailment_score,
            threshold=res.threshold,
            latency_ms=res.latency_ms,
            contradictions=res.contradictions,
            ungrounded_claims=res.ungrounded_claims,
            hallucinated_entities=res.hallucinated_entities,
        )

    @app.get("/v1/goals/{goal_id}/usage")
    async def get_goal_usage(goal_id: str) -> JSONResponse:
        usage = runtime.budgets.get(goal_id)
        if not usage:
            return JSONResponse({"status": "not_found", "reason": "unknown_goal"}, status_code=404)
        elapsed_s = round(time.monotonic() - usage.created_at, 2)
        return JSONResponse({
            "status": "ok",
            "goal_id": goal_id,
            "calls": usage.calls,
            "cost": round(usage.cost, 4),
            "tokens": usage.tokens,
            "elapsed_s": elapsed_s,
            "max_calls": usage.budget.max_calls,
            "max_depth": usage.budget.max_depth,
            "max_cost": usage.budget.max_cost,
        })

    @app.get("/v1/metrics")
    async def metrics() -> dict[str, Any]:
        return {**runtime.metrics.snapshot(), "admission": runtime.admission.snapshot(), "scheduler": runtime.scheduler.snapshot()}

    @app.get("/v1/events")
    async def events() -> StreamingResponse:
        async def stream() -> AsyncIterator[str]:
            async for event in runtime.metrics.subscribe():
                yield f"data: {json.dumps(event)}\n\n"

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/reset")
    async def reset_gateway() -> dict[str, str]:
        await runtime.reset()
        return {"status": "ok"}

    @app.get("/v1/traces", response_model=list[str])
    async def list_traces() -> list[str]:
        return await runtime.traces.goals()

    @app.get("/v1/traces/{goal_id}", response_model=GoalTracesResponse)
    async def get_goal_traces(goal_id: str) -> GoalTracesResponse:
        return await runtime.traces.get_tree(goal_id)

    @app.get("/v1/approvals")
    async def approvals() -> dict[str, Any]:
        return {"status": "ok", "approvals": [item.public() for item in runtime.policy.approvals.pending()]}

    @app.get("/v1/approvals/{approval_id}")
    async def get_approval(approval_id: str) -> JSONResponse:
        approval = await runtime.policy.approvals.hydrate(approval_id)
        if approval is None:
            return JSONResponse({"status": "not_found", "reason": "unknown_approval"}, status_code=404)
        return JSONResponse({"status": "ok", "approval": approval.public()})

    @app.post("/v1/approvals/{approval_id}/approve")
    async def approve(
        approval_id: str,
        x_actor: str | None = Header(default=None, alias="X-Actor"),
        x_actor_role: str | None = Header(default=None, alias="X-Actor-Role"),
    ) -> JSONResponse:
        await runtime.policy.approvals.hydrate(approval_id)
        approval = runtime.policy.approvals.approve(
            approval_id,
            actor=(x_actor or "").strip(),
            role=(x_actor_role or "").strip(),
        )
        if approval is None:
            return JSONResponse(
                {"status": "denied", "reason": "approval_not_pending"},
                status_code=409,
            )
        await runtime.policy.approvals.persist(approval)
        await runtime.metrics.record(
            "approval_approved",
            approval_id=approval_id,
            goal_id=approval.goal_id,
            agent_id=approval.agent_id,
            tool=approval.tool,
            actor=approval.actor,
        )
        return JSONResponse({"status": "ok", "approval": approval.public()})

    @app.post("/v1/policy/reload")
    async def reload_policy(request: Request) -> JSONResponse:
        """Atomically hot-reload YAML or JSON policy rules without dropping in-flight approvals."""
        import yaml as _yaml

        raw = await request.body()
        if not raw:
            ver = runtime.policy.reload_from_file(os.getenv("AGENT_GATEWAY_POLICY") or DEFAULT_POLICY_PATH)
        else:
            ctype = (request.headers.get("content-type") or "").lower()
            if "json" in ctype:
                body = json.loads(raw.decode("utf-8"))
                if isinstance(body, dict) and "policy_yaml" in body:
                    data = _yaml.safe_load(str(body["policy_yaml"])) or {}
                elif isinstance(body, dict) and "policy" in body and isinstance(body["policy"], dict):
                    data = body["policy"]
                elif isinstance(body, dict):
                    data = body
                else:
                    return JSONResponse({"status": "error", "reason": "invalid_policy_payload"}, status_code=400)
            else:
                data = _yaml.safe_load(raw.decode("utf-8")) or {}
            if not isinstance(data, dict):
                return JSONResponse({"status": "error", "reason": "invalid_policy_document"}, status_code=400)
            ver = runtime.policy.reload_from_dict(data)
        await runtime.metrics.record("policy_reloaded", version=ver, rules=len(runtime.policy.rules))
        return JSONResponse({"status": "ok", "version": ver, "rules": len(runtime.policy.rules)})

    @app.post("/v1/locks/acquire")
    async def acquire_lock(
        request: LockAcquireRequest,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
    ) -> dict[str, Any]:
        tenant = (x_tenant_id or "default").strip()
        scoped_resource = f"{tenant}:{request.resource}"
        scoped_goal_id = f"{tenant}:{request.goal_id}"
        lease = await runtime.locks.acquire(scoped_resource, scoped_goal_id, request.agent_id, request.ttl_ms)
        if lease is None:
            return {"status": "denied", "reason": "lock_unavailable", "granted": False}
        await runtime.metrics.record("lock_acquired", resource=request.resource, goal_id=request.goal_id)
        runtime.recorder.record(
            "lock_acquire",
            agent_id=request.agent_id,
            goal_id=request.goal_id,
            request={
                "method": "POST",
                "path": "/v1/locks/acquire",
                "body": request.model_dump(),
            },
            decision="granted",
            fencing_token=lease.token,
        )
        return {"status": "ok", "granted": True, "fencing_token": lease.token, "expires_at": lease.expires_at}

    @app.post("/v1/locks/release")
    async def release_lock(
        request: LockReleaseRequest,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
    ) -> dict[str, Any]:
        tenant = (x_tenant_id or "default").strip()
        scoped_resource = f"{tenant}:{request.resource}"
        released = await runtime.locks.release(scoped_resource, request.fencing_token)
        if released:
            await runtime.metrics.record("lock_released", resource=request.resource)
            runtime.recorder.record(
                "lock_release",
                request={
                    "method": "POST",
                    "path": "/v1/locks/release",
                    "body": request.model_dump(),
                },
                decision="released",
                fencing_token=request.fencing_token,
            )
        return {"status": "ok" if released else "denied", "released": released}

    @app.get("/v1/state/{goal_id}/{key}")
    async def get_state(
        goal_id: str,
        key: str,
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
    ) -> JSONResponse:
        tenant = (x_tenant_id or "default").strip()
        scoped_goal_id = f"{tenant}:{goal_id}"
        value = await runtime.state.get(scoped_goal_id, key)
        if value is None:
            return JSONResponse({"status": "ok", "value": None, "version": 0})
        return JSONResponse({"status": "ok", "value": value.value, "version": value.version})

    @app.put("/v1/state/{goal_id}/{key}")
    async def put_state(
        goal_id: str,
        key: str,
        request: StateWriteRequest,
        if_match: str | None = Header(default=None),
        x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
    ) -> JSONResponse:
        if if_match is None:
            return JSONResponse({"status": "denied", "reason": "if_match_required"}, status_code=428)
        tenant = (x_tenant_id or "default").strip()
        scoped_goal_id = f"{tenant}:{goal_id}"
        expected_ver = int(if_match)
        try:
            version = await runtime.state.put(scoped_goal_id, key, request.value, expected_ver)
        except (ValueError, StateConflict) as exc:
            current = exc.current_version if isinstance(exc, StateConflict) else 0
            await runtime.metrics.record("lost_update", goal_id=goal_id, key=key)
            runtime.recorder.record(
                "state_put",
                goal_id=goal_id,
                request={"method": "PUT", "path": f"/v1/state/{goal_id}/{key}", "key": key, "body": {"value": request.value}},
                decision="conflict_409",
                state_version={"before": expected_ver, "after": current},
            )
            return JSONResponse(
                {"status": "conflict", "reason": "version_mismatch", "version": current},
                status_code=409,
            )
        runtime.recorder.record(
            "state_put",
            goal_id=goal_id,
            request={"method": "PUT", "path": f"/v1/state/{goal_id}/{key}", "key": key, "body": {"value": request.value}},
            decision="committed",
            state_version={"before": expected_ver, "after": version.version},
        )
        return JSONResponse({"status": "ok", "value": version.value, "version": version.version})

    @app.post("/v1/recording/start")
    async def start_recording(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        trace_id = body.get("trace_id")
        meta = {
            "policy": runtime.policy.to_dict(),
            "settings": {
                "admission_initial": runtime.config.admission_initial,
                "admission_maximum": runtime.config.admission_maximum,
            },
            **(body.get("meta") or {}),
        }
        tid = runtime.recorder.start(trace_id=trace_id, meta=meta)
        return {"status": "ok", "trace_id": tid}

    @app.post("/v1/recording/stop")
    async def stop_recording(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        info = runtime.recorder.stop(outcome=body.get("outcome"))
        return {"status": "ok", **info}

    @app.get("/v1/recording")
    async def list_recordings() -> dict[str, Any]:
        return {
            "status": "ok",
            "active_trace_id": runtime.recorder.trace_id,
            "runs": runtime.recorder.list_runs(),
        }

    @app.get("/v1/recording/{trace_id}")
    async def get_recording(trace_id: str, format: str = "json") -> Response:
        recs = runtime.recorder.records(trace_id)
        if recs is None:
            return JSONResponse({"status": "not_found", "reason": f"trace '{trace_id}' not found"}, status_code=404)
        if format.lower() == "jsonl":
            return Response(
                content=to_jsonl(recs),
                media_type="application/x-ndjson",
                headers={"Content-Disposition": f'attachment; filename="{trace_id}.jsonl"'},
            )
        return JSONResponse({"status": "ok", "trace_id": trace_id, "records": recs})

    @app.post("/v1/replay")
    async def replay_and_diff_endpoint(payload: dict[str, Any]) -> JSONResponse:
        trace_id = payload.get("trace_id")
        raw_records = payload.get("records")
        raw_jsonl = payload.get("jsonl")
        if raw_records:
            base_records = list(raw_records)
        elif raw_jsonl:
            base_records = load_jsonl(raw_jsonl)
        elif trace_id:
            base_records = runtime.recorder.records(str(trace_id)) or []
        else:
            runs = runtime.recorder.list_runs()
            latest_id = runs[-1]["trace_id"] if runs else None
            base_records = (runtime.recorder.records(latest_id) if latest_id else None) or []

        if not base_records:
            return JSONResponse({"status": "error", "reason": "no_trace_records_found"}, status_code=404)

        replay_res = await replay_trace(
            base_records,
            policy_yaml=payload.get("policy_yaml"),
            policy_dict=payload.get("policy_dict"),
            admission_limit=payload.get("admission_limit"),
            max_calls=payload.get("max_calls"),
            max_depth=payload.get("max_depth"),
            max_cost=payload.get("max_cost"),
            bypass_fencing=bool(payload.get("bypass_fencing", False)),
            fault_rate=float(payload.get("fault_rate", 0.0)),
            chaos_seed=int(payload.get("chaos_seed", 42)),
        )
        diff = diff_traces(base_records, replay_res)
        return JSONResponse(diff)

    @app.post("/v1/chaos/config")
    async def configure_chaos_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        runtime.forwarder.chaos.configure(
            enabled=bool(payload.get("enabled", True)),
            fault_rate=float(payload.get("fault_rate", 0.0)),
            seed=int(payload.get("seed", 42)),
            spike_ms=float(payload.get("spike_ms", 120.0)),
        )
        return {"status": "ok", "chaos": runtime.forwarder.chaos.config.to_dict()}

    @app.post("/v1/chaos/sweep")
    async def chaos_sweep_endpoint(payload: dict[str, Any] | None = None) -> JSONResponse:
        body = payload or {}
        trace_id = body.get("trace_id")
        raw_records = body.get("records")
        if raw_records:
            base_records = list(raw_records)
        elif trace_id:
            base_records = runtime.recorder.records(str(trace_id)) or []
        else:
            runs = runtime.recorder.list_runs()
            latest_id = runs[-1]["trace_id"] if runs else None
            base_records = (runtime.recorder.records(latest_id) if latest_id else None) or []

        if not base_records:
            return JSONResponse({"status": "error", "reason": "no_trace_records_found"}, status_code=404)

        rates = tuple(float(r) for r in (body.get("fault_rates") or [0.0, 0.10, 0.30]))
        matrix = await run_chaos_matrix(base_records, fault_rates=rates, seed=int(body.get("seed", 42)))
        return JSONResponse(matrix)

    @app.post("/v1/regressions/export")
    async def export_regression_endpoint(payload: dict[str, Any]) -> JSONResponse:
        trace_id = payload.get("trace_id")
        raw_records = payload.get("records")
        if raw_records:
            base_records = list(raw_records)
        elif trace_id:
            base_records = runtime.recorder.records(str(trace_id)) or []
        else:
            runs = runtime.recorder.list_runs()
            latest_id = runs[-1]["trace_id"] if runs else None
            base_records = (runtime.recorder.records(latest_id) if latest_id else None) or []

        if not base_records:
            return JSONResponse({"status": "error", "reason": "no_trace_records_found"}, status_code=404)

        exported = export_regression_test(
            base_records,
            seq=payload.get("seq"),
            name=payload.get("name"),
        )
        return JSONResponse({"status": "ok", "regression_test": exported})

    @app.post("/v1/regressions/run")
    async def run_regression_endpoint(payload: dict[str, Any] | None = None) -> JSONResponse:
        body = payload or {}
        spec = body.get("spec")
        if spec:
            result = await run_regression_test(spec)
            return JSONResponse({"status": "ok", **result})
        return JSONResponse({"status": "error", "reason": "missing_spec"}, status_code=400)

    @app.get("/v1/incidents")
    async def list_live_incidents() -> dict[str, Any]:
        """Return live runtime incidents detected by IncidentTriggerEngine."""
        items = runtime.incidents.list_live()
        return {"status": "ok", "count": len(items), "incidents": items}

    @app.post("/v1/incidents/analyze")
    async def analyze_trace_incidents(payload: dict[str, Any] | None = None) -> JSONResponse:
        """Extract structured incidents from a recorded trace_id or raw JSONL records."""
        body = payload or {}
        raw_records = body.get("records")
        raw_jsonl = body.get("jsonl")
        trace_id = body.get("trace_id")
        if raw_records:
            recs = list(raw_records)
        elif raw_jsonl:
            recs = load_jsonl(str(raw_jsonl))
        elif trace_id:
            recs = runtime.recorder.records(str(trace_id)) or []
        else:
            runs = runtime.recorder.list_runs()
            latest_id = runs[-1]["trace_id"] if runs else None
            recs = (runtime.recorder.records(latest_id) if latest_id else None) or []
        if not recs:
            return JSONResponse({"status": "error", "reason": "no_trace_records_found"}, status_code=404)
        incs = runtime.incidents.extract_incidents(recs)
        return JSONResponse({"status": "ok", "count": len(incs), "incidents": [i.to_dict() for i in incs]})

    @app.get("/v1/shields")
    async def list_edge_shields(active_only: bool = False) -> dict[str, Any]:
        """List active (and retired) Layer 1 hot-reloaded Edge Shields."""
        items = runtime.hot_reload.list_shields(active_only=active_only)
        return {"status": "ok", "count": len(items), "shields": items}

    @app.post("/v1/shields/apply")
    async def apply_edge_shield(request: Request) -> JSONResponse:
        """Atomically hot-reload a Layer 1 Edge Shield in <50ms without dropping in-flight connections."""
        import yaml as _yaml

        ok_auth, claims, auth_err = runtime.auth.authorize_headers(dict(request.headers), min_role="operator")
        if not ok_auth:
            return JSONResponse({"status": "denied", "reason": auth_err}, status_code=403)

        raw = await request.body()
        if not raw:
            return JSONResponse({"status": "error", "reason": "empty_shield_payload"}, status_code=400)
        ctype = (request.headers.get("content-type") or "").lower()
        try:
            data = json.loads(raw.decode("utf-8")) if "json" in ctype else (_yaml.safe_load(raw.decode("utf-8")) or {})
            if isinstance(data, dict) and "shield" in data and isinstance(data["shield"], dict):
                data = data["shield"]
            if not isinstance(data, dict) or not data.get("shield_id"):
                return JSONResponse({"status": "error", "reason": "missing_shield_id"}, status_code=400)
            shield = EdgeShield.from_dict(data)
        except Exception as exc:
            return JSONResponse({"status": "error", "reason": f"invalid_shield: {exc}"}, status_code=400)

        res = await runtime.hot_reload.apply_shield(shield)
        return JSONResponse(res)

    @app.post("/v1/shields/{shield_id}/retire")
    async def retire_edge_shield(shield_id: str) -> JSONResponse:
        """Atomically retire a Layer 1 Edge Shield once the Layer 2 permanent code patch is applied."""
        res = await runtime.hot_reload.retire_shield(shield_id)
        if res is None:
            return JSONResponse({"status": "not_found", "reason": "unknown_shield"}, status_code=404)
        return JSONResponse(res)

    # ---- Unified Proposal Approval Control Plane (/v1/proposals/*) ----
    def _proposal_store(project_path: str | None = None) -> Any:
        from pathlib import Path as _Path
        from hivebots.proposals import ProposalStore, find_root

        base = _Path(project_path or os.getenv("HIVEGATE_PROJECT_ROOT") or ".").resolve()
        try:
            root = find_root(base)
        except Exception:
            root = base
        return ProposalStore(root)

    @app.get("/v1/proposals")
    async def list_proposals_endpoint(path: str | None = None) -> JSONResponse:
        st = _proposal_store(path)
        return JSONResponse({"status": "ok", "proposals": st.list()})

    @app.get("/v1/proposals/{pid}")
    async def get_proposal_endpoint(pid: str, path: str | None = None) -> JSONResponse:
        from hivebots.proposals import ProposalError

        st = _proposal_store(path)
        try:
            manifest = st.load(pid)
            return JSONResponse({"status": "ok", "proposal": manifest, "diff": st.diff(pid)})
        except ProposalError as exc:
            return JSONResponse({"status": "not_found", "reason": str(exc)}, status_code=404)

    @app.post("/v1/proposals/{pid}/approve")
    async def approve_proposal_endpoint(
        pid: str,
        request: Request,
        payload: dict[str, Any] | None = None,
        x_actor: str | None = Header(default=None, alias="X-Actor"),
        x_actor_role: str | None = Header(default=None, alias="X-Actor-Role"),
    ) -> JSONResponse:
        from hivebots.proposals import ProposalError

        ok_auth, claims, auth_err = runtime.auth.authorize_headers(dict(request.headers), min_role="approver")
        if not ok_auth:
            return JSONResponse({"status": "denied", "reason": auth_err}, status_code=403)

        body = payload or {}
        st = _proposal_store(body.get("path"))
        actor_name = (claims.actor if claims and claims.actor else "") or (x_actor or body.get("by") or "api-approver").strip()
        actor_role = (claims.role if claims and claims.role else "") or (x_actor_role or body.get("role") or "approver").strip()
        try:
            manifest = st.approve(
                pid,
                only=body.get("only"),
                only_findings=body.get("only_findings"),
                by=actor_name,
                role=actor_role,
            )
            signed_audit = runtime.auth.sign_audit_entry(
                {"action": "proposal_approve", "proposal_id": pid, "actor": actor_name, "role": actor_role, "fingerprint": (manifest.get("approval") or {}).get("fingerprint")}
            )
            manifest["approval"]["audit_sig"] = signed_audit["audit_sig"]
            st._save(pid, manifest)
            await runtime.metrics.record("proposal_approved", proposal_id=pid, actor=actor_name)
            return JSONResponse({"status": "ok", "proposal": manifest, "signed_audit": signed_audit})
        except ProposalError as exc:
            return JSONResponse({"status": "denied", "reason": str(exc)}, status_code=409)

    @app.post("/v1/proposals/{pid}/apply")
    async def apply_proposal_endpoint(pid: str, payload: dict[str, Any] | None = None) -> JSONResponse:
        from hivebots.proposals import ProposalError

        body = payload or {}
        st = _proposal_store(body.get("path"))
        try:
            manifest = st.apply(pid, purge_secrets=bool(body.get("purge_secrets", False)))
            await runtime.metrics.record("proposal_applied", proposal_id=pid)
            return JSONResponse({"status": "ok", "proposal": manifest})
        except ProposalError as exc:
            return JSONResponse({"status": "denied", "reason": str(exc)}, status_code=409)

    @app.post("/v1/proposals/{pid}/reject")
    async def reject_proposal_endpoint(pid: str, payload: dict[str, Any] | None = None) -> JSONResponse:
        from hivebots.proposals import ProposalError

        body = payload or {}
        st = _proposal_store(body.get("path"))
        try:
            manifest = st.reject(pid)
            return JSONResponse({"status": "ok", "proposal": manifest})
        except ProposalError as exc:
            return JSONResponse({"status": "denied", "reason": str(exc)}, status_code=409)

    @app.post("/v1/proposals/{pid}/rollback")
    async def rollback_proposal_endpoint(pid: str, payload: dict[str, Any] | None = None) -> JSONResponse:
        from hivebots.proposals import ProposalError

        body = payload or {}
        st = _proposal_store(body.get("path"))
        try:
            manifest = st.rollback(pid)
            return JSONResponse({"status": "ok", "proposal": manifest})
        except ProposalError as exc:
            return JSONResponse({"status": "denied", "reason": str(exc)}, status_code=409)

    @app.post("/v1/proposals/{pid}/purge-backups")
    async def purge_proposal_backups_endpoint(pid: str, payload: dict[str, Any] | None = None) -> JSONResponse:
        body = payload or {}
        st = _proposal_store(body.get("path"))
        purged = st.purge_backups(pid)
        return JSONResponse({"status": "ok", "purged": purged})

    # ---- Progressive Canary, Autonomous SLO Watchdog, Signed RBAC, OTLP & ROI ----
    @app.post("/v1/canary/configure")
    async def configure_canary_endpoint(payload: dict[str, Any]) -> JSONResponse:
        try:
            cfg = runtime.canary.configure(
                primary_target_id=str(payload["primary_target_id"]),
                canary_target_id=str(payload["canary_target_id"]),
                mode=str(payload.get("mode", "dark_mirror")),
                weight_pct=int(payload.get("weight_pct", 10)),
                proposal_id=payload.get("proposal_id"),
            )
            return JSONResponse({"status": "ok", "config": cfg.to_dict()})
        except (KeyError, ValueError) as exc:
            return JSONResponse({"status": "error", "reason": str(exc)}, status_code=400)

    @app.get("/v1/canary/status")
    async def canary_status_endpoint(target_id: str | None = None) -> dict[str, Any]:
        return {"status": "ok", "canary": runtime.canary.status(target_id)}

    @app.post("/v1/canary/promote")
    async def canary_promote_endpoint(payload: dict[str, Any]) -> JSONResponse:
        cfg = runtime.canary.promote(str(payload.get("primary_target_id", "")))
        if cfg is None:
            return JSONResponse({"status": "not_found", "reason": "unknown_canary_target"}, status_code=404)
        return JSONResponse({"status": "ok", "config": cfg.to_dict()})

    @app.post("/v1/canary/halt")
    async def canary_halt_endpoint(payload: dict[str, Any]) -> JSONResponse:
        cfg = runtime.canary.halt(str(payload.get("primary_target_id", "")))
        if cfg is None:
            return JSONResponse({"status": "not_found", "reason": "unknown_canary_target"}, status_code=404)
        return JSONResponse({"status": "ok", "config": cfg.to_dict()})

    @app.post("/v1/canary/flush")
    async def canary_flush_endpoint() -> dict[str, Any]:
        await runtime.canary.flush_mirrors()
        return {"status": "ok"}

    @app.post("/v1/watchdog/register")
    async def watchdog_register_endpoint(payload: dict[str, Any]) -> JSONResponse:
        try:
            dep = runtime.watchdog.register(
                proposal_id=str(payload["proposal_id"]),
                project_root=str(payload["project_root"]),
                target_id=payload.get("target_id"),
                shield_id=payload.get("shield_id"),
                baseline_p99_ms=float(payload.get("baseline_p99_ms", 100.0)),
                consecutive_breach_limit=int(payload.get("consecutive_breach_limit", 2)),
            )
            return JSONResponse({"status": "ok", "deployment": dep.to_dict()})
        except KeyError as exc:
            return JSONResponse({"status": "error", "reason": f"missing_field:{exc}"}, status_code=400)

    @app.post("/v1/watchdog/check")
    async def watchdog_check_endpoint(payload: dict[str, Any]) -> JSONResponse:
        try:
            res = runtime.watchdog.evaluate_window(
                str(payload["deployment_id"]),
                errors_5xx=int(payload.get("errors_5xx", 0)),
                lost_writes=int(payload.get("lost_writes", 0)),
                p99_latency_ms=float(payload.get("p99_latency_ms", 0.0)),
                errors_429=int(payload.get("errors_429", 0)),
            )
            if res.get("triggered_rollback"):
                await runtime.metrics.record("autonomous_rollback", deployment_id=payload["deployment_id"])
            return JSONResponse(res)
        except KeyError as exc:
            return JSONResponse({"status": "not_found", "reason": str(exc)}, status_code=404)

    @app.get("/v1/watchdog/status")
    async def watchdog_status_endpoint() -> dict[str, Any]:
        items = runtime.watchdog.list_deployments()
        return {"status": "ok", "count": len(items), "deployments": items}

    @app.post("/v1/auth/token")
    async def issue_auth_token_endpoint(payload: dict[str, Any]) -> JSONResponse:
        actor = str(payload.get("actor") or "").strip()
        role = str(payload.get("role") or "approver").strip()
        if not actor:
            return JSONResponse({"status": "error", "reason": "missing_actor"}, status_code=400)
        try:
            tok = runtime.auth.issue_token(actor, role=role, ttl_seconds=float(payload.get("ttl_seconds", 3600.0)))
            return JSONResponse({"status": "ok", "actor": actor, "role": role, "token": tok})
        except ValueError as exc:
            return JSONResponse({"status": "error", "reason": str(exc)}, status_code=400)

    @app.get("/v1/roi")
    async def roi_ledger_endpoint(path: str | None = None) -> dict[str, Any]:
        props = _proposal_store(path).list()
        return compute_roi_ledger(runtime, proposals=props)

    @app.get("/v1/otel/export")
    async def otel_export_endpoint(trace_id: str | None = None, path: str | None = None) -> dict[str, Any]:
        recs = (runtime.recorder.records(trace_id) if trace_id else None) or list(runtime.recorder._records)
        bot_events: list[dict[str, Any]] = []
        st = _proposal_store(path)
        for m in st.list()[-3:]:
            ev_path = st._dir(m["id"]) / "events.jsonl"
            if ev_path.is_file():
                for ln in ev_path.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        try:
                            ev = json.loads(ln)
                            ev["proposal_id"] = m["id"]
                            bot_events.append(ev)
                        except Exception:
                            continue
        return export_otlp_json(recs, bot_events)

    return app


app = create_app()
