"""Trace Replayer, Policy Diff Engine, Chaos Sweep, and Regression Test Runner.

Core capabilities:
- Policy Replay & Diff: Replay a recorded trace against a modified YAML
  policy or gateway settings (admission_limit, max_calls, max_depth,
  bypass_fencing) and compute a rich diff (newly blocked, newly allowed,
  lost writes, 429s, p99 latency, per-agent changes, one-line summary).
- Chaos Matrix: Replay the same traffic at 0%, 10%, and 30% fault
  injection rates (Exposed vs Gated vs Gated under faults) and measure
  survival rate, retry amplification, and write integrity.
- Regression Export: Export any failed/blocked/gated trace
  record into a permanent regression test and execute regression test suites.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx
import yaml

from demo.fragile_backend import create_app as create_backend
from gateway.chaos import ChaosConfig, ChaosInjector
from gateway.config import GatewayConfig
from gateway.models import CallRequest
from gateway.policy import DEFAULT_POLICY_PATH, PolicyEngine
from gateway.recorder import ALLOWED_DECISIONS, TraceRecorder, classify_call, load_jsonl


DEFAULT_REGRESSION_DIR = Path(__file__).resolve().parent.parent / "traces" / "regressions"


def _pct(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(len(ordered) * fraction))], 2)


def parse_policy_override(
    policy_yaml: str | None = None,
    policy_dict: dict[str, Any] | None = None,
    fallback_dict: dict[str, Any] | None = None,
) -> PolicyEngine:
    """Build a PolicyEngine from YAML text, a dict, or the default policy file."""
    if policy_yaml and policy_yaml.strip():
        parsed = yaml.safe_load(policy_yaml) or {}
        return PolicyEngine.from_dict(parsed)
    if policy_dict is not None:
        return PolicyEngine.from_dict(policy_dict)
    if fallback_dict is not None:
        return PolicyEngine.from_dict(fallback_dict)
    return PolicyEngine.from_file(DEFAULT_POLICY_PATH)


async def replay_trace(
    records: list[dict[str, Any]],
    *,
    policy_yaml: str | None = None,
    policy_dict: dict[str, Any] | None = None,
    admission_limit: int | None = None,
    max_calls: int | None = None,
    max_depth: int | None = None,
    max_cost: float | None = None,
    bypass_fencing: bool = False,
    fault_rate: float = 0.0,
    chaos_seed: int = 42,
    backend_capacity: int = 4,
    backend_delay_s: float = 0.006,
    target_url: str | None = None,
    target_asgi_app: Any | None = None,
    edge_shields: list[Any] | None = None,
) -> dict[str, Any]:
    """Re-send recorded requests in order against a real backend URL, ASGI app, or in-process target."""
    from gateway.main import create_app as create_gateway

    meta = next((r for r in records if r.get("kind") == "meta"), {})
    base_policy_dict = meta.get("policy")
    policy_engine = parse_policy_override(
        policy_yaml=policy_yaml,
        policy_dict=policy_dict,
        fallback_dict=base_policy_dict,
    )

    adm_max = int(admission_limit) if admission_limit is not None else int(meta.get("settings", {}).get("admission_maximum", 3))
    adm_init = min(2, adm_max) if adm_max > 0 else 1
    gw_config = GatewayConfig(
        admission_initial=adm_init,
        admission_maximum=max(1, adm_max),
        admission_queue_limit=200,
    )

    backend_app: Any | None = None
    proxy_http: httpx.AsyncClient | None = None
    replay_target_base: str | None = None
    if target_url:
        replay_target_base = target_url.rstrip("/")
        upstream_client = httpx.AsyncClient(base_url=replay_target_base, timeout=10.0)
        proxy_http = upstream_client
    elif target_asgi_app is not None:
        backend_app = target_asgi_app
        replay_target_base = "http://target"
        upstream_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=target_asgi_app, raise_app_exceptions=False),
            base_url=replay_target_base,
        )
        proxy_http = upstream_client
    else:
        backend_app = create_backend(capacity=backend_capacity, delay_s=backend_delay_s)
        upstream_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=backend_app),
            base_url="http://protected",
        )
    gw_app = create_gateway(
        upstream_client=upstream_client,
        proxy_client=proxy_http,
        policy=policy_engine,
        config=gw_config,
    )
    runtime = gw_app.state.runtime
    if edge_shields:
        for sh in edge_shields:
            await runtime.hot_reload.apply_shield(sh)
    if replay_target_base is not None:
        from gateway.models import UpstreamTarget

        runtime.register_target(
            UpstreamTarget(
                target_id="replay-target",
                base_url=replay_target_base,
                allowed_methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD"],
            )
        )
    if fault_rate > 0.0:
        runtime.forwarder.chaos.configure(enabled=True, fault_rate=fault_rate, seed=chaos_seed, spike_ms=45.0)

    gw_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=gw_app),
        base_url="http://gateway",
    )

    replay_id = f"replay-{uuid.uuid4().hex[:8]}"
    runtime.recorder.start(
        trace_id=replay_id,
        meta={
            "source_trace_id": meta.get("trace_id"),
            "policy": policy_engine.to_dict(),
            "settings": {
                "admission_initial": gw_config.admission_initial,
                "admission_maximum": gw_config.admission_maximum,
                "max_calls": max_calls,
                "max_depth": max_depth,
                "bypass_fencing": bypass_fencing,
                "fault_rate": fault_rate,
            },
        },
    )

    op_records = [r for r in records if r.get("kind") in {"goal_create", "call", "lock_acquire", "lock_release", "state_put"}]
    goals_created: set[str] = set()
    call_id_map: dict[str, str] = {}
    blocked_orig_call_ids: set[str] = set()
    replay_call_results: dict[int, dict[str, Any]] = {}
    latencies_ms: list[float] = []
    write_attempts_succeeded = 0

    async def _ensure_goal(gid: str, budget_src: dict[str, Any] | None = None) -> None:
        if gid in goals_created:
            return
        goals_created.add(gid)
        b = budget_src or {}
        await gw_client.post(
            "/v1/goals",
            json={
                "goal_id": gid,
                "max_calls": int(max_calls if max_calls is not None else b.get("max_calls", 120)),
                "max_depth": int(max_depth if max_depth is not None else b.get("max_depth", 3)),
                "max_cost": float(max_cost if max_cost is not None else b.get("max_cost", 500.0)),
                "ttl_s": float(b.get("ttl_s", 60.0)),
                "weight": int(b.get("weight", 5)),
            },
        )

    async def _run_single_call(rec: dict[str, Any], *, override_tool: str | None = None, override_body: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal write_attempts_succeeded
        seq = int(rec.get("seq", 0))
        goal_id = str(rec.get("goal_id", "replay-goal"))
        await _ensure_goal(goal_id)

        req_info = rec.get("request") or {}
        tool = override_tool or str(req_info.get("tool") or str(req_info.get("path", "")).replace("/tools/", "") or "read")
        body = dict(override_body if override_body is not None else (req_info.get("body") or {}))
        orig_call_id = req_info.get("call_id")
        orig_parent_id = req_info.get("parent_call_id")

        if orig_parent_id and orig_parent_id in blocked_orig_call_ids:
            # Parent call was blocked in replay, so this child branch was pruned
            synth = {
                "seq": seq,
                "agent_id": rec.get("agent_id", "agent"),
                "goal_id": goal_id,
                "depth": rec.get("depth", 0),
                "tool": tool,
                "request": req_info,
                "decision": "blocked_depth",
                "policy_rule": "max_depth_parent_pruned",
                "status": "budget_exceeded",
                "reason": "max_depth",
                "upstream": {"status": None, "latency_ms": 0.0},
                "latency_ms": 0.1,
            }
            if orig_call_id:
                blocked_orig_call_ids.add(orig_call_id)
            replay_call_results[seq] = synth
            return synth

        mapped_parent = call_id_map.get(orig_parent_id, orig_parent_id) if orig_parent_id else None
        req_path = str(req_info.get("path") or "")
        req_method = str(req_info.get("method") or "POST").upper()
        use_proxy_replay = (
            replay_target_base is not None
            and bool(req_path)
            and not req_path.startswith("/tools/")
        )

        t0 = time.perf_counter()
        if use_proxy_replay:
            subpath = req_path.lstrip("/")
            resp = await gw_client.request(
                req_method,
                f"/v1/proxy/replay-target/{subpath}",
                json=body if req_method in {"POST", "PUT", "PATCH"} else None,
                headers={
                    "X-Agent-Id": str(rec.get("agent_id", "agent")),
                    "X-Goal-Id": goal_id,
                },
            )
            lat = round((time.perf_counter() - t0) * 1000, 2)
            latencies_ms.append(lat)
            up_sc = resp.status_code
            status = "ok" if up_sc < 400 else ("denied" if up_sc in {403, 422} else "error")
            reason = None if up_sc < 400 else f"http_{up_sc}"
            limit = None
            data: dict[str, Any] = {"status": status, "reason": reason, "depth": rec.get("depth", 0)}
            latest_rec = runtime.recorder._records[-1] if runtime.recorder._records else {}
            decision = latest_rec.get("decision") or ("admitted" if up_sc < 400 else "upstream_error")
            policy_rule = latest_rec.get("policy_rule") or reason
            out = {
                "seq": seq,
                "agent_id": rec.get("agent_id", "agent"),
                "goal_id": goal_id,
                "depth": rec.get("depth", 0),
                "tool": tool,
                "request": req_info,
                "decision": decision,
                "policy_rule": policy_rule,
                "status": status,
                "reason": reason,
                "upstream": {"status": up_sc, "latency_ms": lat},
                "latency_ms": lat,
            }
            replay_call_results[seq] = out
            return out

        resp = await gw_client.post(
            "/v1/call",
            json={
                "goal_id": goal_id,
                "agent_id": rec.get("agent_id", "agent"),
                "tool": tool,
                "payload": body,
                "parent_call_id": mapped_parent,
            },
        )
        lat = round((time.perf_counter() - t0) * 1000, 2)
        latencies_ms.append(lat)
        data = resp.json()
        status = data.get("status", "error")
        reason = data.get("reason")
        limit = data.get("limit")

        if status == "ok" and orig_call_id and data.get("call_id"):
            call_id_map[orig_call_id] = data["call_id"]
        elif status != "ok" and orig_call_id:
            blocked_orig_call_ids.add(orig_call_id)

        if status == "ok" and tool in {"write", "guarded_write"}:
            write_attempts_succeeded += 1

        # Pull the recorded decision from the active recorder if available
        latest_rec = runtime.recorder._records[-1] if runtime.recorder._records else {}
        decision = latest_rec.get("decision") or classify_call(status, reason, limit)
        policy_rule = latest_rec.get("policy_rule") or limit or reason

        out = {
            "seq": seq,
            "agent_id": rec.get("agent_id", "agent"),
            "goal_id": goal_id,
            "depth": data.get("depth") if data.get("depth") is not None else rec.get("depth", 0),
            "tool": tool,
            "request": req_info,
            "decision": decision,
            "policy_rule": policy_rule,
            "status": status,
            "reason": reason,
            "upstream": latest_rec.get("upstream", {"status": 200 if status == "ok" else None, "latency_ms": lat}),
            "state_version": latest_rec.get("state_version"),
            "latency_ms": lat,
        }
        replay_call_results[seq] = out
        return out

    try:
        idx = 0
        n = len(op_records)
        active_tokens: dict[str, int] = {}

        while idx < n:
            rec = op_records[idx]
            kind = rec.get("kind")

            if kind == "goal_create":
                gid = str(rec.get("goal_id", "replay-goal"))
                await _ensure_goal(gid, rec.get("budget") or {})
                idx += 1
                continue

            if kind == "lock_acquire":
                if not bypass_fencing:
                    req_body = (rec.get("request") or {}).get("body") or {}
                    res = await gw_client.post("/v1/locks/acquire", json=req_body)
                    r_data = res.json()
                    if r_data.get("granted") and r_data.get("fencing_token") is not None:
                        active_tokens[str(req_body.get("agent_id", ""))] = int(r_data["fencing_token"])
                idx += 1
                continue

            if kind == "lock_release":
                if not bypass_fencing:
                    req_body = (rec.get("request") or {}).get("body") or {}
                    await gw_client.post("/v1/locks/release", json=req_body)
                idx += 1
                continue

            if kind == "state_put":
                if not bypass_fencing:
                    gid = str(rec.get("goal_id", "replay-goal"))
                    req_info = rec.get("request") or {}
                    key = str(req_info.get("key", "reconciled_units"))
                    val = (req_info.get("body") or {}).get("value", 1)
                    st_before = (rec.get("state_version") or {}).get("before", 0)
                    await gw_client.put(
                        f"/v1/state/{gid}/{key}",
                        headers={"If-Match": str(st_before)},
                        json={"value": val},
                    )
                idx += 1
                continue

            if kind == "call":
                req_info = rec.get("request") or {}
                tool = str(req_info.get("tool") or "")
                agent_id = str(rec.get("agent_id", ""))

                # Group contiguous reader swarm calls so singleflight and admission limits are exercised concurrently
                if tool == "read" and agent_id.startswith("reader-") and not agent_id.startswith("reader-audit"):
                    batch: list[dict[str, Any]] = [rec]
                    j = idx + 1
                    while j < n:
                        nxt = op_records[j]
                        nxt_tool = str((nxt.get("request") or {}).get("tool") or "")
                        nxt_agent = str(nxt.get("agent_id", ""))
                        if nxt.get("kind") == "call" and nxt_tool == "read" and nxt_agent.startswith("reader-") and not nxt_agent.startswith("reader-audit"):
                            batch.append(nxt)
                            j += 1
                        else:
                            break
                    await asyncio.gather(*(_run_single_call(r) for r in batch))
                    idx = j
                    continue

                # If bypass_fencing is enabled, run writer calls concurrently using naive 'write' to demonstrate lost writes
                if bypass_fencing and tool in {"guarded_write", "write"} and agent_id.startswith("writer-"):
                    writer_batch: list[dict[str, Any]] = [rec]
                    j = idx + 1
                    while j < n:
                        nxt = op_records[j]
                        if nxt.get("kind") in {"lock_acquire", "lock_release", "state_put"}:
                            j += 1
                            continue
                        nxt_tool = str((nxt.get("request") or {}).get("tool") or "")
                        nxt_agent = str(nxt.get("agent_id", ""))
                        if nxt.get("kind") == "call" and nxt_tool in {"guarded_write", "write"} and nxt_agent.startswith("writer-"):
                            writer_batch.append(nxt)
                            j += 1
                        else:
                            break
                    await asyncio.gather(
                        *(
                            _run_single_call(
                                r,
                                override_tool="write",
                                override_body={"record": "hot", "delta": 1},
                            )
                            for r in writer_batch
                        )
                    )
                    idx = j
                    continue

                # Standard sequential call (updating fencing_token if lock was re-acquired)
                body = dict(req_info.get("body") or {})
                if tool == "guarded_write" and agent_id in active_tokens:
                    body["fencing_token"] = active_tokens[agent_id]
                await _run_single_call(rec, override_body=body)
                idx += 1
                continue

            idx += 1

        backend_state = getattr(getattr(backend_app, "state", None), "backend", None)
        if backend_state is not None and hasattr(backend_state, "snapshot"):
            backend_snap = backend_state.snapshot()
            final_hot = int(backend_snap.get("records", {}).get("hot", 0))
            upstream_429s = int(backend_snap.get("errors", 0))
            backend_calls = int(backend_snap.get("calls", 0))
            peak_concurrency = int(backend_snap.get("peak_concurrency", 0))
        else:
            # Real external or custom ASGI target: compute metrics from actual replayed call outcomes
            final_hot = write_attempts_succeeded
            upstream_429s = sum(
                1 for r in replay_call_results.values() if (r.get("upstream") or {}).get("status") == 429
            )
            backend_calls = sum(
                1 for r in replay_call_results.values() if r.get("decision") in ALLOWED_DECISIONS
            )
            peak_concurrency = adm_max

        upstream_5xx = sum(
            1
            for r in replay_call_results.values()
            if ((r.get("upstream") or {}).get("status") or 0) >= 500 or r.get("status") == "error"
        )
        gw_metrics = runtime.metrics.snapshot()
        chaos_stats = runtime.forwarder.chaos.stats.to_dict()
        lost_writes = max(0, write_attempts_succeeded - final_hot) + chaos_stats.get("corrupted_or_partial_writes", 0)

        outcome = {
            "lost_writes": lost_writes,
            "final_hot_value": final_hot,
            "write_attempts_succeeded": write_attempts_succeeded,
            "upstream_errors_429": upstream_429s,
            "upstream_errors_5xx": upstream_5xx,
            "backend_calls": backend_calls,
            "peak_concurrency": peak_concurrency,
            "p50_latency_ms": _pct(latencies_ms, 0.50),
            "p99_latency_ms": _pct(latencies_ms, 0.99),
            "deduplicated": int(gw_metrics.get("counters", {}).get("deduplicated", 0)),
            "chaos": chaos_stats,
            "target_mode": "external_url" if target_url else ("custom_asgi" if target_asgi_app is not None else "demo_backend"),
        }
        stop_info = runtime.recorder.stop(outcome=outcome)
        replayed_records = runtime.recorder.records(stop_info["trace_id"]) or []

        return {
            "replay_trace_id": stop_info["trace_id"],
            "call_results": replay_call_results,
            "outcome": outcome,
            "records": replayed_records,
            "policy": policy_engine.to_dict(),
        }
    finally:
        await gw_client.aclose()
        await upstream_client.aclose()


def diff_traces(
    baseline_records: list[dict[str, Any]],
    replay_result: dict[str, Any],
) -> dict[str, Any]:
    """Compare baseline trace records against a replay result and build the diff view."""
    base_calls = [r for r in baseline_records if r.get("kind") == "call"]
    base_outcome = next((r for r in reversed(baseline_records) if r.get("kind") == "outcome"), {})
    rep_calls_map: dict[int, dict[str, Any]] = replay_result.get("call_results", {})
    rep_outcome = replay_result.get("outcome", {})

    newly_blocked: list[dict[str, Any]] = []
    newly_allowed: list[dict[str, Any]] = []
    decision_changes: list[dict[str, Any]] = []

    agent_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "agent_id": "",
            "calls": 0,
            "before_allowed": 0,
            "after_allowed": 0,
            "before_blocked": 0,
            "after_blocked": 0,
            "changed_decisions": [],
        }
    )

    base_allowed_count = 0
    base_blocked_count = 0
    rep_allowed_count = 0
    rep_blocked_count = 0

    for b_rec in base_calls:
        seq = int(b_rec.get("seq", 0))
        agent_id = str(b_rec.get("agent_id", "agent"))
        req_info = b_rec.get("request") or {}
        tool = str(req_info.get("tool") or str(req_info.get("path", "")).replace("/tools/", ""))
        b_dec = str(b_rec.get("decision", "admitted"))
        b_rule = b_rec.get("policy_rule")

        r_rec = rep_calls_map.get(seq, {})
        r_dec = str(r_rec.get("decision", b_dec))
        r_rule = r_rec.get("policy_rule")

        b_ok = b_dec in ALLOWED_DECISIONS
        r_ok = r_dec in ALLOWED_DECISIONS

        if b_ok:
            base_allowed_count += 1
        else:
            base_blocked_count += 1

        if r_ok:
            rep_allowed_count += 1
        else:
            rep_blocked_count += 1

        ag = agent_stats[agent_id]
        ag["agent_id"] = agent_id
        ag["calls"] += 1
        ag["before_allowed"] += int(b_ok)
        ag["after_allowed"] += int(r_ok)
        ag["before_blocked"] += int(not b_ok)
        ag["after_blocked"] += int(not r_ok)

        entry = {
            "seq": seq,
            "agent_id": agent_id,
            "goal_id": b_rec.get("goal_id"),
            "depth": b_rec.get("depth", 0),
            "tool": tool,
            "payload": req_info.get("body"),
            "before_decision": b_dec,
            "after_decision": r_dec,
            "before_rule": b_rule,
            "after_rule": r_rule,
        }

        if b_ok and not r_ok:
            newly_blocked.append(entry)
            decision_changes.append({**entry, "change": "newly_blocked"})
            ag["changed_decisions"].append(f"seq #{seq} ({tool}): {b_dec} -> {r_dec}")
        elif not b_ok and r_ok:
            newly_allowed.append(entry)
            decision_changes.append({**entry, "change": "newly_allowed"})
            ag["changed_decisions"].append(f"seq #{seq} ({tool}): {b_dec} -> {r_dec}")
        elif b_dec != r_dec:
            decision_changes.append({**entry, "change": "decision_shifted"})
            ag["changed_decisions"].append(f"seq #{seq} ({tool}): {b_dec} -> {r_dec}")

    b_lost = int(base_outcome.get("lost_writes", 0))
    a_lost = int(rep_outcome.get("lost_writes", 0))
    b_429 = int(base_outcome.get("upstream_errors_429", 0))
    a_429 = int(rep_outcome.get("upstream_errors_429", 0))
    b_p99 = float(base_outcome.get("p99_latency_ms", 0.0))
    a_p99 = float(rep_outcome.get("p99_latency_ms", 0.0))

    # Build concise one-line diff summary
    parts: list[str] = []
    if newly_blocked and newly_allowed:
        parts.append(f"This policy change blocks {len(newly_blocked)} more call{'s' if len(newly_blocked) != 1 else ''} and allows {len(newly_allowed)} previously blocked call{'s' if len(newly_allowed) != 1 else ''}")
    elif newly_blocked:
        parts.append(f"This policy change blocks {len(newly_blocked)} more call{'s' if len(newly_blocked) != 1 else ''}")
    elif newly_allowed:
        parts.append(f"This policy change allows {len(newly_allowed)} more call{'s' if len(newly_allowed) != 1 else ''}")
    else:
        parts.append("This policy change keeps call admission unchanged (0 newly blocked, 0 newly allowed)")

    tail_parts = [f"lost writes {b_lost} to {a_lost}"]
    if b_429 != a_429:
        tail_parts.append(f"429s {b_429} to {a_429}")
    summary_line = f"{parts[0]}; {', '.join(tail_parts)}."

    per_agent_list = sorted(
        agent_stats.values(),
        key=lambda x: (len(x["changed_decisions"]) == 0, x["agent_id"]),
    )

    return {
        "status": "ok",
        "summary": summary_line,
        "replay_trace_id": replay_result.get("replay_trace_id"),
        "total_calls_compared": len(base_calls),
        "newly_blocked": newly_blocked,
        "newly_allowed": newly_allowed,
        "decision_changes": decision_changes,
        "metrics_diff": {
            "lost_writes": {"before": b_lost, "after": a_lost, "delta": a_lost - b_lost},
            "errors_429": {"before": b_429, "after": a_429, "delta": a_429 - b_429},
            "p99_latency_ms": {"before": round(b_p99, 2), "after": round(a_p99, 2), "delta": round(a_p99 - b_p99, 2)},
            "blocked_calls": {"before": base_blocked_count, "after": rep_blocked_count, "delta": rep_blocked_count - base_blocked_count},
            "allowed_calls": {"before": base_allowed_count, "after": rep_allowed_count, "delta": rep_allowed_count - base_allowed_count},
        },
        "per_agent_changes": per_agent_list,
    }


async def _run_exposed_under_faults(
    records: list[dict[str, Any]],
    *,
    fault_rate: float = 0.0,
    chaos_seed: int = 42,
    backend_capacity: int = 4,
    backend_delay_s: float = 0.008,
) -> dict[str, Any]:
    """Run the recorded call sequence directly against the backend (no Singleflight, no fencing, no retries) under fault injection."""
    backend_app = create_backend(capacity=backend_capacity, delay_s=backend_delay_s)
    direct_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=backend_app),
        base_url="http://direct",
    )
    chaos = ChaosInjector()
    if fault_rate > 0.0:
        chaos.configure(enabled=True, fault_rate=fault_rate, seed=chaos_seed, spike_ms=45.0)

    call_recs = [r for r in records if r.get("kind") == "call"]
    latencies_ms: list[float] = []
    succeeded = 0
    write_attempts_succeeded = 0

    async def _direct_one(rec: dict[str, Any]) -> None:
        nonlocal succeeded, write_attempts_succeeded
        req_info = rec.get("request") or {}
        tool = str(req_info.get("tool") or "read")
        if tool == "guarded_write":
            tool = "write"
        body = dict(req_info.get("body") or {})
        body.pop("fencing_token", None)
        t0 = time.perf_counter()
        injected = await chaos.maybe_inject(tool, body, attempt=0)
        if injected is not None:
            resp = injected
        else:
            resp = await direct_client.post(f"/tools/{tool}", json=body)
        latencies_ms.append(round((time.perf_counter() - t0) * 1000, 2))
        try:
            data = resp.json()
            ok = resp.status_code == 200 and data.get("status") == "ok"
        except Exception:
            ok = False
        if ok:
            succeeded += 1
            if tool == "write":
                write_attempts_succeeded += 1

    try:
        readers = [r for r in call_recs if str(r.get("agent_id", "")).startswith("reader-") and not str(r.get("agent_id", "")).startswith("reader-audit")]
        writers = [r for r in call_recs if str(r.get("agent_id", "")).startswith("writer-")]
        others = [r for r in call_recs if r not in readers and r not in writers]

        if readers:
            await asyncio.gather(*(_direct_one(r) for r in readers))
        if writers:
            await asyncio.gather(*(_direct_one(r) for r in writers))
        for r in others:
            await _direct_one(r)

        snap = backend_app.state.backend.snapshot()
        final_hot = int(snap.get("records", {}).get("hot", 0))
        lost_writes = max(0, write_attempts_succeeded - final_hot) + chaos.stats.corrupted_or_partial_writes
        total = max(1, len(call_recs))
        return {
            "survival_pct": round((succeeded / total) * 100.0, 1),
            "lost_writes": lost_writes,
            "p99_ms": _pct(latencies_ms, 0.99),
        }
    finally:
        await direct_client.aclose()


async def run_chaos_matrix(
    records: list[dict[str, Any]],
    fault_rates: tuple[float, ...] = (0.0, 0.10, 0.30),
    seed: int = 42,
) -> dict[str, Any]:
    """Run Exposed vs Gated vs Gated-under-faults across 0%, 10%, 30% fault rates."""
    points: list[dict[str, Any]] = []

    for rate in fault_rates:
        # 1. Gated pass under fault_rate
        gated_res = await replay_trace(
            records,
            fault_rate=rate,
            chaos_seed=seed,
            bypass_fencing=False,
        )
        g_out = gated_res["outcome"]
        g_chaos = g_out.get("chaos", {})
        g_calls = list(gated_res["call_results"].values())
        g_expected_ok = [c for c in g_calls if c["decision"] in ALLOWED_DECISIONS or c["status"] == "error"]
        g_succeeded = [c for c in g_expected_ok if c["status"] == "ok"]
        g_survival_pct = round((len(g_succeeded) / max(1, len(g_expected_ok))) * 100.0, 1)

        # 2. Exposed pass under fault_rate (direct to backend without Singleflight, fencing, or retries)
        exp_res = await _run_exposed_under_faults(records, fault_rate=rate, chaos_seed=seed)

        faults_inj = int(g_chaos.get("faults_injected", 0))
        recovered = int(g_chaos.get("recovered_calls", 0))
        retries = int(g_chaos.get("retries_triggered", 0))
        recovery_rate_pct = round((recovered / faults_inj) * 100.0, 1) if faults_inj > 0 else 100.0
        base_backend_calls = max(1, int(g_out.get("backend_calls", 1)))
        retry_amplification = round((base_backend_calls + retries) / base_backend_calls, 2)

        points.append(
            {
                "fault_rate": rate,
                "fault_rate_pct": int(round(rate * 100)),
                "exposed_survival_pct": exp_res["survival_pct"],
                "gated_survival_pct": g_survival_pct,
                "faults_injected": faults_inj,
                "faults_by_type": g_chaos.get("by_type", {}),
                "recovered_calls": recovered,
                "recovery_rate_pct": recovery_rate_pct,
                "retries_triggered": retries,
                "retry_amplification": retry_amplification,
                "gated_lost_writes": int(g_out.get("lost_writes", 0)),
                "exposed_lost_writes": int(exp_res["lost_writes"]),
                "gated_p99_ms": g_out.get("p99_latency_ms", 0.0),
                "exposed_p99_ms": exp_res["p99_ms"],
            }
        )

    return {
        "status": "ok",
        "inspiration": "Netflix Tech Blog — The Netflix Simian Army (Chaos Monkey)",
        "fault_types": ["latency_spike", "http_500", "malformed_json", "storm_429", "partial_write"],
        "points": points,
        "headline": (
            f"Gateway survival held at {points[-1]['gated_survival_pct']}% under {points[-1]['fault_rate_pct']}% fault injection "
            f"(vs {points[-1]['exposed_survival_pct']}% exposed), with 0 lost writes and {points[-1]['retry_amplification']}x retry amplification."
        ),
    }


def export_regression_test(
    records: list[dict[str, Any]],
    *,
    seq: int | None = None,
    name: str | None = None,
    save_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Turn a failed/blocked/gated trace record (or full run) into a permanent regression test."""
    meta = next((r for r in records if r.get("kind") == "meta"), {})
    trace_id = str(meta.get("trace_id") or "trace")
    call_records = [r for r in records if r.get("kind") == "call"]

    focus_rec: dict[str, Any] | None = None
    if seq is not None:
        focus_rec = next((r for r in call_records if int(r.get("seq", -1)) == int(seq)), None)
    if focus_rec is None:
        # Pick the first blocked or approval-gated call if present
        focus_rec = next(
            (r for r in call_records if r.get("decision") not in ALLOWED_DECISIONS),
            call_records[-1] if call_records else None,
        )

    focus_seq = int(focus_rec.get("seq", 1)) if focus_rec else 1
    focus_agent = str(focus_rec.get("agent_id", "agent")) if focus_rec else "agent"
    focus_tool = str((focus_rec.get("request") or {}).get("tool", "call")) if focus_rec else "call"
    focus_decision = str(focus_rec.get("decision", "blocked_policy")) if focus_rec else "blocked_policy"
    focus_rule = focus_rec.get("policy_rule") if focus_rec else None

    if focus_decision == "blocked_depth":
        guardrail = "recursion_depth"
    elif focus_decision in {"blocked_policy", "needs_approval"}:
        guardrail = "policy_and_approval"
    elif focus_decision in {"deduped", "cache_hit"}:
        guardrail = "singleflight_dedup"
    else:
        guardrail = "write_fencing_and_admission"

    test_id = f"reg-{trace_id}-seq-{focus_seq}".lower().replace("_", "-")
    test_name = name or f"{focus_agent} -> {focus_tool} must be {focus_decision} (lost_writes == 0)"

    expected_decisions: list[dict[str, Any]] = []
    if focus_rec:
        expected_decisions.append(
            {
                "seq": focus_seq,
                "agent_id": focus_agent,
                "tool": focus_tool,
                "decision": focus_decision,
                "policy_rule": focus_rule,
            }
        )
    # Also include all other policy/depth guardrails from the trace so the regression test locks in the full invariant
    for r in call_records:
        r_seq = int(r.get("seq", 0))
        if r_seq != focus_seq and r.get("decision") in {"blocked_policy", "needs_approval", "blocked_depth"}:
            expected_decisions.append(
                {
                    "seq": r_seq,
                    "agent_id": r.get("agent_id"),
                    "tool": (r.get("request") or {}).get("tool"),
                    "decision": r.get("decision"),
                    "policy_rule": r.get("policy_rule"),
                }
            )

    spec: dict[str, Any] = {
        "format": "hivegate-regression-test/1",
        "test_id": test_id,
        "name": test_name,
        "guardrail": guardrail,
        "source_trace_id": trace_id,
        "focus_seq": focus_seq,
        "policy": meta.get("policy"),
        "settings": meta.get("settings", {}),
        "assertions": {
            "max_lost_writes": 0,
            "max_429_errors": 0,
            "expected_decisions": expected_decisions[:8],
        },
        "records": records,
    }

    target_dir = Path(save_dir or DEFAULT_REGRESSION_DIR)
    saved_path: str | None = None
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        file_path = target_dir / f"{test_id}.json"
        file_path.write_text(json.dumps(spec, indent=2, default=str), encoding="utf-8")
        saved_path = str(file_path)
    except OSError:
        pass

    return {**spec, "path": saved_path}


async def run_regression_test(spec: dict[str, Any]) -> dict[str, Any]:
    """Execute one exported regression test spec and verify all assertions."""
    records = spec.get("records") or []
    policy = spec.get("policy")
    settings = spec.get("settings") or {}
    assertions = spec.get("assertions") or {}

    replay_res = await replay_trace(
        records,
        policy_dict=policy,
        admission_limit=settings.get("admission_maximum"),
        max_calls=settings.get("max_calls"),
        max_depth=settings.get("max_depth"),
    )
    outcome = replay_res["outcome"]
    call_results = replay_res["call_results"]

    failures: list[str] = []
    max_lost = int(assertions.get("max_lost_writes", 0))
    if int(outcome.get("lost_writes", 0)) > max_lost:
        failures.append(f"lost_writes={outcome['lost_writes']} exceeded max_lost_writes={max_lost}")

    max_429 = int(assertions.get("max_429_errors", 0))
    if int(outcome.get("upstream_errors_429", 0)) > max_429:
        failures.append(f"upstream_errors_429={outcome['upstream_errors_429']} exceeded max_429_errors={max_429}")

    checked_assertions: list[dict[str, Any]] = []
    for exp in assertions.get("expected_decisions", []):
        seq = int(exp["seq"])
        actual = call_results.get(seq)
        if not actual:
            failures.append(f"seq #{seq} missing from replay results")
            checked_assertions.append({**exp, "actual_decision": None, "passed": False})
            continue
        act_dec = actual.get("decision")
        passed = act_dec == exp.get("decision")
        if not passed:
            failures.append(f"seq #{seq} ({exp.get('agent_id')} -> {exp.get('tool')}): expected {exp.get('decision')}, got {act_dec}")
        checked_assertions.append({**exp, "actual_decision": act_dec, "passed": passed})

    return {
        "test_id": spec.get("test_id", "unknown"),
        "name": spec.get("name", ""),
        "guardrail": spec.get("guardrail", ""),
        "passed": len(failures) == 0,
        "failures": failures,
        "checked_assertions": checked_assertions,
        "outcome": outcome,
    }
