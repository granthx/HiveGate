"""Layer 1 Edge Shield Synthesizer & Pre-Reload Replay Diff Verifier.

Alongside every Layer 2 permanent shadow code patch, synthesizes an instant
`<50ms` hot-reloadable Layer 1 Edge Shield (`policies/shields/<shield_id>.yaml`)
that stops production bleeding immediately without waiting for human PR merge:
- `http_5xx` (missing payload keys / zero divisors): SchemaEnforcer edge auto-repair
- `overload_429`: AdaptiveLimiter concurrency cap + write quota
- `semantic_loop`: Targeted PolicyEngine deny rule for the looping agent + tool
- `lost_write_409`: Targeted write quota / approval gate on unfenced writes
- `schema_crash` / `latency_sla_breach`: Targeted schema / concurrency shield

Every candidate shield is verified via Replay Diff BEFORE hot-reload to prove
`0` regressions on healthy calls.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Any

from gateway.hot_reload import EdgeShield
from gateway.incident_trigger import RuntimeIncident
from gateway.replay import replay_trace

from .route_mapper import RouteBinding


def _shield_id(incident: RuntimeIncident) -> str:
    h = hashlib.sha256(f"{incident.incident_id}|{incident.kind}|{incident.path}".encode("utf-8")).hexdigest()[:8]
    return f"shield-{h}"


def _infer_5xx_schema_repair(
    incident: RuntimeIncident,
    binding: RouteBinding | None,
    src_text: str | None,
) -> dict[str, Any]:
    """Infer SchemaEnforcer default-injection & minimum-clamping rules from handler AST + failing body."""
    body_sample = incident.sample_request_body or {}
    properties: dict[str, Any] = {}

    # 1. Inspect mapped Python handler AST for missing keys and zero divisors
    if src_text and binding is not None:
        try:
            tree = ast.parse(src_text)
        except SyntaxError:
            tree = None
        if tree is not None:
            handler = None
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == binding.handler_name:
                    handler = node
                    break
            if handler is not None:
                # Dict subscripts like body["currency"] missing from failing payload -> inject safe default
                for node in ast.walk(handler):
                    if (
                        isinstance(node, ast.Subscript)
                        and isinstance(node.slice, ast.Constant)
                        and isinstance(node.slice.value, str)
                    ):
                        key = node.slice.value
                        if key not in body_sample:
                            is_num = any(tok in key.lower() for tok in ("count", "qty", "amount", "price", "total", "splits", "divisor", "rate"))
                            properties[key] = (
                                {"type": "number", "default": 1}
                                if is_num
                                else {"type": "string", "default": "USD" if "curr" in key.lower() else ""}
                            )
                # Unguarded divisions referencing a payload key whose sample value is 0 -> clamp minimum to 1
                zero_keys = {k for k, v in body_sample.items() if v in (0, 0.0, "0")}
                for node in ast.walk(handler):
                    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv)):
                        rseg = ast.get_source_segment(src_text, node.right) or ""
                        for zk in zero_keys:
                            if zk in rseg:
                                properties[zk] = {
                                    "type": "number",
                                    "minimum": 1,
                                    "default": 1,
                                    "x-clamp-minimum": True,
                                }

    # 2. Fallback from failing sample payload alone (if no source AST was available)
    if not properties:
        for k, v in body_sample.items():
            if v in (0, 0.0) and any(tok in k.lower() for tok in ("split", "div", "count", "qty", "batch", "page")):
                properties[k] = {"type": "number", "minimum": 1, "default": 1, "x-clamp-minimum": True}

    if not properties:
        return {}
    return {"type": "object", "properties": properties}


def synthesize_edge_shield(
    incident: RuntimeIncident,
    *,
    binding: RouteBinding | None = None,
    src_text: str | None = None,
) -> EdgeShield:
    """Synthesize a targeted Layer 1 Edge Shield for a RuntimeIncident."""
    sid = _shield_id(incident)
    path_tmpl = binding.path_template if binding is not None else incident.path

    if incident.kind == "http_5xx":
        schema = _infer_5xx_schema_repair(incident, binding, src_text)
        if schema:
            schema_key = f"path:{path_tmpl}" if path_tmpl and not path_tmpl.startswith("/tools/") else incident.tool
            return EdgeShield(
                shield_id=sid,
                incident_id=incident.incident_id,
                kind="schema_repair",
                description=(
                    f"Auto-repair missing/zero fields at edge for {incident.method} {path_tmpl} "
                    f"({', '.join(sorted(schema.get('properties', {}).keys()))})"
                ),
                schema_rules={schema_key: schema},
                target_path=path_tmpl,
                target_tool=incident.tool,
            )
        # Fallback if 5xx cannot be repaired purely via schema defaults: throttle concurrency to protect backend
        return EdgeShield(
            shield_id=sid,
            incident_id=incident.incident_id,
            kind="admission_cap",
            description=f"Throttle concurrent load on crashing route {incident.method} {path_tmpl} while code patch awaits review",
            admission_maximum=2,
            target_path=path_tmpl,
            target_tool=incident.tool,
        )

    if incident.kind == "overload_429":
        return EdgeShield(
            shield_id=sid,
            incident_id=incident.incident_id,
            kind="admission_cap",
            description=f"Cap upstream concurrency to 2 on {path_tmpl} to stop HTTP 429 cascade",
            admission_maximum=2,
            target_path=path_tmpl,
            target_tool=incident.tool,
        )

    if incident.kind == "semantic_loop":
        return EdgeShield(
            shield_id=sid,
            incident_id=incident.incident_id,
            kind="loop_breaker",
            description=f"Quarantine looping agent `{incident.agent_id}` on tool `{incident.tool}`",
            policy_rules=[
                {
                    "name": f"{sid}-loop-quarantine",
                    "agents": [incident.agent_id],
                    "tools": [incident.tool],
                    "decision": "deny",
                    "reason": "edge_shield_loop_quarantined",
                }
            ],
            target_path=path_tmpl,
            target_tool=incident.tool,
        )

    if incident.kind == "lost_write_409":
        return EdgeShield(
            shield_id=sid,
            incident_id=incident.incident_id,
            kind="policy_rule",
            description=f"Require human approval on unfenced `{incident.tool}` writes until fencing code patch lands",
            policy_rules=[
                {
                    "name": f"{sid}-fence-gate",
                    "tools": [incident.tool],
                    "decision": "require_approval",
                    "reason": "edge_shield_unfenced_write",
                }
            ],
            write_quotas={incident.agent_id: 5} if incident.agent_id else {},
            target_path=path_tmpl,
            target_tool=incident.tool,
        )

    return EdgeShield(
        shield_id=sid,
        incident_id=incident.incident_id,
        kind="admission_cap",
        description=f"Protective admission cap for {incident.kind} on {path_tmpl}",
        admission_maximum=2,
        target_path=path_tmpl,
        target_tool=incident.tool,
    )


async def verify_shield_replay(
    shield: EdgeShield,
    records: list[dict[str, Any]],
    *,
    target_asgi_app: Any | None = None,
    target_url: str | None = None,
) -> dict[str, Any]:
    """Verify via Replay Diff that a Layer 1 Edge Shield introduces 0 healthy regressions."""
    before_res = await replay_trace(
        records,
        target_asgi_app=target_asgi_app,
        target_url=target_url,
        fault_rate=0.0,
    )
    after_res = await replay_trace(
        records,
        target_asgi_app=target_asgi_app,
        target_url=target_url,
        fault_rate=0.0,
        edge_shields=[shield],
    )

    before_calls = before_res["call_results"]
    after_calls = after_res["call_results"]
    healthy_before = [seq for seq, r in before_calls.items() if r.get("status") == "ok"]
    healthy_regressions = [
        seq for seq in healthy_before if after_calls.get(seq, {}).get("status") != "ok"
    ]

    b_out = before_res["outcome"]
    a_out = after_res["outcome"]
    before_5xx = int(b_out.get("upstream_errors_5xx", 0))
    after_5xx = int(a_out.get("upstream_errors_5xx", 0))
    before_429 = int(b_out.get("upstream_errors_429", 0))
    after_429 = int(a_out.get("upstream_errors_429", 0))

    zero_reg = len(healthy_regressions) == 0
    shield.verified_zero_regressions = zero_reg
    shield.replay_summary = (
        f"healthy_regressions={len(healthy_regressions)}, "
        f"5xx: {before_5xx}->{after_5xx}, 429: {before_429}->{after_429}"
    )

    return {
        "verified_zero_regressions": zero_reg,
        "healthy_calls_checked": len(healthy_before),
        "healthy_regressions": len(healthy_regressions),
        "before_5xx": before_5xx,
        "after_5xx": after_5xx,
        "before_429": before_429,
        "after_429": after_429,
        "summary": shield.replay_summary,
    }


def save_shield_yaml(shield: EdgeShield, project_root: Path) -> Path:
    """Persist Layer 1 Edge Shield YAML under `<project_root>/policies/shields/<shield_id>.yaml`."""
    shield_dir = project_root / "policies" / "shields"
    shield_dir.mkdir(parents=True, exist_ok=True)
    path = shield_dir / f"{shield.shield_id}.yaml"
    path.write_text(shield.to_yaml(), encoding="utf-8")
    shield.yaml_path = str(path)
    return path
