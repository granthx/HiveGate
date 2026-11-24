"""OpenTelemetry (OTLP JSON) & W3C `traceparent` Exporter for HiveGate + HiveBots.

Exports both live `gateway/` runtime call traces AND `hivebots/` OpenClaw swarm events
(`QueenGate`, `BuzzScout`, `HiveEye`, `CombMind`, `WaxSmith`, `StingGuard`, `CombGate`, `HiveClaw`)
into standard OTLP `resourceSpans` JSON compatible with Grafana Tempo, Jaeger, and Datadog.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any


def _hex_id(raw: str | None, length: int) -> str:
    if raw:
        cleaned = "".join(ch for ch in raw.lower() if ch in "0123456789abcdef")
        if len(cleaned) >= length:
            return cleaned[:length]
    return hashlib.sha256((raw or str(time.time_ns())).encode("utf-8")).hexdigest()[:length]


def build_traceparent(trace_id: str, span_id: str, *, sampled: bool = True) -> str:
    """Build a valid W3C Trace Context `traceparent` header (`00-<32hex>-<16hex>-<2hex>`)."""
    tid = _hex_id(trace_id, 32)
    sid = _hex_id(span_id, 16)
    flags = "01" if sampled else "00"
    return f"00-{tid}-{sid}-{flags}"


def parse_traceparent(header_val: str) -> tuple[str, str] | None:
    """Parse a W3C `traceparent` header into (trace_id, parent_span_id)."""
    parts = (header_val or "").strip().split("-")
    if len(parts) != 4 or len(parts[1]) != 32 or len(parts[2]) != 16:
        return None
    return parts[1].lower(), parts[2].lower()


def _otlp_attr(key: str, value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    return {"key": key, "value": {"stringValue": str(value)}}


def export_otlp_json(
    gateway_records: list[dict[str, Any]] | None = None,
    hivebot_events: list[dict[str, Any]] | None = None,
    *,
    service_name: str = "hivegate-control-plane",
    service_version: str = "0.2.2",
) -> dict[str, Any]:
    """Build an OTLP JSON `ExportTraceServiceRequest` document from gateway + HiveBots traces."""
    now_ns = time.time_ns()
    gw_spans: list[dict[str, Any]] = []
    bot_spans: list[dict[str, Any]] = []

    for idx, rec in enumerate(gateway_records or []):
        if rec.get("kind") not in {"call", "shield_apply", "lock_acquire", "state_put"}:
            continue
        req = rec.get("request") or {}
        tid = _hex_id(str(rec.get("goal_id") or rec.get("trace_id") or "gw-trace"), 32)
        sid = _hex_id(str(req.get("call_id") or f"gw-{idx}-{rec.get('seq', idx)}"), 16)
        psid = _hex_id(str(req.get("parent_call_id")), 16) if req.get("parent_call_id") else ""
        lat_ms = float((rec.get("upstream") or {}).get("latency_ms") or 1.0)
        start_ns = now_ns - int((len(gateway_records or []) - idx) * 2_000_000)
        end_ns = start_ns + max(100_000, int(lat_ms * 1_000_000))
        is_err = rec.get("status") in {"error", "denied"}
        span = {
            "traceId": tid,
            "spanId": sid,
            **({"parentSpanId": psid} if psid else {}),
            "name": f"hivegate.{rec.get('kind')}.{req.get('tool') or req.get('path') or 'op'}",
            "kind": 2,  # SPAN_KIND_SERVER
            "startTimeUnixNano": str(start_ns),
            "endTimeUnixNano": str(end_ns),
            "attributes": [
                _otlp_attr("hivegate.agent_id", rec.get("agent_id", "unknown")),
                _otlp_attr("hivegate.decision", rec.get("decision", "admitted")),
                _otlp_attr("http.method", req.get("method", "POST")),
                _otlp_attr("http.target", req.get("path", "/")),
                _otlp_attr("w3c.traceparent", build_traceparent(tid, sid)),
            ],
            "status": {"code": 2 if is_err else 1, "message": str(rec.get("reason") or "")},
        }
        gw_spans.append(span)

    for idx, ev in enumerate(hivebot_events or []):
        tid = _hex_id(str(ev.get("proposal_id") or "hivebots-swarm"), 32)
        sid = _hex_id(f"bot-{idx}-{ev.get('bot', 'queengate')}-{ev.get('action', 'step')}", 16)
        start_ns = now_ns - int((len(hivebot_events or []) - idx) * 1_000_000)
        end_ns = start_ns + 500_000
        bot_spans.append(
            {
                "traceId": tid,
                "spanId": sid,
                "name": f"hivebots.{ev.get('role', 'bot')}.{ev.get('action', 'event')}",
                "kind": 1,  # SPAN_KIND_INTERNAL
                "startTimeUnixNano": str(start_ns),
                "endTimeUnixNano": str(end_ns),
                "attributes": [
                    _otlp_attr("hivebots.bot_id", ev.get("bot", "agent:queengate:main")),
                    _otlp_attr("hivebots.role", ev.get("role", "orchestrator")),
                    _otlp_attr("hivebots.file", ev.get("file", "")),
                    _otlp_attr("w3c.traceparent", build_traceparent(tid, sid)),
                ],
                "status": {"code": 1, "message": ""},
            }
        )

    scope_spans: list[dict[str, Any]] = []
    if gw_spans:
        scope_spans.append({"scope": {"name": "hivegate.gateway", "version": service_version}, "spans": gw_spans})
    if bot_spans:
        scope_spans.append({"scope": {"name": "hivegate.hivebots", "version": service_version}, "spans": bot_spans})

    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        _otlp_attr("service.name", service_name),
                        _otlp_attr("service.version", service_version),
                    ]
                },
                "scopeSpans": scope_spans,
            }
        ],
        "summary": {
            "gateway_spans": len(gw_spans),
            "hivebots_spans": len(bot_spans),
            "total_spans": len(gw_spans) + len(bot_spans),
        },
    }
