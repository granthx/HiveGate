"""Runtime Incident Trigger Engine: turns live failing gateway traffic or JSONL traces into structured incidents.

Watches every call recorded by GatewayRuntime (or loaded from traces/*.jsonl) and raises
structured `RuntimeIncident` bundles on:
- HTTP 5xx server crashes (`http_5xx`)
- Upstream 429 overload bursts (`overload_429`)
- Lost concurrent writes / 409 state conflicts (`lost_write_409`)
- Latency SLA breaches (`latency_sla_breach`)
- Semantic / exact agent loops (`semantic_loop`)
- Unrecoverable schema violations (`schema_crash`)
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

_DYNAMIC_SEGMENT_RE = re.compile(
    r"^(?:\d+|[0-9a-f]{8}-[0-9a-f-]{27}|[0-9a-f]{16,}|[a-z]+-\d+|[a-z]+_[a-z0-9]{4,})$",
    re.I,
)


def _normalize_incident_path(path: str) -> str:
    """Collapse dynamic path segments (/orders/ord-2/refund -> /orders/{id}/refund) for incident grouping."""
    clean = path.split("?", 1)[0].strip()
    if not clean.startswith("/"):
        clean = "/" + clean
    parts = [p for p in clean.split("/") if p]
    norm_parts = ["{id}" if _DYNAMIC_SEGMENT_RE.match(p) else p for p in parts]
    return "/" + "/".join(norm_parts)


@dataclass
class RuntimeIncident:
    """One grouped production incident extracted from live traffic or a JSONL trace."""

    incident_id: str
    kind: str  # http_5xx | overload_429 | lost_write_409 | latency_sla_breach | semantic_loop | schema_crash
    severity: str  # high | medium | low
    method: str
    path: str
    tool: str
    status_code: int | None
    agent_id: str
    occurrence_count: int
    sample_request_body: dict[str, Any]
    sample_reason: str
    max_latency_ms: float
    trace_id: str | None = None
    trace_slice: list[dict[str, Any]] = field(default_factory=list)
    detected_at: float = field(default_factory=time.time)

    def summary(self) -> str:
        st = f"HTTP {self.status_code}" if self.status_code else self.kind
        return (
            f"[{self.severity.upper()}] {self.kind}: {self.method} {self.path} "
            f"(tool={self.tool}, {st}, {self.occurrence_count}x, agent={self.agent_id})"
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["summary"] = self.summary()
        return d


def _incident_id(kind: str, method: str, path: str, tool: str) -> str:
    norm_path = _normalize_incident_path(path)
    digest = hashlib.sha256(f"{kind}|{method}|{norm_path}|{tool}".encode("utf-8")).hexdigest()[:10]
    return f"inc-{digest}"


class IncidentTriggerEngine:
    """Detects live runtime incidents and extracts structured incident bundles from JSONL traces."""

    def __init__(
        self,
        *,
        p99_latency_threshold_ms: float = 2000.0,
        burst_429_threshold: int = 1,
        max_history: int = 100,
    ) -> None:
        self.p99_latency_threshold_ms = p99_latency_threshold_ms
        self.burst_429_threshold = burst_429_threshold
        self.max_history = max_history
        self._live_incidents: dict[str, RuntimeIncident] = {}

    def classify_record(self, rec: dict[str, Any]) -> tuple[str, str, int | None, str] | None:
        """Return (kind, severity, status_code, reason) if a trace record represents a failure."""
        kind_rec = rec.get("kind")
        if kind_rec == "state_put" and rec.get("decision") == "conflict_409":
            return "lost_write_409", "high", 409, "optimistic_concurrency_conflict_409"
        if kind_rec != "call":
            return None

        upstream = rec.get("upstream") or {}
        up_status = upstream.get("status")
        up_lat = float(upstream.get("latency_ms") or 0.0)
        status = str(rec.get("status") or "")
        reason = str(rec.get("reason") or rec.get("policy_rule") or "")
        decision = str(rec.get("decision") or "")

        if isinstance(up_status, int) and up_status >= 500:
            return "http_5xx", "high", up_status, reason or f"upstream_http_{up_status}"
        if status == "error" and (up_status is None or (isinstance(up_status, int) and up_status >= 500)):
            return "http_5xx", "high", up_status or 500, reason or "upstream_error"
        if up_status == 429 or decision == "upstream_429":
            return "overload_429", "high", 429, reason or "upstream_429_overload"
        if decision == "blocked_loop" or reason in {"loop_detected", "semantic_ping_pong"}:
            return "semantic_loop", "high", 429, reason or "semantic_ping_pong"
        if reason == "schema_validation_failed":
            return "schema_crash", "medium", 422, reason
        if reason == "sla_budget_exceeded" or up_lat >= self.p99_latency_threshold_ms:
            return "latency_sla_breach", "medium", up_status if isinstance(up_status, int) else 504, reason or f"latency_{up_lat:.0f}ms"
        return None

    def observe_record(self, rec: dict[str, Any], *, trace_id: str | None = None) -> RuntimeIncident | None:
        """Inspect one live trace record and update/return the active RuntimeIncident if faulty."""
        classified = self.classify_record(rec)
        if classified is None:
            return None
        inc_kind, severity, status_code, reason = classified
        req = rec.get("request") or {}
        method = str(req.get("method") or "POST").upper()
        tool = str(req.get("tool") or "unknown")
        path = str(req.get("path") or f"/tools/{tool}")
        agent_id = str(rec.get("agent_id") or "unknown")
        body = req.get("body") if isinstance(req.get("body"), dict) else {}
        lat = float((rec.get("upstream") or {}).get("latency_ms") or 0.0)
        iid = _incident_id(inc_kind, method, path, tool)

        existing = self._live_incidents.get(iid)
        if existing is not None:
            existing.occurrence_count += 1
            existing.max_latency_ms = max(existing.max_latency_ms, lat)
            if len(existing.trace_slice) < 30:
                existing.trace_slice.append(rec)
            return existing

        inc = RuntimeIncident(
            incident_id=iid,
            kind=inc_kind,
            severity=severity,
            method=method,
            path=path,
            tool=tool,
            status_code=status_code,
            agent_id=agent_id,
            occurrence_count=1,
            sample_request_body=dict(body),
            sample_reason=reason,
            max_latency_ms=lat,
            trace_id=trace_id,
            trace_slice=[rec],
        )
        self._live_incidents[iid] = inc
        if len(self._live_incidents) > self.max_history:
            oldest_key = next(iter(self._live_incidents))
            self._live_incidents.pop(oldest_key, None)
        return inc

    def extract_incidents(self, records: list[dict[str, Any]]) -> list[RuntimeIncident]:
        """Extract and group all runtime incidents from a recorded JSONL trace."""
        meta = next((r for r in records if r.get("kind") == "meta"), {})
        trace_id = meta.get("trace_id")
        grouped: dict[str, RuntimeIncident] = {}
        goal_creates = [r for r in records if r.get("kind") == "goal_create"]

        for rec in records:
            classified = self.classify_record(rec)
            if classified is None:
                continue
            inc_kind, severity, status_code, reason = classified
            req = rec.get("request") or {}
            method = str(req.get("method") or "POST").upper()
            tool = str(req.get("tool") or "unknown")
            path = str(req.get("path") or f"/tools/{tool}")
            agent_id = str(rec.get("agent_id") or "unknown")
            body = req.get("body") if isinstance(req.get("body"), dict) else {}
            lat = float((rec.get("upstream") or {}).get("latency_ms") or 0.0)
            iid = _incident_id(inc_kind, method, path, tool)

            if iid in grouped:
                inc = grouped[iid]
                inc.occurrence_count += 1
                inc.max_latency_ms = max(inc.max_latency_ms, lat)
                inc.trace_slice.append(rec)
            else:
                base_slice = ([meta] if meta else []) + goal_creates + [rec]
                grouped[iid] = RuntimeIncident(
                    incident_id=iid,
                    kind=inc_kind,
                    severity=severity,
                    method=method,
                    path=path,
                    tool=tool,
                    status_code=status_code,
                    agent_id=agent_id,
                    occurrence_count=1,
                    sample_request_body=dict(body),
                    sample_reason=reason,
                    max_latency_ms=lat,
                    trace_id=trace_id,
                    trace_slice=base_slice,
                )

        # Also check trace outcome for lost writes even if no explicit 409 record was emitted
        outcome = next((r for r in reversed(records) if r.get("kind") == "outcome"), None)
        if outcome and int(outcome.get("lost_writes") or 0) > 0:
            write_calls = [
                r for r in records
                if r.get("kind") == "call" and str((r.get("request") or {}).get("tool") or "") in {"write", "guarded_write"}
            ]
            sample = write_calls[0] if write_calls else {}
            req = sample.get("request") or {}
            path = str(req.get("path") or "/tools/write")
            tool = str(req.get("tool") or "write")
            iid = _incident_id("lost_write_409", "POST", path, tool)
            if iid not in grouped:
                grouped[iid] = RuntimeIncident(
                    incident_id=iid,
                    kind="lost_write_409",
                    severity="high",
                    method="POST",
                    path=path,
                    tool=tool,
                    status_code=409,
                    agent_id=str(sample.get("agent_id") or "writer-swarm"),
                    occurrence_count=int(outcome.get("lost_writes") or 1),
                    sample_request_body=dict(req.get("body") or {}),
                    sample_reason=f"lost_writes={outcome.get('lost_writes')}",
                    max_latency_ms=float(outcome.get("p99_latency_ms") or 0.0),
                    trace_id=trace_id,
                    trace_slice=([meta] if meta else []) + goal_creates + write_calls,
                )

        sev_rank = {"high": 0, "medium": 1, "low": 2}
        return sorted(
            grouped.values(),
            key=lambda i: (sev_rank.get(i.severity, 9), -i.occurrence_count, i.path),
        )

    def list_live(self) -> list[dict[str, Any]]:
        return [inc.to_dict() for inc in self._live_incidents.values()]

    def reset(self) -> None:
        self._live_incidents.clear()
