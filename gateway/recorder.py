"""Trace recording: every call through the gateway becomes one JSON Lines record.

A recording is one *run*. While it is active the gateway appends a record for
each tool call, goal creation, lock operation, state operation and approval.
Each record keeps the gateway's *decision* (admitted, queued, deduped,
cache_hit, blocked_policy, needs_approval, ...), not just the HTTP result, and
the full request body plus a hash of it, so the run can be replayed later.

File layout (one file per run, ``<trace_dir>/<trace_id>.jsonl``):

* line 1: ``{"kind": "meta", ...}`` - the policy document and settings in force
* lines 2..n: one record per operation, ordered by ``seq``
* last line (optional): ``{"kind": "outcome", ...}`` - measured end-of-run
  numbers supplied by whoever drove the run (for example the backend's final
  record values, which are needed to count lost writes)

Records are kept in memory while recording (appending to a list is cheap on
the hot path) and written to disk when the run stops.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_TRACE_DIR = Path(__file__).resolve().parent.parent / "traces"
MAX_KEPT_RUNS = 20

# Decisions that mean "the request was let through to (or answered on behalf
# of) the upstream". Everything else is the gateway saying no or not yet.
ALLOWED_DECISIONS = {"admitted", "queued", "deduped", "cache_hit"}
QUEUED_THRESHOLD_MS = 5.0


def body_hash(body: Any) -> str:
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()[:16]


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def classify_call(
    status: str,
    reason: str | None,
    limit: str | None,
    *,
    dedup_mode: str | None = None,
    wait_ms: float = 0.0,
) -> str:
    """Map a gateway call outcome onto one trace decision label."""

    if status == "ok":
        if dedup_mode == "cache":
            return "cache_hit"
        if dedup_mode == "inflight":
            return "deduped"
        if wait_ms >= QUEUED_THRESHOLD_MS:
            return "queued"
        return "admitted"
    if status == "pending_approval":
        return "needs_approval"
    if status == "throttled":
        return "throttled"
    if status == "budget_exceeded":
        return "blocked_depth" if (limit or reason) == "max_depth" else "blocked_budget"
    if status == "denied":
        if reason == "loop_detected":
            return "blocked_loop"
        if reason == "schema_validation_failed":
            return "blocked_schema"
        if reason == "unknown_parent":
            return "blocked_invalid_parent"
        if reason in {"hallucination_detected", "sla_budget_exceeded"}:
            return f"blocked_{limit or reason}"
        return "blocked_policy"
    return "upstream_error"


class TraceRecorder:
    """Collects one run's records and persists them as JSON Lines."""

    def __init__(self, trace_dir: str | Path | None = None) -> None:
        self.trace_dir = Path(trace_dir or os.getenv("HIVEGATE_TRACE_DIR") or DEFAULT_TRACE_DIR)
        self.trace_id: str | None = None
        self._records: list[dict[str, Any]] = []
        self._seq = 0
        self._t0 = 0.0
        # Finished runs kept in memory so "Download trace" works even where
        # the filesystem is read-only (serverless deploys).
        self._finished: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
        self._paths: dict[str, str] = {}

    @property
    def active(self) -> bool:
        return self.trace_id is not None

    def start(self, trace_id: str | None = None, meta: dict[str, Any] | None = None) -> str:
        """Begin a new run. Any run already in progress is stopped first."""

        if self.active:
            self.stop()
        self.trace_id = trace_id or f"run-{datetime.now(timezone.utc):%Y-%m-%d}-{uuid.uuid4().hex[:6]}"
        self._records = []
        self._seq = 0
        self._t0 = time.perf_counter()
        self._records.append(
            {
                "kind": "meta",
                "trace_id": self.trace_id,
                "ts": _iso_now(),
                "format": "hivegate-trace/1",
                **(meta or {}),
            }
        )
        return self.trace_id

    def record(self, kind: str, **fields: Any) -> dict[str, Any] | None:
        """Append one record to the active run (no-op when not recording)."""

        if not self.active:
            return None
        self._seq += 1
        rec: dict[str, Any] = {
            "trace_id": self.trace_id,
            "seq": self._seq,
            "ts": _iso_now(),
            "t_ms": round((time.perf_counter() - self._t0) * 1000, 3),
            "kind": kind,
        }
        rec.update({k: v for k, v in fields.items() if v is not None})
        self._records.append(rec)
        return rec

    def stop(self, outcome: dict[str, Any] | None = None) -> dict[str, Any]:
        """Finish the run, write it to disk, and return where it went."""

        if not self.active:
            return {"trace_id": None, "records": 0, "path": None}
        trace_id = self.trace_id
        assert trace_id is not None
        if outcome:
            self._records.append({"kind": "outcome", "trace_id": trace_id, "ts": _iso_now(), **outcome})
        records = self._records
        self._finished[trace_id] = records
        while len(self._finished) > MAX_KEPT_RUNS:
            old, _ = self._finished.popitem(last=False)
            self._paths.pop(old, None)
        path = self._write(trace_id, records)
        self.trace_id = None
        self._records = []
        return {"trace_id": trace_id, "records": len(records), "path": path}

    def annotate_outcome(self, trace_id: str, outcome: dict[str, Any]) -> None:
        """Attach an outcome line to an already-stopped run and rewrite its file."""

        records = self._finished.get(trace_id)
        if records is None:
            return
        records[:] = [r for r in records if r.get("kind") != "outcome"]
        records.append({"kind": "outcome", "trace_id": trace_id, "ts": _iso_now(), **outcome})
        self._write(trace_id, records)

    def _write(self, trace_id: str, records: list[dict[str, Any]]) -> str | None:
        try:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            path = self.trace_dir / f"{trace_id}.jsonl"
            path.write_text(to_jsonl(records), encoding="utf-8")
            self._paths[trace_id] = str(path)
            return str(path)
        except OSError:
            return None

    def records(self, trace_id: str | None = None) -> list[dict[str, Any]] | None:
        """Records of a finished run (or the live one when ``trace_id`` is None)."""

        if trace_id is None or trace_id == self.trace_id:
            return list(self._records) if self.active else None
        if trace_id in self._finished:
            return list(self._finished[trace_id])
        path = self.trace_dir / f"{trace_id}.jsonl"
        if path.exists():
            return load_jsonl(path)
        return None

    def list_runs(self) -> list[dict[str, Any]]:
        runs: dict[str, dict[str, Any]] = {}
        if self.trace_dir.exists():
            for path in sorted(self.trace_dir.glob("*.jsonl")):
                runs[path.stem] = {"trace_id": path.stem, "path": str(path), "records": None}
        for trace_id, recs in self._finished.items():
            runs[trace_id] = {"trace_id": trace_id, "path": self._paths.get(trace_id), "records": len(recs)}
        return list(runs.values())


def to_jsonl(records: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, separators=(",", ":"), default=str) + "\n" for r in records)


def load_jsonl(path_or_text: str | Path) -> list[dict[str, Any]]:
    """Load a trace from a file path or from raw JSON Lines text."""

    text: str
    if isinstance(path_or_text, Path) or ("\n" not in str(path_or_text) and Path(str(path_or_text)).exists()):
        text = Path(path_or_text).read_text(encoding="utf-8")
    else:
        text = str(path_or_text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]
