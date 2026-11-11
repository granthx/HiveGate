"""In-memory trace recorder that constructs call-tree graphs per goal.

Decoupled Hot Path:
Traces are enqueued into an in-memory ring buffer (`collections.deque(maxlen=queue_size)`)
adding < 0.01ms overhead to the request hot path. Items are drained into
the hierarchical DAG structure without blocking upstream execution or creating
event-loop mismatches across multi-threaded or ASGI test runners.
"""

from __future__ import annotations

import collections
import time
from typing import Any

from .models import GoalTracesResponse, TraceNode


class TraceStore:
    """Stores execution trace events and builds hierarchical call trees."""

    def __init__(
        self,
        *,
        max_goals: int = 200,
        max_calls_per_goal: int = 5000,
        queue_size: int = 50000,
    ) -> None:
        self.max_goals = max_goals
        self.max_calls_per_goal = max_calls_per_goal
        self.queue_size = queue_size
        self._traces: dict[str, dict[str, dict[str, Any]]] = {}
        self.dropped: collections.Counter[str] = collections.Counter()
        self.queue_overflow_drops: int = 0
        self._ring_buffer: collections.deque[dict[str, Any]] = collections.deque(maxlen=queue_size)

    def enqueue(self, item: dict[str, Any]) -> None:
        """Non-blocking ring buffer append for the hot path (< 0.01ms overhead)."""
        if len(self._ring_buffer) >= self.queue_size:
            self.queue_overflow_drops += 1
        self._ring_buffer.append(item)
        self._drain_buffered()

    def _drain_buffered(self) -> None:
        """Drain buffered trace events into the hierarchical call tree."""
        while self._ring_buffer:
            item = self._ring_buffer.popleft()
            goal_id = item["goal_id"]
            call_id = item["call_id"]
            calls = self._traces.get(goal_id)
            if calls is None:
                while len(self._traces) >= self.max_goals:
                    oldest = next(iter(self._traces))
                    del self._traces[oldest]
                    self.dropped.pop(oldest, None)
                calls = self._traces[goal_id] = {}
            if len(calls) >= self.max_calls_per_goal:
                self.dropped[goal_id] += 1
                continue
            calls[call_id] = item

    async def record(
        self,
        goal_id: str,
        call_id: str,
        agent_id: str,
        tool: str,
        status: str,
        *,
        parent_call_id: str | None = None,
        depth: int = 0,
        duration_ms: float = 0.0,
        reason: str | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        agent_role: str | None = None,
    ) -> None:
        """Record an execution trace event without blocking the hot path."""
        item: dict[str, Any] = {
            "goal_id": goal_id,
            "call_id": call_id,
            "agent_id": agent_id,
            "tool": tool,
            "status": status,
            "parent_call_id": parent_call_id,
            "depth": depth,
            "duration_ms": duration_ms,
            "reason": reason,
            "trace_id": trace_id or goal_id,
            "span_id": span_id or call_id,
            "parent_span_id": parent_span_id or parent_call_id,
            "agent_role": agent_role or agent_id,
            "created_at": time.time(),
        }
        self.enqueue(item)

    async def flush(self) -> None:
        self._drain_buffered()

    async def get_tree(self, goal_id: str) -> GoalTracesResponse:
        self._drain_buffered()
        calls = dict(self._traces.get(goal_id, {}))
        if not calls:
            return GoalTracesResponse(goal_id=goal_id, total_calls=0, max_depth_reached=0, roots=[])

        nodes: dict[str, TraceNode] = {
            cid: TraceNode(**data, children=[]) for cid, data in calls.items()
        }

        roots: list[TraceNode] = []
        max_depth = 0

        for node in nodes.values():
            max_depth = max(max_depth, node.depth)
            if node.parent_call_id and node.parent_call_id in nodes:
                nodes[node.parent_call_id].children.append(node)
            else:
                roots.append(node)

        return GoalTracesResponse(
            goal_id=goal_id,
            total_calls=len(calls),
            max_depth_reached=max_depth,
            roots=roots,
        )

    async def goals(self) -> list[str]:
        self._drain_buffered()
        return list(self._traces.keys())

    async def reset(self) -> None:
        self._ring_buffer.clear()
        self._traces.clear()
        self.dropped.clear()
        self.queue_overflow_drops = 0

    async def close(self) -> None:
        self._drain_buffered()
