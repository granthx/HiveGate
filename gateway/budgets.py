"""Goal-scoped call, depth, cost, tokens, and time-to-live enforcement with semantic loop detection."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .models import GoalBudget
from .semantic import SemanticPingPongDetector


@dataclass
class GoalUsage:
    """Mutable usage tracked for one goal."""

    budget: GoalBudget
    created_at: float = field(default_factory=time.monotonic)
    calls: int = 0
    cost: float = 0.0
    tokens: int = 0
    call_depths: dict[str, int] = field(default_factory=dict)
    fingerprints: Counter[str] = field(default_factory=Counter)


class BudgetDenied(Exception):
    """Raised when a goal exceeds one configured limit."""

    def __init__(self, limit: str) -> None:
        self.limit = limit
        super().__init__(limit)


class LoopDetected(Exception):
    """Raised when a goal repeats the same call far too many times or semantic loop is detected."""

    def __init__(self, count_or_reason: int | str) -> None:
        self.count = count_or_reason if isinstance(count_or_reason, int) else 1
        self.reason = count_or_reason if isinstance(count_or_reason, str) else "exact_repetition"
        super().__init__(f"loop_detected: {count_or_reason}")


class BudgetManager:
    """Creates goals and reserves usage before forwarding calls."""

    def __init__(self, semantic_detector: SemanticPingPongDetector | None = None) -> None:
        self.goals: dict[str, GoalUsage] = {}
        self.semantic = semantic_detector or SemanticPingPongDetector()

    def create(self, goal_id: str, budget: GoalBudget) -> GoalUsage:
        usage = GoalUsage(budget=budget)
        self.goals[goal_id] = usage
        return usage

    def get(self, goal_id: str) -> GoalUsage | None:
        return self.goals.get(goal_id)

    def reserve(
        self,
        goal_id: str,
        call_id: str,
        depth: int,
        cost: float,
        *,
        tokens: int = 0,
        fingerprint: str | None = None,
        loop_limit: int = 100,
        agent_id: str | None = None,
        tool: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Reserve budget for one call, rejecting the call if a limit is hit."""

        usage = self.goals.get(goal_id)
        if usage is None:
            raise BudgetDenied("unknown_goal")
        if time.monotonic() - usage.created_at > usage.budget.ttl_s:
            raise BudgetDenied("ttl")
        if usage.calls >= usage.budget.max_calls:
            raise BudgetDenied("max_calls")
        if depth > usage.budget.max_depth:
            raise BudgetDenied("max_depth")
        if usage.cost + cost > usage.budget.max_cost:
            raise BudgetDenied("max_cost")
        if fingerprint is not None and usage.fingerprints[fingerprint] >= loop_limit:
            raise LoopDetected(usage.fingerprints[fingerprint])

        # Semantic Ping-Pong Loop Detection (> 0.92 cosine similarity across 3+ turns)
        if agent_id and payload:
            is_semantic_loop, sim, turns = self.semantic.check_and_record(
                goal_id=goal_id,
                agent_id=agent_id,
                tool=tool or "call",
                payload=payload,
            )
            if is_semantic_loop:
                raise LoopDetected("semantic_ping_pong")

        usage.calls += 1
        usage.cost += cost
        usage.tokens += tokens
        usage.call_depths[call_id] = depth
        if fingerprint is not None:
            usage.fingerprints[fingerprint] += 1

    def reset(self) -> None:
        self.goals.clear()
        self.semantic.reset()
