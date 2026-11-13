"""Dynamic End-to-End SLA Latency Budgeting & Adaptive Model Downgrading.

Tracks remaining workflow time budget across multi-agent hops:
    T_remaining = T_budget - sum_{i=1}^k (T_inference,i + T_network,i)

Enforces:
1. Hard SLA deadline cutoffs: rejects calls with status "denied" / "sla_budget_exceeded"
   if T_remaining <= 0.
2. Adaptive Model Downgrading: If T_remaining < threshold (e.g. < 800ms), dynamically
   reroutes heavy reasoning models (gpt-4o, claude-3-5-sonnet) to ultra-fast inference
   tiers (Groq, Cerebras, Flash) to meet the end-to-end SLA.
3. Injects X-Trace-Budget-Remaining-Ms and X-Adaptive-Downgrade response headers.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

DEFAULT_FAST_MODEL = os.getenv("HIVEGATE_FAST_MODEL", "qwen/qwen3.8-27b")


@dataclass
class TraceBudgetState:
    """Active SLA budget for a multi-agent trace."""

    trace_id: str
    budget_ms: float
    start_time: float  # time.perf_counter()
    downgrade_threshold_ms: float = 800.0


class TraceBudgetTracker:
    """Manages multi-hop SLA latency budgets with microsecond precision."""

    HEAVY_MODELS = {
        "gpt-4o",
        "gpt-4",
        "gpt-5",
        "gpt-5-pro",
        "gpt-5.2",
        "claude-3-5-sonnet",
        "claude-3-opus",
        "claude-4-sonnet",
        "claude-4-opus",
        "claude-opus-4",
        "claude-opus-5",
        "opus-5.5",
        "fable-5.2",
        "deepseek-r1",
        "o1",
        "o3",
        "o3-mini",
        "gemini-1.5-pro",
        "gemini-2.5-pro",
        "gemini-3-pro",
    }

    HEAVY_MODEL_PREFIXES = (
        "gpt-5",
        "claude-4",
        "claude-opus",
        "opus-",
        "fable-",
        "o1-",
        "o3-",
        "gemini-2.5-pro",
        "gemini-3",
        "deepseek-r1",
    )

    def __init__(
        self,
        default_downgrade_threshold_ms: float = 800.0,
        default_fast_model: str | None = None,
    ) -> None:
        self.default_downgrade_threshold_ms = default_downgrade_threshold_ms
        self.default_fast_model = default_fast_model or DEFAULT_FAST_MODEL
        self._traces: dict[str, TraceBudgetState] = {}

    @classmethod
    def is_heavy_model(cls, model_name: str) -> bool:
        lowered = model_name.strip().lower()
        return lowered in cls.HEAVY_MODELS or any(lowered.startswith(p) for p in cls.HEAVY_MODEL_PREFIXES)

    def register_trace(
        self,
        trace_id: str,
        budget_ms: float,
        downgrade_threshold_ms: float | None = None,
    ) -> TraceBudgetState:
        """Register or refresh an SLA budget for a trace."""
        threshold = (
            downgrade_threshold_ms
            if downgrade_threshold_ms is not None
            else self.default_downgrade_threshold_ms
        )
        state = TraceBudgetState(
            trace_id=trace_id,
            budget_ms=budget_ms,
            start_time=time.perf_counter(),
            downgrade_threshold_ms=threshold,
        )
        self._traces[trace_id] = state
        return state

    def get_remaining_ms(self, trace_id: str) -> float | None:
        """Calculate remaining time budget in milliseconds."""
        state = self._traces.get(trace_id)
        if not state:
            return None
        elapsed_ms = (time.perf_counter() - state.start_time) * 1000.0
        remaining_ms = state.budget_ms - elapsed_ms
        return max(0.0, remaining_ms)

    def check_and_evaluate(
        self,
        trace_id: str,
        budget_ms_hint: float | None = None,
        downgrade_threshold_ms: float | None = None,
    ) -> tuple[bool, float, bool]:
        """Evaluate SLA budget status for the incoming call.

        Returns: (is_exceeded, remaining_ms, should_downgrade)
        """
        state = self._traces.get(trace_id)
        if not state:
            if budget_ms_hint is not None and budget_ms_hint > 0:
                state = self.register_trace(trace_id, budget_ms_hint, downgrade_threshold_ms)
            else:
                return False, float("inf"), False

        elapsed_ms = (time.perf_counter() - state.start_time) * 1000.0
        remaining_ms = state.budget_ms - elapsed_ms

        if remaining_ms <= 0.0:
            return True, 0.0, False

        should_downgrade = remaining_ms < state.downgrade_threshold_ms
        return False, round(remaining_ms, 2), should_downgrade

    def adapt_downgrade(
        self,
        payload: dict[str, Any],
        fast_model: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Adaptively downgrade heavy reasoning model to fast inference tier."""
        if not isinstance(payload, dict):
            return payload, False

        target_fast = fast_model or self.default_fast_model
        model_val = payload.get("model")
        if isinstance(model_val, str) and self.is_heavy_model(model_val):
            downgraded = dict(payload)
            downgraded["model"] = target_fast
            downgraded["_original_model"] = model_val
            downgraded["_downgraded_by_gateway"] = True
            return downgraded, True

        return payload, False

    def clear(self) -> None:
        self._traces.clear()

