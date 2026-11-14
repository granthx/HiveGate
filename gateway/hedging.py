"""Speculative Parallel Execution (Hedging) Engine.

Cuts tail latency (P90/P99 spikes) across multi-agent handoffs:
1. Dispatches primary request to the selected upstream/model.
2. If primary response is not received within hedging delay (dynamic P90 timeout,
   e.g. 100ms - 200ms), fires a parallel hedged request to an alternate fast upstream
   or replica.
3. Streams back whichever responds with a valid output first and aborts the slower one.
"""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, TypeVar

T = TypeVar("T")


class SpeculativeHedger:
    """Executes speculative parallel requests to cut tail latency spikes."""

    def __init__(self, default_delay_ms: float = 100.0) -> None:
        self.default_delay_ms = default_delay_ms

    async def execute(
        self,
        primary_fn: Callable[[], Awaitable[T]],
        secondary_fn: Callable[[], Awaitable[T]] | None = None,
        delay_ms: float | None = None,
    ) -> tuple[T, bool]:
        """Execute request with speculative hedging.

        Returns: (result, was_hedged_won)
        """
        hedge_delay = (delay_ms if delay_ms is not None else self.default_delay_ms) / 1000.0

        if secondary_fn is None:
            # No secondary available, run primary directly
            res = await primary_fn()
            return res, False

        primary_task = asyncio.create_task(primary_fn())

        try:
            # Wait for primary up to hedge_delay
            done, _ = await asyncio.wait({primary_task}, timeout=hedge_delay)
            if primary_task in done:
                res = primary_task.result()
                return res, False
        except Exception:
            # If primary raised an exception immediately, fall back to secondary
            secondary_task = asyncio.create_task(secondary_fn())
            res = await secondary_task
            return res, True

        # Primary exceeded timeout: fire speculative secondary request
        secondary_task = asyncio.create_task(secondary_fn())

        pending = {primary_task, secondary_task}
        first_error: Exception | None = None

        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for finished in done:
                try:
                    result = finished.result()
                    # Winner found! Cancel remaining tasks
                    for task in pending:
                        task.cancel()
                    # Return result and whether secondary won
                    was_secondary = (finished is secondary_task)
                    return result, was_secondary
                except Exception as exc:
                    first_error = exc

        if first_error is not None:
            raise first_error
        raise RuntimeError("All speculative execution branches failed")

