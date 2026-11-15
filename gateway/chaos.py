"""Chaos fault injection layer for testing gateway survival under upstream faults.

Inspired by Netflix's Chaos Monkey / Simian Army. Injects controlled faults
into upstream tool calls on local/owned test backends:
- latency_spike: adds artificial tail latency (e.g. +180ms)
- http_500: returns HTTP 500 Internal Server Error
- malformed_json: returns truncated/invalid JSON payload
- storm_429: returns HTTP 429 Too Many Requests burst
- partial_write: mutates state halfway or fails mid-write without fencing
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from typing import Any

import httpx


FAULT_TYPES = ("latency_spike", "http_500", "malformed_json", "storm_429", "partial_write")


@dataclass
class ChaosConfig:
    """Configuration for fault injection during a run or replay."""

    enabled: bool = False
    fault_rate: float = 0.0  # 0.0 to 1.0 (e.g. 0.10 for 10%, 0.30 for 30%)
    seed: int = 42
    spike_ms: float = 120.0
    allowed_faults: tuple[str, ...] = FAULT_TYPES

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "fault_rate": self.fault_rate,
            "seed": self.seed,
            "spike_ms": self.spike_ms,
            "allowed_faults": list(self.allowed_faults),
        }


@dataclass
class ChaosStats:
    """Counters tracking injected faults and gateway recovery."""

    total_checked: int = 0
    faults_injected: int = 0
    by_type: dict[str, int] = field(default_factory=dict)
    retries_triggered: int = 0
    recovered_calls: int = 0
    unrecovered_failures: int = 0
    corrupted_or_partial_writes: int = 0

    def reset(self) -> None:
        self.total_checked = 0
        self.faults_injected = 0
        self.by_type.clear()
        self.retries_triggered = 0
        self.recovered_calls = 0
        self.unrecovered_failures = 0
        self.corrupted_or_partial_writes = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_checked": self.total_checked,
            "faults_injected": self.faults_injected,
            "by_type": dict(self.by_type),
            "retries_triggered": self.retries_triggered,
            "recovered_calls": self.recovered_calls,
            "unrecovered_failures": self.unrecovered_failures,
            "corrupted_or_partial_writes": self.corrupted_or_partial_writes,
        }


class ChaosInjector:
    """Deterministic-seed fault injector in the upstream forwarding path."""

    def __init__(self, config: ChaosConfig | None = None) -> None:
        self.config = config or ChaosConfig()
        self.stats = ChaosStats()
        self._rng = random.Random(self.config.seed)

    def configure(
        self,
        *,
        enabled: bool = False,
        fault_rate: float = 0.0,
        seed: int = 42,
        spike_ms: float = 120.0,
        allowed_faults: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        self.config = ChaosConfig(
            enabled=enabled and fault_rate > 0.0,
            fault_rate=max(0.0, min(1.0, float(fault_rate))),
            seed=seed,
            spike_ms=spike_ms,
            allowed_faults=tuple(allowed_faults) if allowed_faults else FAULT_TYPES,
        )
        self._rng = random.Random(seed)
        self.stats.reset()

    def reset(self) -> None:
        self._rng = random.Random(self.config.seed)
        self.stats.reset()

    async def maybe_inject(
        self,
        tool: str,
        payload: dict[str, Any],
        attempt: int = 0,
    ) -> httpx.Response | None:
        """Optionally inject a fault before hitting the upstream backend.

        Returns an ``httpx.Response`` if a synthetic error/malformed response is
        injected, or ``None`` if the request should proceed to the real upstream
        (after any injected latency spike).
        """
        if not self.config.enabled or self.config.fault_rate <= 0.0:
            return None

        self.stats.total_checked += 1
        if attempt > 0:
            self.stats.retries_triggered += 1

        if self._rng.random() >= self.config.fault_rate:
            return None

        is_write = tool in {"write", "guarded_write", "delete", "refund"}
        candidates = list(self.config.allowed_faults)
        if not is_write and "partial_write" in candidates:
            candidates.remove("partial_write")
        if not candidates:
            return None

        fault = self._rng.choice(candidates)
        self.stats.faults_injected += 1
        self.stats.by_type[fault] = self.stats.by_type.get(fault, 0) + 1

        req = httpx.Request("POST", f"http://protected/tools/{tool}")

        if fault == "latency_spike":
            await asyncio.sleep(self.config.spike_ms / 1000.0)
            return None

        if fault == "http_500":
            return httpx.Response(
                500,
                json={"status": "error", "reason": "chaos_http_500"},
                request=req,
            )

        if fault == "storm_429":
            return httpx.Response(
                429,
                json={"status": "error", "reason": "chaos_429_storm", "retry_after_ms": 15},
                request=req,
            )

        if fault == "malformed_json":
            return httpx.Response(
                200,
                content=b'{"status": "ok", "corrupted": tru',
                headers={"content-type": "application/json"},
                request=req,
            )

        if fault == "partial_write":
            # For naive writes, partial_write simulates a half-applied or failed write.
            # For guarded_write with fencing token, the gateway rejects/serializes cleanly.
            if tool == "write":
                self.stats.corrupted_or_partial_writes += 1
            return httpx.Response(
                502,
                json={"status": "error", "reason": "chaos_partial_write_aborted"},
                request=req,
            )

        return None
