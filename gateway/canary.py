"""Canary Traffic Splitter (10% -> 25% -> 50% -> 100%) & Zero-Risk Dark-Mirror Engine.

Enables progressive zero-failure delivery for Company X:
1. Dark-Mirror Mode: Duplicates live read (GET/HEAD) traffic to a patched shadow/canary
   target in the background and diffs HTTP status, JSON schema, and latency against
   production without ever affecting live user responses.
2. Progressive Canary Rollout: Shifts traffic deterministically across progressive stages
   (10% -> 25% -> 50% -> 100%) with instant `promote()` and `halt()` controls.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable

CANARY_STAGES: tuple[int, ...] = (0, 10, 25, 50, 100)


@dataclass
class CanaryConfig:
    """Active canary or dark-mirror routing configuration for one primary target."""

    primary_target_id: str
    canary_target_id: str
    mode: str = "dark_mirror"  # dark_mirror | split | off
    weight_pct: int = 0  # 0..100 for split mode
    proposal_id: str | None = None
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CanaryMetrics:
    """Live primary vs. canary/dark-mirror telemetry."""

    primary_requests: int = 0
    primary_5xx: int = 0
    primary_429: int = 0
    canary_requests: int = 0
    canary_5xx: int = 0
    canary_429: int = 0
    mirror_comparisons: int = 0
    mirror_mismatches: int = 0
    primary_latencies_ms: list[float] = field(default_factory=list)
    canary_latencies_ms: list[float] = field(default_factory=list)
    recent_diffs: list[dict[str, Any]] = field(default_factory=list)

    @staticmethod
    def _p99(vals: list[float]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        return round(s[min(len(s) - 1, int(len(s) * 0.99))], 2)

    def snapshot(self) -> dict[str, Any]:
        return {
            "primary_requests": self.primary_requests,
            "primary_5xx": self.primary_5xx,
            "primary_429": self.primary_429,
            "primary_p99_ms": self._p99(self.primary_latencies_ms),
            "canary_requests": self.canary_requests,
            "canary_5xx": self.canary_5xx,
            "canary_429": self.canary_429,
            "canary_p99_ms": self._p99(self.canary_latencies_ms),
            "mirror_comparisons": self.mirror_comparisons,
            "mirror_mismatches": self.mirror_mismatches,
            "recent_diffs": list(self.recent_diffs[-10:]),
        }


def _json_keys_signature(body: bytes) -> list[str] | None:
    try:
        parsed = json.loads(body.decode("utf-8"))
        if isinstance(parsed, dict):
            return sorted(parsed.keys())
    except Exception:
        pass
    return None


class CanaryRouter:
    """Manages progressive canary splits and zero-risk dark-mirror comparisons per target."""

    def __init__(self) -> None:
        self._configs: dict[str, CanaryConfig] = {}
        self._metrics: dict[str, CanaryMetrics] = {}
        self._counters: dict[str, int] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def configure(
        self,
        primary_target_id: str,
        canary_target_id: str,
        *,
        mode: str = "dark_mirror",
        weight_pct: int = 10,
        proposal_id: str | None = None,
    ) -> CanaryConfig:
        mode_clean = mode.lower().strip()
        if mode_clean not in {"dark_mirror", "split", "off"}:
            raise ValueError(f"invalid canary mode: {mode}")
        clamped = max(0, min(100, int(weight_pct))) if mode_clean == "split" else 0
        cfg = CanaryConfig(
            primary_target_id=primary_target_id,
            canary_target_id=canary_target_id,
            mode=mode_clean,
            weight_pct=clamped,
            proposal_id=proposal_id,
        )
        self._configs[primary_target_id] = cfg
        self._metrics[primary_target_id] = CanaryMetrics()
        self._counters[primary_target_id] = 0
        return cfg

    def get_config(self, primary_target_id: str) -> CanaryConfig | None:
        return self._configs.get(primary_target_id)

    def choose_target(self, primary_target_id: str) -> tuple[str, bool]:
        """Return (effective_target_id, is_canary) using deterministic stride routing for split mode."""
        cfg = self._configs.get(primary_target_id)
        if cfg is None or cfg.mode != "split" or cfg.weight_pct <= 0:
            return primary_target_id, False
        if cfg.weight_pct >= 100:
            return cfg.canary_target_id, True
        idx = self._counters.get(primary_target_id, 0)
        self._counters[primary_target_id] = idx + 1
        # Deterministic proportional bucket: e.g. weight_pct=25 routes 1 out of every 4 requests
        slot = (idx * cfg.weight_pct) % 100
        if slot < cfg.weight_pct:
            return cfg.canary_target_id, True
        return primary_target_id, False

    def record_result(
        self,
        primary_target_id: str,
        *,
        is_canary: bool,
        status_code: int,
        latency_ms: float,
    ) -> None:
        m = self._metrics.get(primary_target_id)
        if m is None:
            return
        if is_canary:
            m.canary_requests += 1
            if status_code >= 500:
                m.canary_5xx += 1
            elif status_code == 429:
                m.canary_429 += 1
            m.canary_latencies_ms.append(latency_ms)
            if len(m.canary_latencies_ms) > 500:
                m.canary_latencies_ms = m.canary_latencies_ms[-250:]
        else:
            m.primary_requests += 1
            if status_code >= 500:
                m.primary_5xx += 1
            elif status_code == 429:
                m.primary_429 += 1
            m.primary_latencies_ms.append(latency_ms)
            if len(m.primary_latencies_ms) > 500:
                m.primary_latencies_ms = m.primary_latencies_ms[-250:]

    def schedule_dark_mirror(
        self,
        primary_target_id: str,
        *,
        method: str,
        path: str,
        primary_status: int,
        primary_body: bytes,
        primary_latency_ms: float,
        mirror_coro_factory: Callable[[str], Awaitable[tuple[int, bytes, float]]],
    ) -> bool:
        """Duplicate safe read traffic to canary target asynchronously and record diff."""
        cfg = self._configs.get(primary_target_id)
        if cfg is None or cfg.mode != "dark_mirror":
            return False
        if method.upper() not in {"GET", "HEAD"}:
            return False

        async def _run_mirror() -> None:
            m = self._metrics.get(primary_target_id)
            if m is None:
                return
            try:
                c_status, c_body, c_lat = await mirror_coro_factory(cfg.canary_target_id)
            except Exception as exc:
                c_status, c_body, c_lat = 599, str(exc).encode("utf-8"), 0.0
            self.record_result(primary_target_id, is_canary=True, status_code=c_status, latency_ms=c_lat)
            m.mirror_comparisons += 1
            p_sig = _json_keys_signature(primary_body)
            c_sig = _json_keys_signature(c_body)
            status_diff = primary_status != c_status
            schema_diff = p_sig is not None and c_sig is not None and p_sig != c_sig
            if status_diff or schema_diff:
                m.mirror_mismatches += 1
                m.recent_diffs.append(
                    {
                        "path": path,
                        "primary_status": primary_status,
                        "canary_status": c_status,
                        "primary_keys": p_sig,
                        "canary_keys": c_sig,
                        "primary_ms": primary_latency_ms,
                        "canary_ms": c_lat,
                    }
                )

        task = asyncio.create_task(_run_mirror())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return True

    async def flush_mirrors(self) -> None:
        """Await any in-flight dark-mirror comparisons (useful for deterministic verification/shutdown)."""
        if self._bg_tasks:
            await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)

    def promote(self, primary_target_id: str) -> CanaryConfig | None:
        """Advance canary to the next progressive stage: dark_mirror -> 10% -> 25% -> 50% -> 100%."""
        cfg = self._configs.get(primary_target_id)
        if cfg is None:
            return None
        if cfg.mode == "dark_mirror":
            cfg.mode = "split"
            cfg.weight_pct = 10
            return cfg
        for stage in CANARY_STAGES:
            if stage > cfg.weight_pct:
                cfg.mode = "split"
                cfg.weight_pct = stage
                return cfg
        cfg.weight_pct = 100
        return cfg

    def halt(self, primary_target_id: str) -> CanaryConfig | None:
        """Immediately halt canary traffic back to 0% primary-only."""
        cfg = self._configs.get(primary_target_id)
        if cfg is None:
            return None
        cfg.mode = "off"
        cfg.weight_pct = 0
        return cfg

    def status(self, primary_target_id: str | None = None) -> dict[str, Any]:
        if primary_target_id is not None:
            cfg = self._configs.get(primary_target_id)
            m = self._metrics.get(primary_target_id)
            if cfg is None:
                return {"configured": False}
            return {
                "configured": True,
                "config": cfg.to_dict(),
                "metrics": m.snapshot() if m else {},
            }
        return {
            tid: {
                "config": cfg.to_dict(),
                "metrics": self._metrics[tid].snapshot() if tid in self._metrics else {},
            }
            for tid, cfg in self._configs.items()
        }

    def reset(self) -> None:
        self._configs.clear()
        self._metrics.clear()
        self._counters.clear()
