"""Autonomous SLO Rollback Watchdog (`gateway/watchdog.py`).

Monitors 4 hard production SLO invariants after `hivegate apply <proposal_id>`:
1. `5xx_error_rate == 0%`
2. `lost_writes == 0`
3. `p99_latency <= baseline_p99 * 1.25`
4. `429_overload_errors == 0`

If ANY invariant breaches for `consecutive_breach_limit` (default: 2) consecutive windows,
QueenGate automatically:
- Triggers `ProposalStore(project_root).rollback(proposal_id)`
- Halts any active Canary rollout on the target (`canary.halt(...)`)
- Keeps the Layer 1 Edge Shield active so production experiences 0 dropped user writes!
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class WatchdogDeployment:
    """One post-apply deployment monitored by the Autonomous SLO Watchdog."""

    deployment_id: str
    proposal_id: str
    project_root: str
    target_id: str | None = None
    shield_id: str | None = None
    baseline_p99_ms: float = 100.0
    max_p99_multiplier: float = 1.25
    consecutive_breach_limit: int = 2
    status: str = "monitoring"  # monitoring | healthy | rolled_back | rollback_failed
    consecutive_breaches: int = 0
    windows_checked: int = 0
    breach_history: list[dict[str, Any]] = field(default_factory=list)
    rollback_reason: str | None = None
    rolled_back_at: float | None = None
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SLORollbackWatchdog:
    """Evaluates live SLO windows and automatically rolls back regressing patches."""

    def __init__(self, runtime: Any | None = None) -> None:
        self.runtime = runtime
        self._deployments: dict[str, WatchdogDeployment] = {}

    def register(
        self,
        proposal_id: str,
        project_root: str | Path,
        *,
        target_id: str | None = None,
        shield_id: str | None = None,
        baseline_p99_ms: float = 100.0,
        consecutive_breach_limit: int = 2,
    ) -> WatchdogDeployment:
        dep_id = f"wd-{proposal_id}"
        dep = WatchdogDeployment(
            deployment_id=dep_id,
            proposal_id=proposal_id,
            project_root=str(Path(project_root).resolve()),
            target_id=target_id,
            shield_id=shield_id,
            baseline_p99_ms=max(1.0, float(baseline_p99_ms)),
            consecutive_breach_limit=max(1, int(consecutive_breach_limit)),
        )
        self._deployments[dep_id] = dep
        return dep

    def evaluate_window(
        self,
        deployment_id: str,
        *,
        errors_5xx: int = 0,
        lost_writes: int = 0,
        p99_latency_ms: float = 0.0,
        errors_429: int = 0,
    ) -> dict[str, Any]:
        """Evaluate one live SLO telemetry window and trigger auto-rollback on 2 consecutive breaches."""
        dep = self._deployments.get(deployment_id)
        if dep is None:
            raise KeyError(f"Unknown deployment_id: {deployment_id}")
        if dep.status == "rolled_back":
            return {"status": "rolled_back", "triggered_rollback": False, "deployment": dep.to_dict()}

        dep.windows_checked += 1
        violations: list[str] = []
        if int(errors_5xx) > 0:
            violations.append(f"5xx_errors={errors_5xx} (limit=0)")
        if int(lost_writes) > 0:
            violations.append(f"lost_writes={lost_writes} (limit=0)")
        if int(errors_429) > 0:
            violations.append(f"429_overload={errors_429} (limit=0)")
        p99_ceiling = round(dep.baseline_p99_ms * dep.max_p99_multiplier, 2)
        if float(p99_latency_ms) > p99_ceiling:
            violations.append(f"p99_latency={p99_latency_ms:.1f}ms > ceiling={p99_ceiling:.1f}ms")

        if not violations:
            dep.consecutive_breaches = 0
            dep.status = "monitoring"
            return {
                "status": "healthy_window",
                "breached": False,
                "triggered_rollback": False,
                "violations": [],
                "deployment": dep.to_dict(),
            }

        dep.consecutive_breaches += 1
        dep.breach_history.append(
            {
                "window": dep.windows_checked,
                "violations": violations,
                "at": time.time(),
            }
        )

        triggered_rollback = False
        rollback_error: str | None = None
        if dep.consecutive_breaches >= dep.consecutive_breach_limit:
            triggered_rollback = True
            dep.rollback_reason = "; ".join(violations)
            try:
                from hivebots.proposals import ProposalStore

                st = ProposalStore(Path(dep.project_root))
                st.rollback(dep.proposal_id)
                dep.status = "rolled_back"
                dep.rolled_back_at = time.time()
            except Exception as exc:
                dep.status = "rollback_failed"
                rollback_error = str(exc)

            # Halt canary traffic cleanly while leaving Layer 1 Edge Shield active!
            if self.runtime is not None and dep.target_id and hasattr(self.runtime, "canary"):
                self.runtime.canary.halt(dep.target_id)

        return {
            "status": dep.status,
            "breached": True,
            "consecutive_breaches": dep.consecutive_breaches,
            "triggered_rollback": triggered_rollback,
            "rollback_error": rollback_error,
            "edge_shield_retained": dep.shield_id,
            "violations": violations,
            "deployment": dep.to_dict(),
        }

    def list_deployments(self) -> list[dict[str, Any]]:
        return [d.to_dict() for d in self._deployments.values()]

    def reset(self) -> None:
        self._deployments.clear()
