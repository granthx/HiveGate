"""Shared data models for the HiveBots fix swarm."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}

# OpenClaw-inspired two-tier agent identity registry:
#   - System agent_id (kebab-case, workspace-safe): e.g. `buzz-scout`, `wax-smith`, `hive-claw`
#   - Subagent session key: `agent:<agent_id>:subagent:<index>`
#   - Persona display name + emoji + soul (one-line character bio)
SWARM_PERSONAS: dict[str, dict[str, str]] = {
    "orchestrator": {
        "agent_id": "queengate",
        "name": "QueenGate",
        "emoji": "[QG]",
        "badge": "QueenGate (queengate)",
        "soul": "Swarm coordinator that enforces hard budgets and dispatches isolated subagents.",
    },
    "scout": {
        "agent_id": "buzz-scout",
        "name": "BuzzScout",
        "emoji": "[BS]",
        "badge": "BuzzScout (buzz-scout)",
        "soul": "Fast parallel AST scout that sniffs out 15 security, timeout, async & loop bugs.",
    },
    "model-scout": {
        "agent_id": "hive-eye",
        "name": "HiveEye",
        "emoji": "[HE]",
        "badge": "HiveEye (hive-eye)",
        "soul": "Deep LLM backend inspector that traces subtle logic, race, and auth flaws.",
    },
    "planner": {
        "agent_id": "comb-mind",
        "name": "CombMind",
        "emoji": "[CM]",
        "badge": "CombMind (comb-mind)",
        "soul": "Strategist that ranks severity, scores risk, and assigns deterministic vs LLM fixes.",
    },
    "patcher": {
        "agent_id": "wax-smith",
        "name": "WaxSmith",
        "emoji": "[WS]",
        "badge": "WaxSmith (wax-smith)",
        "soul": "Precision code artisan that drafts byte-exact and LLM patches inside the shadow hive.",
    },
    "verifier": {
        "agent_id": "sting-guard",
        "name": "StingGuard",
        "emoji": "[SG]",
        "badge": "StingGuard (sting-guard)",
        "soul": "Zero-trust verifier that rejects broken syntax, regressions, or oversized diffs.",
    },
    "test-gate": {
        "agent_id": "comb-gate",
        "name": "CombGate",
        "emoji": "[CG]",
        "badge": "CombGate (comb-gate)",
        "soul": "Isolated test-runner that executes your pytest suite on throwaway copies.",
    },
    "coding-agent": {
        "agent_id": "hive-claw",
        "name": "HiveClaw",
        "emoji": "[HC]",
        "badge": "HiveClaw (hive-claw)",
        "soul": "Interactive AI coding partner for human-in-the-loop shadow edits, file creation & approval.",
    },
}


def subagent_session_id(role: str, index: int | str = "main") -> str:
    """Build an OpenClaw-style subagent session identifier: `agent:<agent_id>:subagent:<index>`."""
    agent_id = SWARM_PERSONAS.get(role, {}).get("agent_id", role)
    if index == "main":
        return f"agent:{agent_id}:main"
    if isinstance(index, int):
        return f"agent:{agent_id}:subagent:{index:03d}"
    return f"agent:{agent_id}:subagent:{index}"


def persona_label(role: str, bot_id: str | None = None) -> str:
    """Return a clean OpenClaw-style display label like `BuzzScout (agent:buzz-scout:subagent:000)`."""
    info = SWARM_PERSONAS.get(role)
    if not info:
        return bot_id or role
    if bot_id:
        return f"{info['name']} ({bot_id})"
    return info["badge"]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class Finding:
    """One problem a scout bot found. ``evidence`` never contains a raw secret."""

    detector: str
    severity: str
    file: str
    line: int
    title: str
    evidence: str
    fixable: bool
    meta: dict[str, Any] = field(default_factory=dict)
    id: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            key = f"{self.detector}|{self.file}|{self.line}|{self.evidence}"
            self.id = "f-" + hashlib.sha256(key.encode()).hexdigest()[:10]

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "detector": self.detector,
            "severity": self.severity,
            "file": self.file,
            "line": self.line,
            "title": self.title,
            "evidence": self.evidence,
            "fixable": self.fixable,
        }


@dataclass
class PatchResult:
    """What a patcher bot produced for one file (still only inside the sandbox)."""

    file: str
    new_data: bytes
    applied: list[str] = field(default_factory=list)       # finding ids fixed
    llm_applied: list[str] = field(default_factory=list)   # subset fixed via LLM
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (finding id, reason)
    env_vars: set[str] = field(default_factory=set)


@dataclass
class Verdict:
    file: str
    ok: bool
    reason: str = ""
    checks: dict[str, Any] = field(default_factory=dict)


@dataclass
class SwarmBudget:
    """Hard limits so a swarm run can never run away."""

    max_files: int = 5000
    max_concurrency: int = 8
    max_llm_calls: int = 20
    max_changed_lines_per_file: int = 400
    max_file_bytes: int = 1_000_000
    wall_seconds: float = 600.0
    test_timeout: float = 300.0


class Trace:
    """Append-only event log of everything every bot did (written to events.jsonl)."""

    def __init__(self, on_event: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.events: list[dict[str, Any]] = []
        self.bots: dict[str, set[str]] = {}
        self._t0 = time.monotonic()
        self._on_event = on_event

    def emit(self, role: str, bot: str, action: str, **detail: Any) -> None:
        self.bots.setdefault(role, set()).add(bot)
        event = {
            "t_ms": round((time.monotonic() - self._t0) * 1000, 1),
            "role": role,
            "bot": bot,
            "action": action,
            **detail,
        }
        self.events.append(event)
        if self._on_event:
            self._on_event(event)

    def bot_counts(self) -> dict[str, int]:
        return {role: len(ids) for role, ids in sorted(self.bots.items())}
