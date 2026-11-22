"""Atomic Zero-Downtime Hot-Reload Manager for Layer 1 Edge Shields (<50ms).

Allows HiveGate to apply and retire Layer 1 Edge Shields (YAML PolicyEngine rules,
SchemaEnforcer auto-repair rules, and AdaptiveLimiter concurrency ceilings) inline
on live traffic with zero dropped async connections and sub-50ms swap latency—stopping
production failures immediately while Layer 2 permanent code patches await human approval.
"""

from __future__ import annotations

import asyncio
import copy
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EdgeShield:
    """Layer 1 instant edge protection rule paired with a Layer 2 shadow code patch."""

    shield_id: str
    incident_id: str
    kind: str  # schema_repair | admission_cap | policy_rule | loop_breaker
    description: str
    policy_rules: list[dict[str, Any]] = field(default_factory=list)
    write_quotas: dict[str, int] = field(default_factory=dict)
    schema_rules: dict[str, dict[str, Any]] = field(default_factory=dict)
    admission_maximum: int | None = None
    target_path: str | None = None
    target_tool: str | None = None
    verified_zero_regressions: bool = False
    replay_summary: str = ""
    created_at: float = field(default_factory=time.time)
    active: bool = False
    retired_at: float | None = None
    reload_latency_ms: float = 0.0
    yaml_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml(self) -> str:
        doc = {
            "version": 1,
            "kind": "hivegate-edge-shield",
            "shield_id": self.shield_id,
            "incident_id": self.incident_id,
            "shield_type": self.kind,
            "description": self.description,
            "target_path": self.target_path,
            "target_tool": self.target_tool,
            "verified_zero_regressions": self.verified_zero_regressions,
            "replay_summary": self.replay_summary,
            "policy_rules": self.policy_rules,
            "write_quotas": self.write_quotas,
            "schema_rules": self.schema_rules,
            "admission_maximum": self.admission_maximum,
        }
        return yaml.safe_dump(doc, sort_keys=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EdgeShield":
        return cls(
            shield_id=str(data["shield_id"]),
            incident_id=str(data.get("incident_id", "inc-manual")),
            kind=str(data.get("kind") or data.get("shield_type") or "policy_rule"),
            description=str(data.get("description", "")),
            policy_rules=list(data.get("policy_rules") or []),
            write_quotas={str(k): int(v) for k, v in (data.get("write_quotas") or {}).items()},
            schema_rules=dict(data.get("schema_rules") or {}),
            admission_maximum=(int(data["admission_maximum"]) if data.get("admission_maximum") is not None else None),
            target_path=data.get("target_path"),
            target_tool=data.get("target_tool"),
            verified_zero_regressions=bool(data.get("verified_zero_regressions", False)),
            replay_summary=str(data.get("replay_summary", "")),
        )


class HotReloadManager:
    """Atomically applies & retires Edge Shields onto a live GatewayRuntime without dropping connections."""

    def __init__(self, runtime: Any, *, shield_dir: Path | None = None) -> None:
        self.runtime = runtime
        self.shield_dir = shield_dir
        self._lock = asyncio.Lock()
        self._shields: dict[str, EdgeShield] = {}
        self._base_policy_doc: dict[str, Any] | None = None
        self._base_admission_max: int | None = None
        self._shield_owned_schemas: dict[str, list[str]] = {}

    def _snapshot_base_if_needed(self) -> None:
        if self._base_policy_doc is None:
            self._base_policy_doc = copy.deepcopy(self.runtime.policy.to_dict())
        if self._base_admission_max is None:
            self._base_admission_max = int(self.runtime.admission.maximum)

    def _rebuild_runtime_state(self) -> int:
        """Atomically rebuild merged PolicyEngine, SchemaEnforcer, and AdaptiveLimiter from active shields."""
        self._snapshot_base_if_needed()
        base_doc = copy.deepcopy(self._base_policy_doc or {"default": "allow", "rules": [], "write_quotas": {}})
        active_shields = [s for s in self._shields.values() if s.active]

        # 1. Prepend active shield policy rules ahead of base rules so shields intercept first
        shield_rules: list[dict[str, Any]] = []
        merged_quotas: dict[str, int] = dict(base_doc.get("write_quotas") or {})
        min_adm_max = self._base_admission_max or int(self.runtime.admission.maximum)

        for sh in active_shields:
            shield_rules.extend(sh.policy_rules)
            for pat, cap in sh.write_quotas.items():
                merged_quotas[pat] = min(merged_quotas[pat], cap) if pat in merged_quotas else cap
            if sh.admission_maximum is not None and sh.admission_maximum > 0:
                min_adm_max = min(min_adm_max, int(sh.admission_maximum))

        merged_doc = {
            **base_doc,
            "rules": shield_rules + list(base_doc.get("rules") or []),
            "write_quotas": merged_quotas,
        }
        policy_ver = self.runtime.policy.reload_from_dict(merged_doc)

        # 2. Update AdaptiveLimiter ceiling cleanly (never cancels in-flight async tasks)
        self.runtime.admission.maximum = max(1, min_adm_max)
        if self.runtime.admission.limit > self.runtime.admission.maximum:
            self.runtime.admission.limit = self.runtime.admission.maximum

        # 3. Synchronize shield-owned SchemaEnforcer repair rules
        all_owned = {k for keys in self._shield_owned_schemas.values() for k in keys}
        active_schema_keys: set[str] = set()
        for sh in active_shields:
            keys_for_sh: list[str] = []
            for skey, sdoc in sh.schema_rules.items():
                self.runtime.schema_enforcer.register_tool_schema(skey, sdoc)
                keys_for_sh.append(skey)
                active_schema_keys.add(skey)
            self._shield_owned_schemas[sh.shield_id] = keys_for_sh
        for stale_key in all_owned - active_schema_keys:
            self.runtime.schema_enforcer.unregister_tool_schema(stale_key)

        return policy_ver

    async def apply_shield(self, shield: EdgeShield, *, save_dir: Path | None = None) -> dict[str, Any]:
        """Atomically hot-reload a Layer 1 Edge Shield in <50ms without dropping in-flight traffic."""
        async with self._lock:
            t0 = time.perf_counter()
            shield.active = True
            shield.retired_at = None
            self._shields[shield.shield_id] = shield
            policy_ver = self._rebuild_runtime_state()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            shield.reload_latency_ms = elapsed_ms

            out_dir = save_dir or self.shield_dir
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                ypath = out_dir / f"{shield.shield_id}.yaml"
                ypath.write_text(shield.to_yaml(), encoding="utf-8")
                shield.yaml_path = str(ypath)

        await self.runtime.metrics.record(
            "shield_hot_reloaded",
            shield_id=shield.shield_id,
            incident_id=shield.incident_id,
            kind=shield.kind,
            reload_latency_ms=elapsed_ms,
            policy_version=policy_ver,
        )
        if self.runtime.recorder.active:
            self.runtime.recorder.record(
                "shield_apply",
                request={"shield_id": shield.shield_id, "kind": shield.kind, "target_path": shield.target_path},
                decision="shield_active",
                policy_rule=shield.shield_id,
                status="ok",
            )
        return {
            "status": "ok",
            "shield": shield.to_dict(),
            "policy_version": policy_ver,
            "reload_latency_ms": elapsed_ms,
        }

    async def retire_shield(self, shield_id: str) -> dict[str, Any] | None:
        """Atomically retire a Layer 1 Edge Shield after Layer 2 permanent code patch is applied."""
        async with self._lock:
            sh = self._shields.get(shield_id)
            if sh is None:
                return None
            t0 = time.perf_counter()
            sh.active = False
            sh.retired_at = time.time()
            policy_ver = self._rebuild_runtime_state()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        await self.runtime.metrics.record(
            "shield_retired",
            shield_id=shield_id,
            reload_latency_ms=elapsed_ms,
            policy_version=policy_ver,
        )
        return {
            "status": "ok",
            "shield_id": shield_id,
            "active": False,
            "policy_version": policy_ver,
            "reload_latency_ms": elapsed_ms,
        }

    def list_shields(self, *, active_only: bool = False) -> list[dict[str, Any]]:
        items = self._shields.values()
        if active_only:
            items = [s for s in items if s.active]
        return [s.to_dict() for s in items]

    def reset(self) -> None:
        self._shields.clear()
        self._shield_owned_schemas.clear()
        self._base_policy_doc = None
        self._base_admission_max = None
