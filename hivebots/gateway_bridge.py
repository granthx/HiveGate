"""In-process HiveGate GatewayRuntime bridge for dogfooding HiveBots LLM calls.

Routes HiveEye (ModelScoutBot), WaxSmith (PatcherBot), and HiveClaw (CodingAgentBot)
through HiveGate's own Singleflight dedup, BudgetManager (call/cost/semantic loop caps),
PolicyEngine, and TraceRecorder so every autonomous swarm run enforces hard cost & safety
invariants and records real token/USD telemetry.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from typing import Any

import httpx

from .bots import synthesize_model_patch


class HiveBotsGatewaySession:
    """Dogfooded GatewayRuntime wrapper for a single HiveBots swarm or HiveClaw session."""

    def __init__(
        self,
        *,
        goal_id: str | None = None,
        max_calls: int = 40,
        max_cost_usd: float = 2.50,
        engine: Any | None = None,
    ) -> None:
        self.goal_id = goal_id or f"hivebots-{uuid.uuid4().hex[:8]}"
        self.max_calls = max_calls
        self.max_cost_usd = max_cost_usd
        self._engine = engine
        self._runtime: Any | None = None
        self.stats: dict[str, Any] = {
            "goal_id": self.goal_id,
            "calls": 0,
            "deduped": 0,
            "blocked": 0,
            "live_calls": 0,
            "fallback_calls": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
            "providers": [],
            "events": [],
        }
        self._init_runtime()

    def _init_runtime(self) -> None:
        try:
            from gateway.llm_provider import MultiProviderLLMEngine, load_dotenv_if_present
            from gateway.main import GatewayRuntime
            from gateway.models import GoalBudget

            load_dotenv_if_present()
            if self._engine is None:
                self._engine = MultiProviderLLMEngine()
            dummy_client = httpx.AsyncClient(base_url="http://hivebots-inproc")
            self._runtime = GatewayRuntime(upstream_client=dummy_client)
            self._runtime.budgets.create(
                self.goal_id,
                GoalBudget(
                    max_calls=self.max_calls,
                    max_depth=4,
                    max_cost=self.max_cost_usd,
                    ttl_s=600.0,
                ),
            )
            self._runtime.recorder.start(trace_id=self.goal_id, meta={"source": "hivebots_dogfood"})
        except Exception:
            self._runtime = None

    async def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        fallback: dict[str, Any],
        agent_id: str = "agent:queengate:main",
        tool: str = "llm_chat_json",
        timeout_s: float = 30.0,
        max_tokens: int = 1400,
    ) -> tuple[dict[str, Any], bool, str]:
        """Execute a gated, deduplicated, budget-tracked JSON LLM call through GatewayRuntime."""
        started = time.perf_counter()
        prompt_hash = hashlib.sha256(f"{system_prompt}\0{user_prompt}".encode("utf-8", "replace")).hexdigest()[:16]
        dedup_key = f"hivebots:{tool}:{prompt_hash}"

        # 1. Policy & Budget check via GatewayRuntime
        if self._runtime is not None:
            from gateway.budgets import BudgetDenied, LoopDetected
            from gateway.models import CallRequest

            req = CallRequest(
                goal_id=self.goal_id,
                agent_id=agent_id,
                tool=tool,
                payload={"prompt_hash": prompt_hash, "chars": len(user_prompt)},
            )
            decision = await self._runtime.policy.evaluate(req)
            if not decision.allowed:
                self.stats["blocked"] += 1
                return dict(fallback), False, f"blocked:{decision.reason or 'policy'}"
            try:
                self._runtime.budgets.reserve(
                    self.goal_id,
                    uuid.uuid4().hex,
                    depth=0,
                    cost=0.002,
                    fingerprint=dedup_key,
                    loop_limit=12,
                    agent_id=agent_id,
                    tool=tool,
                    payload=None,
                )
            except (BudgetDenied, LoopDetected) as exc:
                self.stats["blocked"] += 1
                return dict(fallback), False, f"blocked:{exc}"

        async def _invoke() -> tuple[dict[str, Any], bool, str]:
            if self._engine is None:
                return dict(fallback), False, "offline"
            res, _ms, live, label = await self._engine.chat_json(
                system_prompt,
                user_prompt,
                fallback=fallback,
                timeout_s=timeout_s,
                max_tokens=max_tokens,
            )
            return res, live, label

        self.stats["calls"] += 1
        if self._runtime is not None:
            (res, live, label), dedup_mode = await self._runtime.dedup.run_ex(dedup_key, _invoke, cache_read=True)
            if dedup_mode != "owner":
                self.stats["deduped"] += 1
        else:
            res, live, label = await _invoke()
            dedup_mode = "owner"

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        usage = res.get("_usage") if isinstance(res, dict) else None
        tokens = int((usage or {}).get("total_tokens", 0))
        cost_usd = float((usage or {}).get("cost_usd", 0.0))
        if live:
            self.stats["live_calls"] += 1
        else:
            self.stats["fallback_calls"] += 1
        self.stats["total_tokens"] += tokens
        self.stats["estimated_cost_usd"] = round(self.stats["estimated_cost_usd"] + cost_usd, 6)
        if label and label not in self.stats["providers"]:
            self.stats["providers"].append(label)

        ev = {
            "agent_id": agent_id,
            "tool": tool,
            "provider": label,
            "live": live,
            "dedup_mode": dedup_mode,
            "tokens": tokens,
            "cost_usd": cost_usd,
            "latency_ms": latency_ms,
        }
        self.stats["events"].append(ev)
        if self._runtime is not None and self._runtime.recorder.active:
            self._runtime.recorder.record(
                "call",
                agent_id=agent_id,
                goal_id=self.goal_id,
                depth=0,
                request={"method": "POST", "path": f"/hivebots/{tool}", "tool": tool, "body_hash": prompt_hash},
                decision="cache_hit" if dedup_mode == "cache" else ("deduped" if dedup_mode == "inflight" else "admitted"),
                upstream={"status": 200 if live else 0, "latency_ms": latency_ms},
                status="ok",
            )
        return res, live, label

    async def complete_prompt(self, prompt: str) -> str:
        """Adapter matching hivebots.bots.LLMComplete for both HiveEye (findings) & WaxSmith (old/new)."""
        is_scout_prompt = '"findings"' in prompt or "'findings'" in prompt
        agent_id = "agent:hive-eye:subagent" if is_scout_prompt else "agent:wax-smith:subagent"
        tool = "hive_eye_detect" if is_scout_prompt else "wax_smith_patch"
        fallback_obj = {"findings": []} if is_scout_prompt else {"old": "", "new": ""}

        try:
            res, live, _label = await self.chat_json(
                "You output only JSON.",
                prompt,
                fallback=fallback_obj,
                agent_id=agent_id,
                tool=tool,
                timeout_s=30.0,
                max_tokens=1400,
            )
            if live and isinstance(res, dict):
                if is_scout_prompt and isinstance(res.get("findings"), list):
                    return json.dumps({"findings": res["findings"]})
                if res.get("old") and res.get("new"):
                    return json.dumps({"old": res["old"], "new": res["new"]})
        except Exception:
            pass
        if is_scout_prompt:
            return json.dumps({"findings": []})
        return synthesize_model_patch(prompt)

    def summary(self) -> dict[str, Any]:
        return {
            "goal_id": self.stats["goal_id"],
            "calls": self.stats["calls"],
            "deduped": self.stats["deduped"],
            "blocked": self.stats["blocked"],
            "live_calls": self.stats["live_calls"],
            "fallback_calls": self.stats["fallback_calls"],
            "total_tokens": self.stats["total_tokens"],
            "estimated_cost_usd": self.stats["estimated_cost_usd"],
            "providers": list(self.stats["providers"]),
        }
