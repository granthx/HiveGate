"""Hidden-Agent Auto-Fingerprinter for Proxy & Runtime Interception.

Automatically unmasks hidden backend agents even when an application never
declares ``X-Agent-Id`` headers or public manifests:

1. System-Prompt Fingerprinting:
   Parses OpenAI, Gemini, Anthropic, Ollama, and MCP JSON payloads, strips
   dynamic IDs/timestamps from the system prompt, and hashes the normalized
   instruction into a stable ``hidden-agent-<hash>`` identity.
2. Heuristic Role Naming (Zero-Key):
   Extracts clean agent role labels ("Inventory SQL Writer", "Refund Agent",
   "Swarm Router") from prompt phrasing and tool signatures with < 1 ms latency.
3. Tool Schema & Emitted Tool-Call Tracking:
   Captures declared ``tools[]`` / ``functionDeclarations[]`` on requests and
   actual ``tool_calls`` / ``functionCall`` / ``tool_use`` emitted in responses.
4. Burst Concurrency & Risk Detection:
   Tracks active in-flight concurrency per hidden agent to flag parallel swarm
   bursts and destructive tool exposure.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


DESTRUCTIVE_TOOL_KEYWORDS = ("delete", "drop", "refund", "transfer", "wire", "exec", "shell", "write", "mutate", "terminate")


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def normalize_system_prompt(text: str) -> str:
    """Strip dynamic per-request tokens (UUIDs, dates, numeric IDs) before hashing."""
    s = (text or "").strip().lower()
    # Strip UUIDs
    s = re.sub(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", "<uuid>", s)
    # Strip ISO timestamps
    s = re.sub(r"\d{4}-\d{2}-\d{2}[t ]\d{2}:\d{2}:\d{2}(?:\.\d+)?z?", "<ts>", s)
    # Strip dynamic customer/order/session IDs like #901, id=42, user_8831
    s = re.sub(r"(?:#|id[:=]\s*|user[_-]|order[_-]|session[_-]|req[_-])[a-z0-9_-]+", "<id>", s)
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s)
    return s


def infer_role_heuristic(system_prompt: str, tools: list[str], provider_format: str) -> str:
    """Deterministically infer a clean agent role name without requiring an LLM."""
    text = (system_prompt or "").strip()
    if text:
        # Match common persona intros: "You are a/an/the <Role Name>..."
        m = re.search(
            r"(?:you are|act as|role\s*:\s*)(?:\s+(?:an?|the))?\s+([A-Za-z][A-Za-z0-9 &/_-]{2,44}?)(?:\.|,|;| who| that| responsible| specializing| with| for|\n|$)",
            text,
            flags=re.IGNORECASE,
        )
        if m:
            candidate = re.sub(r"\s+", " ", m.group(1)).strip(" -_:")
            if len(candidate) >= 3 and candidate.lower() not in {"helpful assistant", "ai assistant", "assistant"}:
                return candidate.title()

    lower_tools = " ".join(tools).lower()
    lower_text = text.lower()
    combined = f"{lower_text} {lower_tools}"

    if any(k in combined for k in ("refund", "billing", "payment", "stripe", "payout")):
        return "Billing & Refund Agent"
    if any(k in combined for k in ("delete", "purge", "terminate", "drop")):
        return "Destructive Ops Agent"
    if any(k in combined for k in ("write", "update", "inventory", "ledger", "insert", "mutate")):
        return "State Writer Agent"
    if any(k in combined for k in ("router", "triage", "orchestrat", "coordinator", "dispatch", "plan")):
        return "Swarm Orchestrator / Router"
    if any(k in combined for k in ("sql", "query", "search", "read", "catalog", "lookup", "fetch", "research")):
        return "Data Reader / Research Agent"
    if any(k in combined for k in ("review", "audit", "compliance", "verify", "guard")):
        return "Audit & Compliance Agent"
    if provider_format == "mcp":
        return f"MCP Tool Agent ({tools[0]})" if tools else "MCP Client Agent"
    return "Hidden Sub-Agent"


def extract_llm_request_signals(body_bytes: bytes | None, path: str = "") -> dict[str, Any]:
    """Parse OpenAI, Gemini, Anthropic, Ollama, or MCP JSON payloads."""
    if not body_bytes:
        return {"detected": False}

    try:
        data = json.loads(body_bytes.decode("utf-8"))
    except Exception:
        return {"detected": False}

    if not isinstance(data, dict):
        return {"detected": False}

    system_prompt = ""
    tools: list[str] = []
    model = str(data.get("model") or "")
    provider_format = "generic"

    # 1. MCP JSON-RPC (tools/call)
    if data.get("jsonrpc") == "2.0" and str(data.get("method", "")).startswith("tools/"):
        provider_format = "mcp"
        params = data.get("params") or {}
        if isinstance(params, dict) and params.get("name"):
            tools.append(str(params["name"]))
        system_prompt = f"mcp:{data.get('method')}:{tools[0] if tools else 'unknown'}"
        return {
            "detected": True,
            "provider_format": provider_format,
            "model": model or "mcp",
            "system_prompt": system_prompt,
            "tools": tools,
        }

    # 2. Google Gemini Native format (systemInstruction / contents / functionDeclarations)
    sys_inst = data.get("systemInstruction") or data.get("system_instruction")
    if sys_inst is not None or "contents" in data:
        provider_format = "gemini"
        if isinstance(sys_inst, dict):
            parts = sys_inst.get("parts") or []
            system_prompt = " ".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        elif isinstance(sys_inst, str):
            system_prompt = sys_inst
        for tool_group in data.get("tools") or []:
            if isinstance(tool_group, dict):
                for fn in tool_group.get("functionDeclarations") or tool_group.get("function_declarations") or []:
                    if isinstance(fn, dict) and fn.get("name"):
                        tools.append(str(fn["name"]))
        if not model and ":generateContent" in path:
            m = re.search(r"models/([^/:]+)", path)
            if m:
                model = m.group(1)
        return {
            "detected": True,
            "provider_format": provider_format,
            "model": model or "gemini",
            "system_prompt": system_prompt.strip(),
            "tools": sorted(set(tools)),
        }

    # 3. Anthropic Messages format (top-level `system` + `messages`)
    if "system" in data and isinstance(data.get("messages"), list):
        provider_format = "anthropic"
        raw_sys = data.get("system")
        if isinstance(raw_sys, str):
            system_prompt = raw_sys
        elif isinstance(raw_sys, list):
            system_prompt = " ".join(
                str(blk.get("text", "")) for blk in raw_sys if isinstance(blk, dict) and blk.get("type") == "text"
            )
        for t in data.get("tools") or []:
            if isinstance(t, dict) and t.get("name"):
                tools.append(str(t["name"]))
        return {
            "detected": True,
            "provider_format": provider_format,
            "model": model or "claude",
            "system_prompt": system_prompt.strip(),
            "tools": sorted(set(tools)),
        }

    # 4. OpenAI / Groq / Ollama / Gemini-OpenAI-compat format (`messages`)
    if isinstance(data.get("messages"), list):
        provider_format = "openai"
        sys_parts: list[str] = []
        for msg in data["messages"]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).lower()
            if role in {"system", "developer"}:
                content = msg.get("content", "")
                if isinstance(content, str):
                    sys_parts.append(content)
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            sys_parts.append(str(part.get("text", "")))
        system_prompt = "\n".join(sys_parts).strip()

        for t in data.get("tools") or []:
            if isinstance(t, dict):
                fn = t.get("function")
                if isinstance(fn, dict) and fn.get("name"):
                    tools.append(str(fn["name"]))
                elif t.get("name"):
                    tools.append(str(t["name"]))
        for fn in data.get("functions") or []:
            if isinstance(fn, dict) and fn.get("name"):
                tools.append(str(fn["name"]))

        return {
            "detected": True,
            "provider_format": provider_format,
            "model": model or "openai-compat",
            "system_prompt": system_prompt,
            "tools": sorted(set(tools)),
        }

    return {"detected": False}


def extract_emitted_tool_calls(response_bytes: bytes | None) -> list[str]:
    """Extract tool names actually invoked by the LLM in its response body."""
    if not response_bytes:
        return []
    try:
        data = json.loads(response_bytes.decode("utf-8"))
    except Exception:
        return []
    if not isinstance(data, dict):
        return []

    emitted: list[str] = []

    # OpenAI / Groq / Ollama / Gemini-OpenAI-compat
    for choice in data.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message") or {}
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                if isinstance(fn, dict) and fn.get("name"):
                    emitted.append(str(fn["name"]))
        fn_call = msg.get("function_call")
        if isinstance(fn_call, dict) and fn_call.get("name"):
            emitted.append(str(fn_call["name"]))

    # Gemini native candidates[].content.parts[].functionCall
    for cand in data.get("candidates") or []:
        if not isinstance(cand, dict):
            continue
        content = cand.get("content") or {}
        for part in content.get("parts") or []:
            if isinstance(part, dict):
                fc = part.get("functionCall") or part.get("function_call")
                if isinstance(fc, dict) and fc.get("name"):
                    emitted.append(str(fc["name"]))

    # Anthropic content[].type == "tool_use"
    for blk in data.get("content") or []:
        if isinstance(blk, dict) and blk.get("type") == "tool_use" and blk.get("name"):
            emitted.append(str(blk["name"]))

    return emitted


@dataclass
class DiscoveredAgent:
    """Metadata for one unmasked hidden agent."""

    fingerprint_id: str
    role: str
    provider_format: str
    model: str
    system_prompt_preview: str
    declared_tools: set[str] = field(default_factory=set)
    emitted_tool_calls: dict[str, int] = field(default_factory=dict)
    call_count: int = 0
    active_inflight: int = 0
    peak_concurrency: int = 1
    unlabelled_source: bool = True
    first_seen: str = field(default_factory=_iso_now)
    last_seen: str = field(default_factory=_iso_now)
    last_seen_mono: float = field(default_factory=time.monotonic)
    risk_flags: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint_id": self.fingerprint_id,
            "role": self.role,
            "provider_format": self.provider_format,
            "model": self.model,
            "system_prompt_preview": self.system_prompt_preview,
            "declared_tools": sorted(self.declared_tools),
            "emitted_tool_calls": dict(self.emitted_tool_calls),
            "call_count": self.call_count,
            "active_inflight": self.active_inflight,
            "peak_concurrency": self.peak_concurrency,
            "unlabelled_source": self.unlabelled_source,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "risk_flags": sorted(self.risk_flags),
        }


class HiddenAgentFingerprinter:
    """Registry that automatically discovers hidden agents from proxied traffic."""

    def __init__(self) -> None:
        self._agents: dict[str, DiscoveredAgent] = {}

    def inspect_request(
        self,
        body_bytes: bytes | None,
        *,
        path: str = "",
        explicit_agent_id: str | None = None,
    ) -> DiscoveredAgent | None:
        """Inspect a proxied LLM/MCP request and return its fingerprinted agent."""
        signals = extract_llm_request_signals(body_bytes, path=path)
        if not signals.get("detected"):
            return None

        sys_prompt = str(signals.get("system_prompt") or "")
        tools = list(signals.get("tools") or [])
        provider_format = str(signals.get("provider_format") or "openai")
        model = str(signals.get("model") or "")

        norm_prompt = normalize_system_prompt(sys_prompt)
        sig_input = f"{provider_format}|{norm_prompt}|{','.join(sorted(tools))}"
        digest = hashlib.sha256(sig_input.encode("utf-8")).hexdigest()[:8]
        fp_id = f"hidden-agent-{digest}"

        unlabelled = not explicit_agent_id or explicit_agent_id in {"proxy-agent", "default", "unknown"}

        agent = self._agents.get(fp_id)
        now_iso = _iso_now()
        now_mono = time.monotonic()

        if agent is None:
            role = infer_role_heuristic(sys_prompt, tools, provider_format)
            preview = re.sub(r"\s+", " ", sys_prompt).strip()[:160] or f"({provider_format} call with tools: {', '.join(tools) or 'none'})"
            agent = DiscoveredAgent(
                fingerprint_id=fp_id,
                role=role,
                provider_format=provider_format,
                model=model,
                system_prompt_preview=preview,
                declared_tools=set(tools),
                call_count=0,
                active_inflight=0,
                peak_concurrency=1,
                unlabelled_source=unlabelled,
                first_seen=now_iso,
                last_seen=now_iso,
                last_seen_mono=now_mono,
            )
            self._agents[fp_id] = agent

        agent.call_count += 1
        agent.active_inflight += 1
        agent.peak_concurrency = max(agent.peak_concurrency, agent.active_inflight)
        agent.last_seen = now_iso
        agent.last_seen_mono = now_mono
        if model:
            agent.model = model
        agent.declared_tools.update(tools)

        # Risk flagging
        if unlabelled:
            agent.risk_flags.add("unlabelled_hidden_agent")
        if agent.peak_concurrency >= 3:
            agent.risk_flags.add("parallel_burst_detected")
        if any(any(kw in t.lower() for kw in DESTRUCTIVE_TOOL_KEYWORDS) for t in agent.declared_tools):
            agent.risk_flags.add("destructive_tool_access")

        return agent

    def finish_request(
        self,
        agent: DiscoveredAgent | None,
        response_bytes: bytes | None = None,
    ) -> list[str]:
        """Decrement in-flight concurrency and extract emitted tool_calls from response."""
        if agent is None:
            return []
        agent.active_inflight = max(0, agent.active_inflight - 1)
        emitted = extract_emitted_tool_calls(response_bytes)
        for tool_name in emitted:
            agent.emitted_tool_calls[tool_name] = agent.emitted_tool_calls.get(tool_name, 0) + 1
            if any(kw in tool_name.lower() for kw in DESTRUCTIVE_TOOL_KEYWORDS):
                agent.risk_flags.add("destructive_tool_invoked")
        return emitted

    def list_discovered(self) -> list[dict[str, Any]]:
        return [
            a.to_dict()
            for a in sorted(self._agents.values(), key=lambda x: (-x.call_count, x.fingerprint_id))
        ]

    def summary(self) -> dict[str, Any]:
        agents = self.list_discovered()
        all_tools = sorted({t for a in agents for t in a["declared_tools"]})
        emitted_tools = sorted({t for a in agents for t in a["emitted_tool_calls"].keys()})
        return {
            "status": "ok",
            "total_hidden_agents": len(agents),
            "total_calls_observed": sum(a["call_count"] for a in agents),
            "unique_declared_tools": all_tools,
            "unique_emitted_tools": emitted_tools,
            "agents": agents,
        }

    def reset(self) -> None:
        self._agents.clear()
