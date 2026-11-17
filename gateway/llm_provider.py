"""Gemini-first multi-provider async LLM engine with zero-key deterministic fallback.

Provider selection order (when ``provider="auto"``):
1. ``gemini``  — Google Gemini OpenAI-compatible endpoint (``GEMINI_API_KEY``)
2. ``groq``    — Groq OpenAI-compatible endpoint (``GROQ_API_KEY``)
3. ``ollama``  — Local Ollama server (``OLLAMA_HOST``, zero cost, 100% private)
4. ``offline`` — Zero-key deterministic heuristic fallback (works everywhere)

All HTTP calls use ``httpx`` directly so no blocking vendor SDK is required.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
GROQ_FALLBACK_MODELS: tuple[str, ...] = (
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
)

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"

# Published approximate rates per 1M tokens (USD)
PROVIDER_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "gemini": (0.15, 0.60),   # Gemini 2.5 Flash paid tier (free tier = $0)
    "groq": (0.59, 0.79),     # Groq Llama 3.3 70B
    "ollama": (0.0, 0.0),     # Local inference
    "offline": (0.0, 0.0),    # Deterministic heuristics
}


def load_dotenv_if_present() -> None:
    """Load simple KEY=VALUE pairs from .env without overwriting existing env vars."""
    for candidate in (Path(".env"), Path(__file__).resolve().parent.parent / ".env"):
        if candidate.is_file():
            try:
                for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, value = line.partition("=")
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = value
            except OSError:
                continue


load_dotenv_if_present()


def _strip_json_fences(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


@dataclass
class LLMUsage:
    """Real token counts and computed costs from the provider's API usage fields."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    source: str = "api_usage"
    provider: str = "offline"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def calculate_cost(
        cls,
        prompt_tokens: int,
        completion_tokens: int,
        provider: str = "groq",
    ) -> float:
        p_rate, c_rate = PROVIDER_PRICING_PER_M.get(provider.lower(), (0.59, 0.79))
        cost = (prompt_tokens * p_rate + completion_tokens * c_rate) / 1_000_000.0
        return round(cost, 6)


@dataclass
class LLMProviderConfig:
    """Runtime multi-provider configuration (API keys kept in memory only)."""

    provider: str = field(default_factory=lambda: os.getenv("HIVEGATE_LLM_PROVIDER", "auto").strip().lower())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL))
    ollama_host: str = field(default_factory=lambda: os.getenv("OLLAMA_HOST", ""))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL))

    # Backwards-compatible aliases used by existing GroqConfig callers
    api_key: str = ""
    model: str = ""

    def __post_init__(self) -> None:
        if self.api_key and not self.groq_api_key and self.provider == "groq":
            self.groq_api_key = self.api_key
        elif self.api_key and not self.gemini_api_key and self.provider in ("gemini", "auto"):
            if self.api_key.startswith("gsk_"):
                self.groq_api_key = self.api_key
            else:
                self.gemini_api_key = self.api_key

    def current_gemini_key(self) -> str:
        return (self.gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip()

    def current_groq_key(self) -> str:
        return (self.groq_api_key or self.api_key or os.getenv("GROQ_API_KEY", "")).strip()

    def current_ollama_host(self) -> str:
        return (self.ollama_host or os.getenv("OLLAMA_HOST", "")).strip().rstrip("/")

    def resolve_candidates(self) -> list[tuple[str, str, str, str]]:
        """Return ordered list of ``(provider_name, endpoint_url, api_key, model_name)`` candidates for automatic failover."""
        mode = (self.provider or "auto").strip().lower()
        if mode == "offline":
            return []
        if mode in {"gemini", "groq", "ollama"}:
            prov, ep, key, mdl = self.resolve_provider()
            if prov == "offline":
                return []
            if prov == "groq":
                out = [(prov, ep, key, mdl)]
                for fb in GROQ_FALLBACK_MODELS:
                    if fb != mdl:
                        out.append((prov, ep, key, fb))
                return out
            return [(prov, ep, key, mdl)]

        # Auto mode: include all configured providers in priority order so if Gemini fails, Groq or Ollama takes over automatically
        candidates: list[tuple[str, str, str, str]] = []
        g_key = self.current_gemini_key()
        q_key = self.current_groq_key()
        # Prefer standard AIza* Gemini keys first; if Gemini key is non-standard (e.g. AQ.*) and Groq gsk_* is available, try Groq first
        if g_key and g_key.startswith("AIza"):
            candidates.append(("gemini", GEMINI_API_URL, g_key, self.gemini_model or DEFAULT_GEMINI_MODEL))
        if q_key:
            primary_q = self.groq_model or DEFAULT_GROQ_MODEL
            candidates.append(("groq", GROQ_API_URL, q_key, primary_q))
            for fb in GROQ_FALLBACK_MODELS:
                if fb != primary_q:
                    candidates.append(("groq", GROQ_API_URL, q_key, fb))
        if g_key and not g_key.startswith("AIza"):
            candidates.append(("gemini", GEMINI_API_URL, g_key, self.gemini_model or DEFAULT_GEMINI_MODEL))
        o_host = self.current_ollama_host()
        if o_host:
            candidates.append(("ollama", f"{o_host}/v1/chat/completions", "ollama", self.ollama_model or DEFAULT_OLLAMA_MODEL))
        return candidates

    def resolve_provider(self) -> tuple[str, str, str, str]:
        """Return ``(provider_name, endpoint_url, api_key, model_name)``."""
        mode = (self.provider or "auto").strip().lower()

        if mode == "offline":
            return "offline", "", "", "zero-key-deterministic"

        if mode == "gemini":
            key = self.current_gemini_key()
            mdl = self.gemini_model or DEFAULT_GEMINI_MODEL
            if key:
                return "gemini", GEMINI_API_URL, key, mdl
            return "offline", "", "", "zero-key-deterministic"

        if mode == "groq":
            key = self.current_groq_key()
            mdl = self.model or self.groq_model or DEFAULT_GROQ_MODEL
            if key:
                return "groq", GROQ_API_URL, key, mdl
            return "offline", "", "", "zero-key-deterministic"

        if mode == "ollama":
            host = self.current_ollama_host() or DEFAULT_OLLAMA_HOST
            mdl = self.ollama_model or DEFAULT_OLLAMA_MODEL
            return "ollama", f"{host}/v1/chat/completions", "ollama", mdl

        # Auto priority: use first candidate from resolve_candidates()
        cands = self.resolve_candidates()
        if cands:
            return cands[0]

        return "offline", "", "", "zero-key-deterministic"

    @property
    def configured(self) -> bool:
        prov, _, _, _ = self.resolve_provider()
        return prov != "offline"

    def current_key(self) -> str:
        _, _, key, _ = self.resolve_provider()
        return key


class MultiProviderLLMEngine:
    """Async multi-provider LLM client: Gemini -> Groq -> Ollama -> Offline."""

    def __init__(
        self,
        config: LLMProviderConfig | None = None,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config or LLMProviderConfig()
        self._http_client = http_client
        self.last_usage: LLMUsage = LLMUsage(source="none", provider="offline")

    def configure(
        self,
        api_key: str = "",
        model: str | None = None,
        *,
        provider: str | None = None,
        ollama_host: str | None = None,
    ) -> None:
        """Configure provider, API key, and model at runtime."""
        key = (api_key or "").strip()
        if provider:
            self.config.provider = provider.strip().lower()
        elif key:
            # Smart auto-detect based on key prefix when provider not specified
            if key.startswith("gsk_"):
                self.config.provider = "groq"
            elif key.startswith("AIza"):
                self.config.provider = "gemini"

        prov = self.config.provider
        if prov == "gemini":
            if key:
                self.config.gemini_api_key = key
            if model and model.strip():
                self.config.gemini_model = model.strip()
        elif prov == "groq":
            if key:
                self.config.groq_api_key = key
                self.config.api_key = key
            if model and model.strip():
                self.config.groq_model = model.strip()
                self.config.model = model.strip()
        elif prov == "ollama":
            if ollama_host is not None:
                self.config.ollama_host = ollama_host.strip()
            elif not self.config.ollama_host:
                self.config.ollama_host = DEFAULT_OLLAMA_HOST
            if model and model.strip():
                self.config.ollama_model = model.strip()
        elif prov == "offline":
            pass
        else:
            # auto mode
            if key:
                if key.startswith("gsk_"):
                    self.config.groq_api_key = key
                else:
                    self.config.gemini_api_key = key
            if model and model.strip():
                if "gemini" in model.lower():
                    self.config.gemini_model = model.strip()
                else:
                    self.config.groq_model = model.strip()
                    self.config.model = model.strip()

    def set_credentials(self, api_key: str, model: str | None = None, provider: str | None = None) -> None:
        self.configure(api_key=api_key, model=model, provider=provider)

    def status(self) -> dict[str, Any]:
        prov, endpoint, key, mdl = self.config.resolve_provider()
        effective_key = self.config.current_key()
        is_configured = prov != "offline" and (prov == "ollama" or bool(effective_key))
        if not is_configured:
            prov = "offline"
            endpoint = ""
            mdl = "zero-key-deterministic"
        return {
            "configured": is_configured,
            "provider": prov,
            "requested_provider": self.config.provider,
            "model": mdl,
            "endpoint": endpoint if is_configured else None,
            "has_gemini_key": bool(self.config.current_gemini_key()),
            "has_groq_key": bool(self.config.current_groq_key()),
            "ollama_host": self.config.current_ollama_host() or DEFAULT_OLLAMA_HOST,
        }

    async def _post_completion(
        self,
        endpoint: str,
        api_key: str,
        body: dict[str, Any],
        timeout_s: float,
    ) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        if self._http_client is not None:
            response = await self._http_client.post(endpoint, headers=headers, json=body, timeout=timeout_s)
            response.raise_for_status()
            return response.json()
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            response = await client.post(endpoint, headers=headers, json=body)
            response.raise_for_status()
            return response.json()

    async def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        fallback: dict[str, Any],
        timeout_s: float = 12.0,
        max_tokens: int = 1200,
    ) -> tuple[dict[str, Any], float, bool, str]:
        """Call active LLM provider in JSON mode (with automatic failover across configured providers), or return deterministic fallback when offline."""
        started = time.perf_counter()
        load_dotenv_if_present()
        candidates = self.config.resolve_candidates()
        effective_key = self.config.current_key()

        if not candidates or (candidates[0][0] != "ollama" and not effective_key):
            elapsed = (time.perf_counter() - started) * 1000
            self.last_usage = LLMUsage(source="none", provider="offline")
            res = dict(fallback)
            res["_usage"] = self.last_usage.to_dict()
            res["_provider"] = "offline"
            return res, round(elapsed, 2), False, "offline-deterministic (set GEMINI_API_KEY or GROQ_API_KEY for live LLM)"

        last_exc: Exception | None = None
        last_prov, last_model = candidates[0][0], candidates[0][3]
        for prov, endpoint, api_key, model in candidates:
            last_prov, last_model = prov, model
            body: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
                "max_tokens": max_tokens,
            }
            if prov in {"gemini", "groq"}:
                body["response_format"] = {"type": "json_object"}

            try:
                payload = await self._post_completion(endpoint, api_key, body, timeout_s)
                content = payload["choices"][0]["message"]["content"]
                parsed = json.loads(_strip_json_fences(content))

                raw_usage = payload.get("usage", {})
                p_tokens = int(raw_usage.get("prompt_tokens", 0))
                c_tokens = int(raw_usage.get("completion_tokens", 0))
                t_tokens = int(raw_usage.get("total_tokens", p_tokens + c_tokens))
                cost = LLMUsage.calculate_cost(p_tokens, c_tokens, provider=prov)

                self.last_usage = LLMUsage(
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                    total_tokens=t_tokens,
                    cost_usd=cost,
                    source="api_usage",
                    provider=prov,
                )
                if isinstance(parsed, dict):
                    parsed["_usage"] = self.last_usage.to_dict()
                    parsed["_provider"] = prov

                elapsed = (time.perf_counter() - started) * 1000
                return parsed, round(elapsed, 2), True, f"{prov}:{model}"
            except Exception as exc:
                last_exc = exc
                continue

        elapsed = (time.perf_counter() - started) * 1000
        self.last_usage = LLMUsage(source="fallback", provider=last_prov)
        merged = dict(fallback)
        merged["_usage"] = self.last_usage.to_dict()
        merged["_provider"] = "offline"
        merged["llm_note"] = f"{last_prov} call fell back ({type(last_exc).__name__ if last_exc else 'Error'}); deterministic plan used."
        return merged, round(elapsed, 2), False, f"{last_prov}:{last_model} (fallback)"

    async def chat_tool_calls(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        fallback_tool_calls: list[dict[str, Any]],
        timeout_s: float = 12.0,
    ) -> tuple[list[dict[str, Any]], LLMUsage, float, bool, str, str]:
        """Request structured tool calls from active provider with deterministic fallback."""
        started = time.perf_counter()
        prov, endpoint, api_key, model = self.config.resolve_provider()
        effective_key = self.config.current_key()

        if prov == "offline" or not endpoint or (prov != "ollama" and not effective_key):
            elapsed = (time.perf_counter() - started) * 1000
            usage = LLMUsage(source="none", provider="offline")
            return (
                fallback_tool_calls,
                usage,
                round(elapsed, 2),
                False,
                model,
                "LLM unavailable, fell back to scripted",
            )

        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 1000,
        }
        if prov in {"gemini", "groq"}:
            body["response_format"] = {"type": "json_object"}

        try:
            payload = await self._post_completion(endpoint, api_key, body, timeout_s)
            content = payload["choices"][0]["message"]["content"]
            parsed = json.loads(_strip_json_fences(content))

            raw_usage = payload.get("usage", {})
            p_tokens = int(raw_usage.get("prompt_tokens", 0))
            c_tokens = int(raw_usage.get("completion_tokens", 0))
            t_tokens = int(raw_usage.get("total_tokens", p_tokens + c_tokens))
            cost = LLMUsage.calculate_cost(p_tokens, c_tokens, provider=prov)

            usage = LLMUsage(
                prompt_tokens=p_tokens,
                completion_tokens=c_tokens,
                total_tokens=t_tokens,
                cost_usd=cost,
                source="api_usage",
                provider=prov,
            )
            self.last_usage = usage
            elapsed = (time.perf_counter() - started) * 1000

            calls = parsed.get("tool_calls", [])
            if not isinstance(calls, list) or not calls:
                return (
                    fallback_tool_calls,
                    usage,
                    round(elapsed, 2),
                    True,
                    model,
                    f"live ({prov} · {model}) - empty tool_calls, used fallback structure",
                )

            return (
                calls,
                usage,
                round(elapsed, 2),
                True,
                model,
                f"live ({prov} · {model})",
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - started) * 1000
            usage = LLMUsage(source="fallback", provider=prov)
            return (
                fallback_tool_calls,
                usage,
                round(elapsed, 2),
                False,
                model,
                f"LLM unavailable, fell back to scripted ({type(exc).__name__})",
            )
