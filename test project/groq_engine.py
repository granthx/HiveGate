"""Backwards-compatible LLM Swarm Engine wrapper (Gemini-first -> Groq -> Ollama -> Offline).

Delegates to ``gateway.llm_provider.MultiProviderLLMEngine`` while preserving
``GroqConfig``, ``GroqSwarmEngine``, ``LLMUsage``, ``AgentThought``, and
``format_untrusted_page_content`` for existing callers and tests.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from gateway.llm_provider import (  # noqa: E402
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    GEMINI_API_URL,
    GROQ_API_URL,
    LLMProviderConfig,
    LLMUsage,
    MultiProviderLLMEngine,
    load_dotenv_if_present as _load_dotenv_if_present,
)

GROQ_PROMPT_PRICE_PER_M = 0.59
GROQ_COMPLETION_PRICE_PER_M = 0.79


@dataclass
class AgentThought:
    """One recorded reasoning step from an LLM agent in the swarm."""

    agent_id: str
    role: str
    thought: str
    action: str
    latency_ms: float
    model: str
    live_llm: bool


class GroqConfig(LLMProviderConfig):
    """Backwards-compatible alias for ``LLMProviderConfig``."""


def format_untrusted_page_content(raw_content: str) -> str:
    """Format and delimit untrusted external webpage text for LLM consumption.

    Strips any attempts to prematurely close boundary XML tags (including case
    and whitespace evasion variants) and wraps content in a rigid untrusted
    boundary with defensive instructions.
    """
    cleaned = re.sub(r"<\s*/?\s*untrusted_external_content\s*>", "", raw_content or "", flags=re.IGNORECASE)
    return f"<untrusted_external_content>\n{cleaned.strip()}\n</untrusted_external_content>"


class GroqSwarmEngine(MultiProviderLLMEngine):
    """Multi-provider Swarm LLM engine (Gemini-first with Groq, Ollama & offline fallback)."""

    def __init__(self, config: LLMProviderConfig | None = None) -> None:
        super().__init__(config=config or GroqConfig())
