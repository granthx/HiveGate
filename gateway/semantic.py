"""Fast semantic vector embeddings and cosine similarity for agent loop detection.

Provides inline sub-millisecond character/token n-gram vector embeddings and
cosine similarity checking to detect conversational ping-pong loops across
multi-agent handoffs (> 0.92 cosine similarity across consecutive turns).
"""

from __future__ import annotations

import collections
import json
import re
import zlib
from typing import Any

import numpy as np


class SemanticPingPongDetector:
    """Fast local vector cosine similarity detector for semantic ping-pong loops.

    Computes character and token 3-gram hash embeddings projected into a 256-dim
    unit sphere. Calculates cosine similarity across consecutive agent turns.
    Trips the circuit breaker if recent exchanges exceed the similarity threshold
    (e.g. > 0.92 cosine similarity across 3 consecutive turns).
    """

    def __init__(
        self,
        *,
        dimension: int = 256,
        similarity_threshold: float = 0.92,
        max_consecutive_ping_pong: int = 3,
    ) -> None:
        self.dimension = dimension
        self.similarity_threshold = similarity_threshold
        self.max_consecutive_ping_pong = max_consecutive_ping_pong
        # goal_id -> list of turn dicts: {"agent_id": str, "tool": str, "vector": np.ndarray, "text": str}
        self._history: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    def extract_text(self, payload: dict[str, Any] | Any) -> str:
        """Extract conversational or semantic text from request payload."""
        if isinstance(payload, dict):
            for key in ("prompt", "message", "query", "input", "text", "instruction", "reason"):
                if key in payload and isinstance(payload[key], str):
                    return payload[key]
            try:
                return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
            except Exception:
                return str(payload)
        return str(payload or "")

    def embed(self, text: str) -> np.ndarray:
        """Project input text into a normalized 256-dimensional vector."""
        clean = re.sub(r"[^a-zA-Z0-9#$]+", " ", text.strip().lower())
        words = clean.split()
        vec = np.zeros(self.dimension, dtype=np.float32)
        if not words:
            return vec

        stopwords = {
            "please", "could", "you", "can", "the", "a", "an", "for", "to", "of",
            "in", "on", "at", "by", "with", "from", "is", "are", "was", "were", "now"
        }

        # Word tokens with stopword downweighting (deterministic CRC32 across processes/replicas)
        for w in words:
            weight = 0.8 if w in stopwords else 3.5
            idx = (zlib.crc32(w.encode("utf-8")) * 31) % self.dimension
            vec[idx] += weight

        # Character 3-grams on content words
        for w in words:
            if w not in stopwords and len(w) >= 3:
                for i in range(len(w) - 2):
                    idx = zlib.crc32(w[i : i + 3].encode("utf-8")) % self.dimension
                    vec[idx] += 0.5

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Compute cosine similarity between two unit vectors."""
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(v1, v2) / (norm1 * norm2))

    def check_and_record(
        self,
        goal_id: str,
        agent_id: str,
        tool: str,
        payload: dict[str, Any],
    ) -> tuple[bool, float, int]:
        """Check if incoming call is a semantic ping-pong loop.

        Returns (is_loop, max_similarity, consecutive_count).
        """
        text = self.extract_text(payload)
        vector = self.embed(text)

        turns = self._history[goal_id]
        if not turns:
            turns.append({"agent_id": agent_id, "tool": tool, "vector": vector, "text": text})
            return False, 0.0, 1

        consecutive_similar = 0
        max_sim = 0.0

        # Compare with recent turns (up to 4 turns back)
        for prev in reversed(turns[-4:]):
            sim = self.cosine_similarity(vector, prev["vector"])
            max_sim = max(max_sim, sim)
            if sim >= self.similarity_threshold:
                consecutive_similar += 1
            else:
                break

        # Total turns in the chain including current turn
        total_similar_turns = consecutive_similar + 1
        is_loop = total_similar_turns >= self.max_consecutive_ping_pong

        turns.append({"agent_id": agent_id, "tool": tool, "vector": vector, "text": text})
        # Keep history bounded
        if len(turns) > 50:
            self._history[goal_id] = turns[-20:]

        return is_loop, max_sim, total_similar_turns

    def reset(self) -> None:
        self._history.clear()
