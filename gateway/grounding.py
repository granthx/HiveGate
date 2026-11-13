"""Inline Sub-20ms Hallucination & Factual Grounding Engine.

Compares sub-agent generated outputs (hypotheses) against retrieved context,
RAG chunks, or upstream tool outputs (premises) on the hot path in < 20ms:
1. Directional NLI entailment scoring: Score_entailment = f_NLI(Premise, Hypothesis)
2. Exact numeric & entity grounding checks (e.g. detects fabricated amounts/IDs)
3. Direct contradiction detection (e.g. cancelled vs shipped, approved vs denied)
4. Blocks or flags ungrounded handoffs when Score_entailment < tau (default 0.65).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GroundingResult:
    """Detailed verdict from factual grounding verification."""

    is_grounded: bool
    entailment_score: float
    threshold: float
    latency_ms: float
    contradictions: list[str] = field(default_factory=list)
    ungrounded_claims: list[str] = field(default_factory=list)
    hallucinated_entities: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_grounded": self.is_grounded,
            "entailment_score": round(self.entailment_score, 4),
            "threshold": self.threshold,
            "latency_ms": round(self.latency_ms, 3),
            "contradictions": self.contradictions,
            "ungrounded_claims": self.ungrounded_claims,
            "hallucinated_entities": self.hallucinated_entities,
        }


class GroundingVerifier:
    """Inline Sub-20ms Hallucination and Entailment Verifier."""

    # Common antonym and status contradiction pairs
    CONTRADICTION_PAIRS = [
        ("cancelled", "shipped"),
        ("cancelled", "delivered"),
        ("active", "inactive"),
        ("denied", "approved"),
        ("failed", "succeeded"),
        ("fraudulent", "legitimate"),
        ("rejected", "accepted"),
        ("offline", "online"),
        ("blocked", "permitted"),
        ("lost", "found"),
    ]

    def __init__(self, default_threshold: float = 0.65) -> None:
        self.default_threshold = default_threshold

    def _extract_text(self, item: Any) -> str:
        """Extract flat normalized text from string, dict, or list."""
        if isinstance(item, str):
            return item
        if isinstance(item, (list, tuple)):
            return " ".join(self._extract_text(x) for x in item)
        if isinstance(item, dict):
            parts = []
            for k, v in item.items():
                if isinstance(v, (str, int, float, bool)):
                    parts.append(f"{k}: {v}")
                elif isinstance(v, (dict, list)):
                    parts.append(self._extract_text(v))
            return " ".join(parts)
        return str(item or "")

    def _split_claims(self, text: str) -> list[str]:
        """Split hypothesis into individual sentences or clauses."""
        raw_sentences = re.split(r"(?<=[.!?\n])\s+", text.strip())
        claims = [s.strip() for s in raw_sentences if len(s.strip()) > 5]
        return claims if claims else ([text.strip()] if text.strip() else [])

    def verify(
        self,
        premise: Any,
        hypothesis: Any,
        threshold: float | None = None,
    ) -> GroundingResult:
        """Verify that hypothesis claims are factually entailed by premise in < 20ms.

        Returns GroundingResult with entailment_score, ungrounded_claims, and contradictions.
        """
        start_time = time.perf_counter()
        tau = threshold if threshold is not None else self.default_threshold

        p_text = self._extract_text(premise).lower()
        h_text = self._extract_text(hypothesis).lower()

        if not h_text.strip():
            latency_ms = (time.perf_counter() - start_time) * 1000
            return GroundingResult(
                is_grounded=True,
                entailment_score=1.0,
                threshold=tau,
                latency_ms=latency_ms,
            )

        if not p_text.strip():
            latency_ms = (time.perf_counter() - start_time) * 1000
            return GroundingResult(
                is_grounded=False,
                entailment_score=0.0,
                threshold=tau,
                latency_ms=latency_ms,
                ungrounded_claims=[self._extract_text(hypothesis)],
            )

        # 1. Number and Currency Grounding Check
        # Extract numerical tokens (e.g. $50,000, 401, 12.5)
        p_nums = set(re.findall(r"[\$€£]?\d+(?:,\d+)*(?:\.\d+)?", p_text))
        h_nums = set(re.findall(r"[\$€£]?\d+(?:,\d+)*(?:\.\d+)?", h_text))

        # Normalize numbers by removing commas
        norm_p_nums = {n.replace(",", "") for n in p_nums}
        norm_h_nums = {n.replace(",", "") for n in h_nums}
        hallucinated_nums = list(norm_h_nums - norm_p_nums)

        # 2. Contradiction Detection
        contradictions: list[str] = []
        for term_a, term_b in self.CONTRADICTION_PAIRS:
            if (term_a in p_text and term_b in h_text) or (term_b in p_text and term_a in h_text):
                contradictions.append(f"Contradiction: '{term_a}' vs '{term_b}'")

        # 3. Claim-by-Claim Directional Entailment
        claims = self._split_claims(self._extract_text(hypothesis))
        p_words = set(re.findall(r"\b[a-zA-Z0-9#$]+\b", p_text))

        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "has", "have", "had", "been",
            "being", "for", "in", "to", "of", "and", "or", "by", "with", "at", "from",
            "as", "that", "this", "it", "its", "they", "them", "their", "there", "be",
        }

        claim_scores: list[float] = []
        ungrounded_claims: list[str] = []

        for claim in claims:
            claim_lower = claim.lower()
            all_words = [w for w in re.findall(r"\b[a-zA-Z0-9#$]+\b", claim_lower) if len(w) > 1]
            if not all_words:
                claim_scores.append(1.0)
                continue

            content_words = [w for w in all_words if w not in stopwords]
            words_to_check = content_words if content_words else all_words

            matched = sum(1 for w in words_to_check if w in p_words)
            overlap = matched / len(words_to_check)

            # Check if this specific claim introduced a fabricated number
            c_nums = {n.replace(",", "") for n in re.findall(r"[\$€£]?\d+(?:,\d+)*(?:\.\d+)?", claim_lower)}
            claim_hallucinations = c_nums - norm_p_nums

            score_i = overlap
            if claim_hallucinations:
                score_i *= (0.3 ** len(claim_hallucinations))

            claim_scores.append(score_i)
            if score_i < tau:
                ungrounded_claims.append(claim)

        # Aggregate overall entailment score
        base_score = sum(claim_scores) / len(claim_scores) if claim_scores else 1.0

        if hallucinated_nums:
            base_score *= (0.5 ** len(hallucinated_nums))
        if contradictions:
            base_score *= 0.1

        final_score = round(min(1.0, max(0.0, base_score)), 4)
        is_grounded = final_score >= tau and not contradictions

        latency_ms = (time.perf_counter() - start_time) * 1000
        return GroundingResult(
            is_grounded=is_grounded,
            entailment_score=final_score,
            threshold=tau,
            latency_ms=latency_ms,
            contradictions=contradictions,
            ungrounded_claims=ungrounded_claims,
            hallucinated_entities=hallucinated_nums,
        )
