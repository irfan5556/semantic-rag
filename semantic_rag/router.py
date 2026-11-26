"""Cost-aware router: decide whether a query needs the large model.

Rule-based on purpose: it is fast (microseconds), free, and every decision comes
with human-readable reasons. See LEARN.md for how to upgrade it to a trained
classifier or a "small model first, escalate if unsure" cascade.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Words / phrases that usually signal reasoning, comparison or multi-step work.
COMPLEX_MARKERS = (
    "explain", "why", "compare", "comparison", "design", "analyze", "analyse",
    "trade-off", "tradeoff", "trade-offs", "step by step", "walk me through",
    "difference between", "pros and cons", "in detail", "migration plan",
    "how should", "how does", "evaluate", "recommend", "optimize", "optimise",
)
_MARKER_RES = [re.compile(rf"\b{re.escape(m)}\b") for m in COMPLEX_MARKERS]
_CODE_HINT = re.compile(r"```|\bdef \w+\(|\bselect\b.+\bfrom\b|\bclass \w+")


@dataclass
class RouteDecision:
    tier: str  # "small" or "large"
    score: float
    reasons: list[str] = field(default_factory=list)


class ComplexityRouter:
    """Scores a query from 0 to ~1. score >= threshold -> large model."""

    def __init__(self, threshold: float = 0.45):
        self.threshold = threshold

    def score(self, query: str, context: str = "") -> tuple[float, list[str]]:
        q = query.lower()
        reasons: list[str] = []
        score = 0.0

        words = len(q.split())
        length_part = min(words / 30.0, 1.0) * 0.30
        score += length_part
        if words >= 18:
            reasons.append(f"long query ({words} words)")

        hits = [m for m, rx in zip(COMPLEX_MARKERS, _MARKER_RES) if rx.search(q)]
        if hits:
            score += min(len(hits), 2) * 0.30
            reasons.append("reasoning words: " + ", ".join(hits[:3]))

        if q.count("?") > 1 or ";" in q:
            score += 0.15
            reasons.append("multi-part question")

        if _CODE_HINT.search(query.lower()):
            score += 0.20
            reasons.append("contains code")

        if len(context) > 2500:
            score += 0.10
            reasons.append("large retrieved context")

        return score, reasons

    def route(self, query: str, context: str = "") -> RouteDecision:
        score, reasons = self.score(query, context)
        tier = "large" if score >= self.threshold else "small"
        if not reasons:
            reasons = ["short, direct question"]
        return RouteDecision(tier=tier, score=round(score, 3), reasons=reasons)
