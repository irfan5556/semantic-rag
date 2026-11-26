"""Central configuration for the semantic-cache + cost-aware-routing RAG service."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    """Pricing and (simulated) speed profile for one LLM tier.

    Prices are USD per 1,000 tokens. The defaults below are ILLUSTRATIVE
    placeholders: replace them with your provider's current price sheet
    before quoting any cost number.

    base_latency_ms / per_token_ms are only used by MockLLM. With the real
    OpenAI backend, latency is measured, not simulated.
    """

    name: str
    input_per_1k: float
    output_per_1k: float
    base_latency_ms: float = 400.0
    per_token_ms: float = 8.0


SMALL_MODEL = ModelSpec(
    name="gpt-4o-mini",
    input_per_1k=0.00015,
    output_per_1k=0.0006,
    base_latency_ms=250.0,
    per_token_ms=4.0,
)

LARGE_MODEL = ModelSpec(
    name="gpt-4o",
    input_per_1k=0.0025,
    output_per_1k=0.0100,
    base_latency_ms=700.0,
    per_token_ms=12.0,
)


@dataclass
class Config:
    # --- semantic cache ---
    similarity_threshold: float = 0.80   # cosine similarity needed for a cache hit
    cache_ttl_seconds: float | None = 3600.0
    cache_max_entries: int = 10_000

    # --- router ---
    router_threshold: float = 0.45       # complexity score >= this -> large model

    # --- retrieval ---
    top_k: int = 3

    # --- models ---
    small_model: ModelSpec = field(default_factory=lambda: SMALL_MODEL)
    large_model: ModelSpec = field(default_factory=lambda: LARGE_MODEL)

    # --- embeddings (illustrative price, USD per 1k tokens) ---
    embedding_per_1k: float = 0.00002
