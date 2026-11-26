"""RAGService: ties embedding, cache, retrieval, routing and generation together.

Flow for each query:
    embed -> cache lookup -> HIT: return stored answer
                          -> MISS: retrieve top-k -> route -> generate -> store
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .cache import SemanticCache
from .config import Config
from .embeddings import Embedder, count_tokens
from .llm import LLM
from .retriever import KnowledgeBase
from .router import ComplexityRouter


@dataclass
class RAGResult:
    query: str
    answer: str
    source: str            # "cache" | "small" | "large"
    cost_usd: float
    latency_ms: float
    cache_score: float     # best similarity found in the cache (even on a miss)
    route_score: float | None = None
    route_reasons: list[str] | None = None
    matched_query: str | None = None   # the cached query that produced a hit
    input_tokens: int = 0
    output_tokens: int = 0


def build_prompt(query: str, contexts: list[str]) -> str:
    context_block = "\n".join(f"- {c}" for c in contexts)
    return f"Context:\n{context_block}\n\nQuestion: {query}\nAnswer:"


class RAGService:
    """Not thread-safe (the cache and history are plain in-memory structures)."""

    def __init__(
        self,
        embedder: Embedder,
        kb: KnowledgeBase,
        llm: LLM,
        config: Config | None = None,
        use_cache: bool = True,
        use_router: bool = True,
    ):
        self.cfg = config or Config()
        self.embedder = embedder
        self.kb = kb
        self.llm = llm
        self.use_cache = use_cache
        self.use_router = use_router
        self.cache = SemanticCache(
            threshold=self.cfg.similarity_threshold,
            ttl_seconds=self.cfg.cache_ttl_seconds,
            max_entries=self.cfg.cache_max_entries,
        )
        self.router = ComplexityRouter(threshold=self.cfg.router_threshold)
        self.history: list[RAGResult] = []

    def ask(self, query: str) -> RAGResult:
        t0 = time.perf_counter()
        vec = self.embedder.embed([query])[0]
        embed_cost = count_tokens(query) * self.cfg.embedding_per_1k / 1000.0

        # 1) semantic cache
        cache_score = 0.0
        if self.use_cache:
            entry, cache_score = self.cache.lookup(vec)
            if entry is not None:
                result = RAGResult(
                    query=query,
                    answer=entry.answer,
                    source="cache",
                    cost_usd=embed_cost,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    cache_score=cache_score,
                    matched_query=entry.query,
                )
                self.history.append(result)
                return result

        # 2) retrieve
        hits = self.kb.search(vec, k=self.cfg.top_k)
        contexts = [c for c, _ in hits]

        # 3) route
        if self.use_router:
            decision = self.router.route(query, context=" ".join(contexts))
            tier, route_score, reasons = decision.tier, decision.score, decision.reasons
        else:
            tier, route_score, reasons = "large", None, ["router disabled"]
        spec = self.cfg.large_model if tier == "large" else self.cfg.small_model

        # 4) generate
        prompt = build_prompt(query, contexts)
        overhead_ms = (time.perf_counter() - t0) * 1000.0
        resp = self.llm.generate(prompt, spec)

        # 5) store for next time
        if self.use_cache:
            self.cache.add(query, vec, resp.text, model=resp.model)

        result = RAGResult(
            query=query,
            answer=resp.text,
            source=tier,
            cost_usd=embed_cost + resp.cost_usd,
            latency_ms=overhead_ms + resp.latency_ms,
            cache_score=cache_score,
            route_score=route_score,
            route_reasons=reasons,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
        )
        self.history.append(result)
        return result

    def stats(self) -> dict:
        h = self.history
        if not h:
            return {"requests": 0, "cache_hit_rate": 0.0, "total_cost_usd": 0.0,
                    "avg_cost_usd": 0.0, "p50_latency_ms": 0.0, "p95_latency_ms": 0.0,
                    "by_source": {}}
        lat = np.array([r.latency_ms for r in h])
        cost = sum(r.cost_usd for r in h)
        by_source = Counter(r.source for r in h)
        return {
            "requests": len(h),
            "cache_hit_rate": by_source.get("cache", 0) / len(h),
            "total_cost_usd": cost,
            "avg_cost_usd": cost / len(h),
            "p50_latency_ms": float(np.percentile(lat, 50)),
            "p95_latency_ms": float(np.percentile(lat, 95)),
            "by_source": dict(by_source),
        }
