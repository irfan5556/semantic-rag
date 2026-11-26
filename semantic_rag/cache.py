"""Semantic cache: return a stored answer when a new query is close enough in
embedding space to one we have already answered."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class CacheEntry:
    query: str
    answer: str
    embedding: np.ndarray
    created_at: float
    last_used: float
    hits: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


class SemanticCache:
    """In-memory cosine-similarity cache with TTL and LRU eviction.

    Embeddings must be L2-normalised, so similarity is a dot product.
    Lookup is a single matrix-vector product, which is fast up to roughly
    100k entries; beyond that, swap the matrix for FAISS / a vector DB
    (the lookup/add interface stays the same).
    """

    def __init__(
        self,
        threshold: float = 0.80,
        ttl_seconds: float | None = 3600.0,
        max_entries: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ):
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._clock = clock
        self._entries: list[CacheEntry] = []
        self._matrix: np.ndarray | None = None  # rebuilt lazily when entries change
        self.lookups = 0
        self.hits = 0

    def __len__(self) -> int:
        return len(self._entries)

    # ------------------------------------------------------------------ helpers
    def _matrix_view(self) -> np.ndarray:
        if self._matrix is None:
            self._matrix = np.vstack([e.embedding for e in self._entries])
        return self._matrix

    def _evict_expired(self) -> None:
        if self.ttl_seconds is None or not self._entries:
            return
        now = self._clock()
        kept = [e for e in self._entries if now - e.created_at <= self.ttl_seconds]
        if len(kept) != len(self._entries):
            self._entries = kept
            self._matrix = None

    # --------------------------------------------------------------- public API
    def lookup(self, embedding: np.ndarray) -> tuple[CacheEntry | None, float]:
        """Return (entry, similarity). entry is None on a miss; similarity is the
        best score found (0.0 if the cache is empty), useful for threshold tuning."""
        self.lookups += 1
        self._evict_expired()
        if not self._entries:
            return None, 0.0
        scores = self._matrix_view() @ embedding
        best = int(np.argmax(scores))
        score = float(scores[best])
        if score >= self.threshold:
            entry = self._entries[best]
            entry.hits += 1
            entry.last_used = self._clock()
            self.hits += 1
            return entry, score
        return None, score

    def add(self, query: str, embedding: np.ndarray, answer: str, **meta: Any) -> CacheEntry:
        now = self._clock()
        entry = CacheEntry(query, answer, embedding, now, now, meta=dict(meta))
        self._entries.append(entry)
        self._matrix = None
        if len(self._entries) > self.max_entries:
            lru = min(range(len(self._entries)), key=lambda i: self._entries[i].last_used)
            self._entries.pop(lru)
        return entry

    def clear(self) -> None:
        self._entries.clear()
        self._matrix = None

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0
