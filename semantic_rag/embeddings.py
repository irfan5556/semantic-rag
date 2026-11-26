"""Embedding backends.

* HashingEmbedder: offline, deterministic, no API key. Bag of stemmed words +
  bigrams hashed into a fixed-size vector. Good for tests and reproducible
  benchmarks, but it only understands word overlap, not meaning.
* OpenAIEmbedder: real semantic embeddings (needs OPENAI_API_KEY).

Both return L2-normalised vectors, so cosine similarity is a plain dot product.
"""
from __future__ import annotations

import hashlib
import re
from typing import Protocol, Sequence

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a an the is are was were be been being am do does did done to of in on at for
    from by with and or but if then so as it its this that these those i me my we our
    you your can could should would will shall may might please tell about what how
    which who whom whose when where there here s t""".split()
)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def stem(word: str) -> str:
    """Very small suffix stripper (enough to merge plural / -ing / -ed forms)."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def count_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token) used for cost accounting."""
    return max(1, len(text) // 4)


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalised vectors."""
        ...


class HashingEmbedder:
    """Deterministic hashed bag-of-words embedder (no network, no model files)."""

    def __init__(self, dim: int = 1024, bigram_weight: float = 0.5):
        self.dim = dim
        self.bigram_weight = bigram_weight

    @staticmethod
    def _hash(feature: str) -> int:
        # md5 is used for a stable hash across runs (Python's hash() is salted).
        return int.from_bytes(hashlib.md5(feature.encode()).digest()[:8], "little")

    def _embed_one(self, text: str) -> np.ndarray:
        words = [stem(t) for t in tokenize(text) if t not in STOPWORDS]
        vec = np.zeros(self.dim, dtype=np.float32)
        features = [(w, 1.0) for w in words]
        features += [(f"{a}_{b}", self.bigram_weight) for a, b in zip(words, words[1:])]
        for feat, weight in features:
            h = self._hash(feat)
            sign = 1.0 if (h >> 32) & 1 else -1.0
            vec[h % self.dim] += sign * weight
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)


class OpenAIEmbedder:
    """Real semantic embeddings via the OpenAI API."""

    def __init__(self, model: str = "text-embedding-3-small", client=None):
        if client is None:
            from openai import OpenAI  # lazy import: only needed for this backend

            client = OpenAI()
        self._client = client
        self.model = model
        self.dim = 1536 if "small" in model else 3072

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        resp = self._client.embeddings.create(model=self.model, input=list(texts))
        arr = np.array([d.embedding for d in resp.data], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-12, None)
