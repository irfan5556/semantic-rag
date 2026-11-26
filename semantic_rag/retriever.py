"""A tiny in-memory knowledge base: chunk -> embed -> cosine top-k search."""
from __future__ import annotations

import numpy as np

from .embeddings import Embedder


def chunk_text(text: str, size: int = 120, overlap: int = 20) -> list[str]:
    """Split text into overlapping word windows (size/overlap are in words)."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    if len(words) <= size:
        return [text.strip()] if text.strip() else []
    chunks, step = [], size - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


class KnowledgeBase:
    def __init__(self, embedder: Embedder):
        self._embedder = embedder
        self.chunks: list[str] = []
        self._matrix: np.ndarray | None = None

    def add_documents(self, docs: list[str], chunk_size: int = 120, overlap: int = 20) -> None:
        new_chunks = [c for d in docs for c in chunk_text(d, chunk_size, overlap)]
        if not new_chunks:
            return
        vecs = self._embedder.embed(new_chunks)
        self.chunks.extend(new_chunks)
        self._matrix = vecs if self._matrix is None else np.vstack([self._matrix, vecs])

    def search(self, query_vec: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
        if self._matrix is None:
            return []
        scores = self._matrix @ query_vec
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]
