"""Helpers that wire up a ready-to-use RAGService (offline or OpenAI backend)."""
from __future__ import annotations

import os

from .config import Config
from .embeddings import HashingEmbedder, OpenAIEmbedder
from .llm import MockLLM, OpenAILLM
from .retriever import KnowledgeBase
from .sample_data import DOCS
from .service import RAGService


def resolve_backend(backend: str = "auto") -> str:
    if backend == "auto":
        return "openai" if os.environ.get("OPENAI_API_KEY") else "offline"
    if backend not in ("offline", "openai"):
        raise ValueError("backend must be 'auto', 'offline' or 'openai'")
    return backend


def build_service(
    backend: str = "auto",
    config: Config | None = None,
    use_cache: bool = True,
    use_router: bool = True,
    docs: list[str] | None = None,
) -> RAGService:
    cfg = config or Config()
    backend = resolve_backend(backend)
    if backend == "openai":
        embedder = OpenAIEmbedder()
        llm = OpenAILLM()
    else:
        embedder = HashingEmbedder()
        llm = MockLLM(large_name=cfg.large_model.name)
    kb = KnowledgeBase(embedder)
    kb.add_documents(docs if docs is not None else DOCS)
    return RAGService(embedder, kb, llm, cfg, use_cache=use_cache, use_router=use_router)
