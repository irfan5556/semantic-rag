"""FastAPI wrapper.  Run:  uvicorn semantic_rag.api:app --reload

Uses the OpenAI backend when OPENAI_API_KEY is set, otherwise the offline demo backend.
"""
from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .factory import build_service, resolve_backend
from .service import RAGService


class AskRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)


def create_app(service: RAGService | None = None) -> FastAPI:
    svc = service or build_service("auto")
    app = FastAPI(title="Semantic Caching & Cost-Aware Routing RAG")

    @app.get("/")
    def root() -> dict:
        return {
            "name": "Semantic Caching & Cost-Aware Routing RAG API",
            "docs": "/docs",
            "health": "/health",
            "stats": "/stats",
        }

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        r = svc.ask(req.query.strip())
        data = asdict(r)
        data.pop("query")
        return data

    @app.get("/stats")
    def stats() -> dict:
        return svc.stats()

    @app.post("/cache/clear")
    def clear_cache() -> dict:
        svc.cache.clear()
        return {"cleared": True}

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "backend": resolve_backend("auto"), "cache_entries": len(svc.cache)}

    return app


app = create_app()
