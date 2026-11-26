# Semantic Caching & Cost-Aware Routing RAG

A RAG backend that cuts LLM cost and latency in two ways:

1. **Semantic cache** – if a new question is close enough (cosine similarity of embeddings) to one already answered, return the stored answer and skip the LLM.
2. **Cost-aware router** – on a cache miss, send simple questions to a small model and only complex ones to a large model.

```
query -> embed -> cache lookup -- hit ------------------------> cached answer
                       |
                      miss
                       v
                retrieve top-k chunks -> router -> small model | large model
                                                        |
                                         store answer in cache -> answer
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest                                   # 17 tests
python -m semantic_rag.benchmark --sweep           # offline benchmark (no API key)
uvicorn semantic_rag.api:app --reload              # API on http://127.0.0.1:8000/docs
```

Offline mode needs no API key: it uses a hashed bag-of-words embedder and a mock LLM.
With `OPENAI_API_KEY` set, the same code uses OpenAI embeddings and chat models:

```bash
export OPENAI_API_KEY=sk-...
python -m semantic_rag.benchmark --backend openai --requests 200 --sweep
```

API example:

```bash
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"query": "How do I reset my password?"}'
# -> {"answer": "...", "source": "small" | "large" | "cache", "cost_usd": ..., "latency_ms": ..., ...}
curl localhost:8000/stats
```

## Project layout

| File | Purpose |
|---|---|
| `semantic_rag/embeddings.py` | `HashingEmbedder` (offline) and `OpenAIEmbedder` |
| `semantic_rag/cache.py` | `SemanticCache`: cosine lookup, threshold, TTL, LRU eviction |
| `semantic_rag/router.py` | `ComplexityRouter`: rule-based scoring with readable reasons |
| `semantic_rag/retriever.py` | Chunking + in-memory vector search |
| `semantic_rag/llm.py` | `OpenAILLM` and `MockLLM`, plus cost accounting |
| `semantic_rag/service.py` | `RAGService`: the full pipeline and stats |
| `semantic_rag/benchmark.py` | Baseline vs. system benchmark and threshold sweep |
| `semantic_rag/api.py` | FastAPI: `/ask`, `/stats`, `/health`, `/cache/clear` |
| `semantic_rag/sample_data.py` | Demo knowledge base + 80 labelled queries (20 intents x 4 paraphrases) |
| `tests/` | 17 pytest tests |

## How the benchmark works

* **Baseline:** RAG with no cache, every query sent to the large model.
* **System:** semantic cache + router.
* **Workload:** 400 requests drawn Zipf-style from 20 intents (a few popular, many rare), each a random paraphrase with realistic noise (greetings, typos, casing). Seeded, so runs are reproducible.
* **Cache false hit:** a hit whose cached question belongs to a *different* intent than the new question, i.e. a wrong answer served from cache.

Offline run (400 requests, threshold 0.80) for reference, **simulated, not for your resume**:

| Metric | Baseline | System |
|---|---|---|
| Cache hit rate | n/a | 51.7% (197 of the 207 hits are reworded, not exact, repeats) |
| False-hit rate | n/a | 0% of hits |
| p50 latency | ~3.7 s | ~0.4 ms |
| p95 latency | ~4.4 s | ~3.4 s |

Offline mode uses **estimated tokens and simulated LLM latency**, so cost and latency here show the mechanism, not real-world savings. The p95 improves much less than p50 because with about 48% misses, the slowest 5% of requests are cache misses.

Threshold sweep (offline): hit rate falls from 85% to 23% as the threshold rises from 0.4 to 0.95, and false hits appear only below ~0.5. This is the key trade-off the project demonstrates.

## Before you put numbers on a resume

1. Run `--backend openai` with your own key and a larger, more realistic query set (your own docs/FAQ, real user-style paraphrases).
2. Replace the placeholder prices in `config.py` with your provider's current prices.
3. Quote only measured numbers, and say what they were measured on (e.g. "on a 400-request synthetic support workload").
4. Answer quality is not measured automatically. Grade 50-100 answers manually or with an LLM judge before claiming "quality maintained".

## Known limitations (good to know for interviews)

* In-memory cache and vector search (NumPy). Fine to ~100k entries; use FAISS/Qdrant/Redis beyond that.
* The cache key is the query only. In production, include user/tenant, document version and prompt version, or you may serve one user's answer to another.
* Rule-based router, tuned on the same data it is tested on, so its accuracy is optimistic.
* Not thread-safe; use a lock or an external store for multi-worker deployments.
* `HashingEmbedder` matches shared words, not meaning ("cost" vs. "price"). OpenAI embeddings handle synonyms.
