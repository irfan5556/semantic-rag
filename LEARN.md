# Learning guide: understand the project in a day

Read the code in this order. Each step lists what to look at, the idea behind it, and
something to try yourself.

## 1. Embeddings (`embeddings.py`)
**Idea:** turn text into a vector so similar meaning = nearby vectors. We normalise vectors to length 1, so cosine similarity is just a dot product.
**Try:** in a Python shell, embed two paraphrases and one unrelated sentence; print `a @ b`. Then read `HashingEmbedder` and explain why "cost" and "price" are NOT similar to it but would be with OpenAI embeddings.

## 2. Retrieval (`retriever.py`)
**Idea:** RAG = search your documents first, then give the best chunks to the LLM. Chunks overlap so answers are not cut in half.
**Try:** change `chunk_text(size=...)` and see how the retrieved chunk changes.

## 3. Semantic cache (`cache.py`)  <- the heart of the project
**Idea:** compare the new query vector with all stored query vectors (`matrix @ vector`). Best score >= threshold = hit.
**Know:** TTL (old answers expire), LRU (evict least recently used when full), why a matrix product is fast, when you would switch to FAISS.
**Try:** run the benchmark with `--sweep` and explain the table: why do hit rate and false hits both fall as the threshold rises?

## 4. Router (`router.py`)
**Idea:** most questions are easy. Pay for the big model only when the query looks hard (long, "compare", "explain why", multi-part).
**Try:** add a rule, run `python -m semantic_rag.benchmark`, check router accuracy. Then think about why accuracy on your own labels is optimistic.
**Upgrades:** train a small classifier on labelled queries; or a cascade (small model answers first, escalate if it says it is unsure).

## 5. Service (`service.py`)
**Idea:** the pipeline. Notice that the query is embedded ONCE and reused for the cache lookup and for retrieval, and that cost and latency are recorded for every request.
**Try:** add a print in `ask()` and trace one repeated question through hit and miss paths.

## 6. Benchmark (`benchmark.py`)
**Idea:** claims need measurements. Baseline vs. system on the same workload.
**Know:** why exact repeats flatter the cache (see `perturb`), what a "false hit" is, why p95 improves less than p50, why offline numbers are simulated.

## Interview questions you should be able to answer
1. How does a semantic cache differ from a normal key-value cache?
2. How did you choose the similarity threshold? What happens if it is too low or too high?
3. How do you measure whether the cache returns wrong answers?
4. How does the router decide? How would you improve it? What does a wrong routing cost you?
5. Why is p95 latency improved less than the median?
6. What would you change for 10 million cached queries?
7. How do you invalidate cached answers when documents change?
8. What should never be cached (personal, time-sensitive)? How would you prevent leaking one user's answer to another?
9. What are the limits of your benchmark? What did you not measure?
10. How would you measure answer quality?

## Extensions (pick one after you understand everything)
* Swap the NumPy matrix for FAISS or Chroma.
* Persist the cache to disk / Redis.
* Add a cascade router (small model first, escalate on low confidence).
* Add an LLM-as-judge quality evaluation.
* Add per-user or per-document-version cache keys.
