"""Benchmark: baseline (always large model, no cache) vs. the full system.

Run:
    python -m semantic_rag.benchmark --requests 400 --sweep            # offline
    OPENAI_API_KEY=sk-... python -m semantic_rag.benchmark --backend openai --requests 200

Metrics reported: cache hit rate, cache false-hit rate (a hit that returned the
answer of a DIFFERENT question), cost reduction, p50/p95 latency, router accuracy.

IMPORTANT: with the offline backend, token counts are estimated and LLM latency
is SIMULATED, so those numbers show the mechanism but are NOT resume-ready.
Re-run with --backend openai and quote only those results.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .config import Config
from .factory import build_service, resolve_backend
from .router import ComplexityRouter
from .sample_data import INTENTS

INTENT_COMPLEXITY = {iid: c for iid, c, _ in INTENTS}

_PREFIXES = ("", "", "hi, ", "hey ", "quick question: ", "please help: ", "hello, ")
_SUFFIXES = ("", "", "", " thanks", " please", " asap", " thank you")


def perturb(query: str, rng: random.Random) -> str:
    """Make a realistic surface variation of a query: greeting/filler words,
    casing and punctuation changes, and an occasional one-letter typo.
    This stops the benchmark from being dominated by exact string repeats."""
    q = query
    if rng.random() < 0.4:
        q = q.lower()
    if rng.random() < 0.4:
        q = q.rstrip("?.!")
    words = q.split()
    if rng.random() < 0.25:
        long_idx = [i for i, w in enumerate(words) if len(w) > 5]
        if long_idx:
            i = rng.choice(long_idx)
            j = rng.randrange(1, len(words[i]) - 1)
            words[i] = words[i][:j] + words[i][j + 1:]   # drop one letter
    return rng.choice(_PREFIXES) + " ".join(words) + rng.choice(_SUFFIXES)


def make_workload(n: int, seed: int = 7, complex_share: float = 0.25,
                  noise: bool = True) -> list[tuple[str, str]]:
    """Return n (query, intent_id) pairs.

    Popularity is Zipf-like within each complexity class, so a few intents are asked
    often (as in real support traffic) and many are asked rarely. Each request picks a
    random paraphrase and (with noise=True) perturbs it, so most repeats are REWORDED,
    which is what a semantic cache is for. With noise=False, exact repeats dominate.
    """
    rng = random.Random(seed)
    groups: dict[str, list] = {"simple": [], "complex": []}
    for iid, complexity, queries in INTENTS:
        groups[complexity].append((iid, queries))
    for g in groups.values():
        rng.shuffle(g)
    weights = {c: [1.0 / (i + 1) for i in range(len(g))] for c, g in groups.items()}
    workload = []
    for _ in range(n):
        complexity = "complex" if rng.random() < complex_share else "simple"
        iid, queries = rng.choices(groups[complexity], weights=weights[complexity])[0]
        q = rng.choice(queries)
        workload.append((perturb(q, rng) if noise else q, iid))
    return workload


def run_workload(service, workload) -> dict:
    results = [service.ask(q) for q, _ in workload]
    intent_of = {q: iid for q, iid in workload}          # every string that was asked
    hits = [(r, iid) for r, (_, iid) in zip(results, workload) if r.source == "cache"]
    false_hits = sum(1 for r, iid in hits if intent_of.get(r.matched_query) != iid)
    exact_hits = sum(1 for r, _ in hits if r.matched_query == r.query)
    lat = np.array([r.latency_ms for r in results])
    total_cost = sum(r.cost_usd for r in results)
    n = len(results)
    sources: dict[str, int] = {}
    for r in results:
        sources[r.source] = sources.get(r.source, 0) + 1
    return {
        "requests": n,
        "cache_hits": len(hits),
        "exact_repeat_hits": exact_hits,
        "paraphrase_hits": len(hits) - exact_hits,
        "cache_hit_rate": len(hits) / n,
        "false_hits": false_hits,
        "false_hit_rate": (false_hits / len(hits)) if hits else 0.0,
        "wrong_answer_rate": false_hits / n,
        "total_cost_usd": total_cost,
        "p50_latency_ms": float(np.percentile(lat, 50)),
        "p95_latency_ms": float(np.percentile(lat, 95)),
        "by_source": sources,
    }


def router_accuracy(threshold: float) -> dict:
    router = ComplexityRouter(threshold)
    wrong = []
    total = 0
    for iid, complexity, queries in INTENTS:
        expected = "large" if complexity == "complex" else "small"
        for q in queries:
            total += 1
            if router.route(q).tier != expected:
                wrong.append(q)
    return {"accuracy": 1 - len(wrong) / total, "total": total, "misrouted": wrong}


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="auto", choices=["auto", "offline", "openai"])
    ap.add_argument("--requests", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--threshold", type=float, default=Config().similarity_threshold)
    ap.add_argument("--sweep", action="store_true", help="also sweep similarity thresholds")
    ap.add_argument("--no-noise", action="store_true",
                    help="use clean paraphrases only (exact repeats dominate; flatters the cache)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    backend = resolve_backend(args.backend)
    workload = make_workload(args.requests, args.seed, noise=not args.no_noise)
    cfg = Config(similarity_threshold=args.threshold)

    baseline = run_workload(build_service(backend, cfg, use_cache=False, use_router=False), workload)
    system = run_workload(build_service(backend, cfg), workload)
    cost_reduction = 1 - system["total_cost_usd"] / baseline["total_cost_usd"]
    router = router_accuracy(cfg.router_threshold)

    print(f"\nBackend: {backend}   Requests: {args.requests}   Seed: {args.seed}   "
          f"Similarity threshold: {args.threshold}")
    if backend == "offline":
        print("NOTE: offline mode -> simulated LLM latency and estimated tokens. "
              "Do NOT quote these numbers on a resume.\n")
    print(f"{'Metric':<34}{'Baseline':>14}{'System':>14}")
    print("-" * 62)
    print(f"{'Total cost (USD)':<34}{baseline['total_cost_usd']:>14.4f}{system['total_cost_usd']:>14.4f}")
    print(f"{'p50 latency (ms)':<34}{baseline['p50_latency_ms']:>14.1f}{system['p50_latency_ms']:>14.1f}")
    print(f"{'p95 latency (ms)':<34}{baseline['p95_latency_ms']:>14.1f}{system['p95_latency_ms']:>14.1f}")
    print("-" * 62)
    print(f"Cost reduction vs baseline:      {pct(cost_reduction)}")
    print(f"Cache hit rate:                  {pct(system['cache_hit_rate'])} "
          f"({system['cache_hits']}/{system['requests']})")
    print(f"   of which exact repeats:       {system['exact_repeat_hits']}   "
          f"reworded (semantic) hits: {system['paraphrase_hits']}")
    print(f"Cache false-hit rate:            {pct(system['false_hit_rate'])} of hits "
          f"({system['false_hits']} wrong answers, {pct(system['wrong_answer_rate'])} of all requests)")
    print(f"Request mix:                     {system['by_source']}")
    print(f"Router accuracy:                 {pct(router['accuracy'])} on {router['total']} labelled queries "
          f"(optimistic: rules were written by the same person who wrote the queries)")
    for q in router["misrouted"][:5]:
        print(f"   misrouted: {q}")

    report = {"backend": backend, "seed": args.seed, "threshold": args.threshold,
              "baseline": baseline, "system": system,
              "cost_reduction": cost_reduction, "router": router}

    if args.sweep:
        print("\nThreshold sweep (higher threshold = safer but fewer hits)")
        print(f"{'threshold':>10}{'hit rate':>11}{'false hits':>12}{'wrong/all':>11}{'cost saved':>12}")
        sweep = []
        for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
            res = run_workload(build_service(backend, Config(similarity_threshold=t)), workload)
            saved = 1 - res["total_cost_usd"] / baseline["total_cost_usd"]
            sweep.append({"threshold": t, **res, "cost_reduction": saved})
            print(f"{t:>10.2f}{pct(res['cache_hit_rate']):>11}{res['false_hits']:>12}"
                  f"{pct(res['wrong_answer_rate']):>11}{pct(saved):>12}")
        report["sweep"] = sweep

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"benchmark_{backend}.json"
    out_file.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_file}")


if __name__ == "__main__":
    main()
