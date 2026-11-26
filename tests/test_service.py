from semantic_rag import build_service


def test_repeat_query_is_served_from_cache_and_is_cheaper():
    svc = build_service("offline")
    first = svc.ask("How do I reset my password?")
    second = svc.ask("How do I reset my password?")
    assert first.source in ("small", "large")
    assert second.source == "cache"
    assert second.answer == first.answer
    assert second.cost_usd < first.cost_usd
    assert second.matched_query == "How do I reset my password?"


def test_unrelated_query_does_not_hit_cache():
    svc = build_service("offline")
    svc.ask("How do I reset my password?")
    other = svc.ask("How do I change my email address?")
    assert other.source != "cache"


def test_router_sends_complex_queries_to_large_model():
    svc = build_service("offline")
    simple = svc.ask("How do I cancel my subscription?")
    hard = svc.ask("Compare the Free, Pro and Team plans in detail and recommend one for a startup")
    assert simple.source == "small"
    assert hard.source == "large"
    assert hard.cost_usd > simple.cost_usd


def test_baseline_mode_always_uses_large_model_and_no_cache():
    svc = build_service("offline", use_cache=False, use_router=False)
    a = svc.ask("How do I cancel my subscription?")
    b = svc.ask("How do I cancel my subscription?")
    assert a.source == b.source == "large"


def test_stats_aggregate():
    svc = build_service("offline")
    svc.ask("How do I reset my password?")
    svc.ask("How do I reset my password?")
    s = svc.stats()
    assert s["requests"] == 2
    assert s["cache_hit_rate"] == 0.5
    assert s["p95_latency_ms"] >= s["p50_latency_ms"]
