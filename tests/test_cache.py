import numpy as np
import pytest

from semantic_rag.cache import SemanticCache


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def unit(*v):
    a = np.array(v, dtype=np.float32)
    return a / np.linalg.norm(a)


def test_empty_cache_is_a_miss():
    c = SemanticCache(threshold=0.8)
    entry, score = c.lookup(unit(1, 0, 0))
    assert entry is None and score == 0.0


def test_hit_above_threshold_and_miss_below():
    c = SemanticCache(threshold=0.9)
    c.add("q", unit(1, 0, 0), "answer")
    entry, score = c.lookup(unit(1, 0.1, 0))
    assert entry is not None and entry.answer == "answer" and score > 0.9
    entry, score = c.lookup(unit(0, 1, 0))
    assert entry is None and score < 0.1


def test_returns_best_match_not_first():
    c = SemanticCache(threshold=0.5)
    c.add("a", unit(1, 0, 0), "A")
    c.add("b", unit(0, 1, 0), "B")
    entry, _ = c.lookup(unit(0.1, 1, 0))
    assert entry.answer == "B"


def test_ttl_expiry():
    clock = FakeClock()
    c = SemanticCache(threshold=0.8, ttl_seconds=10, clock=clock)
    c.add("q", unit(1, 0, 0), "A")
    clock.t = 5
    assert c.lookup(unit(1, 0, 0))[0] is not None
    clock.t = 11
    assert c.lookup(unit(1, 0, 0))[0] is None
    assert len(c) == 0


def test_lru_eviction_removes_least_recently_used():
    clock = FakeClock()
    c = SemanticCache(threshold=0.8, ttl_seconds=None, max_entries=2, clock=clock)
    clock.t = 1
    c.add("a", unit(1, 0, 0), "A")
    clock.t = 2
    c.add("b", unit(0, 1, 0), "B")
    clock.t = 3
    c.lookup(unit(1, 0, 0))          # touch a, so b is now least recently used
    clock.t = 4
    c.add("c", unit(0, 0, 1), "C")   # evicts b
    assert c.lookup(unit(0, 1, 0))[0] is None
    assert c.lookup(unit(1, 0, 0))[0] is not None
    assert c.lookup(unit(0, 0, 1))[0] is not None


def test_hit_rate_counter():
    c = SemanticCache(threshold=0.8)
    c.add("q", unit(1, 0, 0), "A")
    c.lookup(unit(1, 0, 0))
    c.lookup(unit(0, 1, 0))
    assert c.hit_rate == 0.5


def test_invalid_threshold():
    with pytest.raises(ValueError):
        SemanticCache(threshold=0)
