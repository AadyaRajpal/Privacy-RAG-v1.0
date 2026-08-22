"""Unit tests — Task 8 (Performance Optimization & Security Verification).

Covers the rate limiter, the hot-question query cache and the router-level
input hardening validators. Integration-level behaviour (429 over HTTP,
cache replay through SSE) lives in ``tests/integration/test_perf_security.py``.
"""

from __future__ import annotations

import time

import pytest
from fastapi import HTTPException

from app.core.rate_limit import SimpleRateLimiter
from app.query.cache import QueryCache

PASS_SCORES = {
    "faithfulness": 0.9,
    "relevance": 0.8,
    "context_precision": 0.7,
    "hallucination_blocked": False,
    "result": "pass",
}

BLOCK_SCORES = {**PASS_SCORES, "result": "block", "hallucination_blocked": True}
WARN_SCORES = {**PASS_SCORES, "result": "warn"}


# ── SimpleRateLimiter ────────────────────────────────────────────────────────

async def test_rate_limiter_allows_up_to_the_limit():
    limiter = SimpleRateLimiter(max_requests=3, window_seconds=60)
    for _ in range(3):
        await limiter.check("user-1")


async def test_rate_limiter_raises_429_with_retry_after():
    limiter = SimpleRateLimiter(max_requests=2, window_seconds=60)
    await limiter.check("user-1")
    await limiter.check("user-1")
    with pytest.raises(HTTPException) as exc_info:
        await limiter.check("user-1")
    assert exc_info.value.status_code == 429
    assert int(exc_info.value.headers["Retry-After"]) >= 1


async def test_rate_limiter_is_per_user():
    limiter = SimpleRateLimiter(max_requests=1, window_seconds=60)
    await limiter.check("user-1")
    # A different identity has its own window.
    await limiter.check("user-2")
    with pytest.raises(HTTPException):
        await limiter.check("user-1")


async def test_rate_limiter_window_expiry_frees_capacity(monkeypatch):
    limiter = SimpleRateLimiter(max_requests=1, window_seconds=60)
    await limiter.check("user-1")
    # Fast-forward the monotonic clock past the window.
    real_monotonic = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: real_monotonic() + 61)
    await limiter.check("user-1")  # no 429 — old timestamp expired


# ── QueryCache ───────────────────────────────────────────────────────────────

async def test_cache_roundtrip_returns_stored_entry():
    cache = QueryCache(ttl_seconds=300, max_entries=10)
    await cache.set(
        query="What is HNSW?",
        user_id="user-1",
        project="corpus",
        answer="HNSW is a graph index.",
        citations=[{"chunk_id": "c1"}],
        eval_scores=PASS_SCORES,
    )
    entry = await cache.get("What is HNSW?", user_id="user-1", project="corpus")
    assert entry is not None
    assert entry["answer"] == "HNSW is a graph index."
    assert entry["citations"] == [{"chunk_id": "c1"}]
    assert entry["eval_scores"]["result"] == "pass"


async def test_cache_never_stores_blocked_or_warned_answers():
    cache = QueryCache(ttl_seconds=300, max_entries=10)
    for scores in (BLOCK_SCORES, WARN_SCORES):
        await cache.set(
            query="q", user_id="user-1", project=None,
            answer="held back", citations=[], eval_scores=scores,
        )
    assert len(cache) == 0
    assert await cache.get("q", user_id="user-1", project=None) is None


async def test_cache_keys_are_tenant_scoped():
    cache = QueryCache(ttl_seconds=300, max_entries=10)
    await cache.set(
        query="shared question", user_id="tenant-a", project=None,
        answer="a's answer", citations=[], eval_scores=PASS_SCORES,
    )
    # Same query, different tenant — must be a miss, never a cross-tenant hit.
    assert await cache.get("shared question", user_id="tenant-b", project=None) is None
    assert await cache.get("shared question", user_id="tenant-a", project=None) is not None


async def test_cache_keys_are_namespace_scoped():
    cache = QueryCache(ttl_seconds=300, max_entries=10)
    await cache.set(
        query="q", user_id="user-1", project="proj-a",
        answer="answer", citations=[], eval_scores=PASS_SCORES,
    )
    assert await cache.get("q", user_id="user-1", project="proj-b") is None


async def test_cache_query_normalisation_is_case_and_whitespace_insensitive():
    cache = QueryCache(ttl_seconds=300, max_entries=10)
    await cache.set(
        query="  What is HNSW? ", user_id="user-1", project=None,
        answer="answer", citations=[], eval_scores=PASS_SCORES,
    )
    assert await cache.get("what is hnsw?", user_id="user-1", project=None) is not None


async def test_cache_ttl_expiry(monkeypatch):
    cache = QueryCache(ttl_seconds=300, max_entries=10)
    await cache.set(
        query="q", user_id="user-1", project=None,
        answer="answer", citations=[], eval_scores=PASS_SCORES,
    )
    real_monotonic = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: real_monotonic() + 301)
    assert await cache.get("q", user_id="user-1", project=None) is None
    assert len(cache) == 0  # expired entry evicted on read


async def test_cache_lru_eviction_at_capacity(monkeypatch):
    cache = QueryCache(ttl_seconds=300, max_entries=2)
    # Deterministic clock so the LRU ordering never ties on identical ticks.
    ticks = iter(float(i) for i in range(100))
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks))
    for i in range(2):
        await cache.set(
            query=f"q{i}", user_id="user-1", project=None,
            answer=f"a{i}", citations=[], eval_scores=PASS_SCORES,
        )
    # Touch q0 so q1 becomes least-recently-used.
    assert await cache.get("q0", user_id="user-1", project=None) is not None
    await cache.set(
        query="q2", user_id="user-1", project=None,
        answer="a2", citations=[], eval_scores=PASS_SCORES,
    )
    assert len(cache) == 2
    assert await cache.get("q1", user_id="user-1", project=None) is None
    assert await cache.get("q0", user_id="user-1", project=None) is not None


async def test_cache_clear_drops_everything():
    cache = QueryCache(ttl_seconds=300, max_entries=10)
    await cache.set(
        query="q", user_id="user-1", project=None,
        answer="answer", citations=[], eval_scores=PASS_SCORES,
    )
    await cache.clear()
    assert len(cache) == 0


# ── Router input hardening ───────────────────────────────────────────────────

def test_project_name_validator_rejects_traversal_and_slashes():
    from app.api.router import _validate_project_name

    for bad in ("../etc", "a/b", "a\\b", "..", ".", "", "x" * 101, "a b", "a:b"):
        with pytest.raises(HTTPException) as exc_info:
            _validate_project_name(bad)
        assert exc_info.value.status_code == 422
        assert exc_info.value.detail == "Invalid request parameters"


def test_project_name_validator_accepts_safe_names():
    from app.api.router import _validate_project_name

    assert _validate_project_name(None) is None
    for good in ("corpus", "proj-1", "a.b_c", "X" * 100):
        assert _validate_project_name(good) == good


def test_query_text_validator_strips_and_bounds():
    from app.api.router import _validate_query_text

    assert _validate_query_text("  hello  ") == "hello"
    for bad in ("", "   ", "x" * 2001):
        with pytest.raises(HTTPException) as exc_info:
            _validate_query_text(bad)
        assert exc_info.value.status_code == 422


def test_ingest_paths_validator_rejects_traversal():
    from app.api.router import _validate_ingest_paths

    assert _validate_ingest_paths(None) is None
    assert _validate_ingest_paths(["docs/a.md", "/abs/path.md"]) == [
        "docs/a.md",
        "/abs/path.md",
    ]
    for bad_paths in (["../etc/passwd"], ["a/../../b.md"], ["a\\..\\b"], [""], ["x\x00y"]):
        with pytest.raises(HTTPException) as exc_info:
            _validate_ingest_paths(bad_paths)
        assert exc_info.value.status_code == 422


def test_ingest_paths_validator_caps_batch_size():
    from app.api.router import _INGEST_MAX_PATHS, _validate_ingest_paths

    with pytest.raises(HTTPException) as exc_info:
        _validate_ingest_paths([f"f{i}.md" for i in range(_INGEST_MAX_PATHS + 1)])
    assert exc_info.value.status_code == 422
