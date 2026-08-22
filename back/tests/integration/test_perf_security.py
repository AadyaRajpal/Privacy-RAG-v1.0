"""Integration tests — Task 8 (Performance Optimization & Security Verification).

Runs the real app over ASGI (faked persistence + deterministic Ollama
doubles from ``conftest``) to verify rate limiting, the hot-question
cache replay path and response sanitisation end to end.
"""

from __future__ import annotations

import json

import pytest

from app.core.rate_limit import SimpleRateLimiter
from app.query.cache import query_cache
from tests.integration.conftest import ALICE_HEADERS, BOB_HEADERS

FORBIDDEN_RESPONSE_PATTERNS = [
    "Traceback",
    "asyncpg",
    "sqlalchemy",
    "psycopg",
    "/app/",
    "/usr/lib/",
    "SECRET",
    "PASSWORD",
]


@pytest.fixture(autouse=True)
def _clean_perf_state():
    """The limiters and the query cache are process-wide singletons —
    reset them around every test so runs are order-independent."""
    import app.api.router as router_module

    original_limiter = router_module.query_limiter
    query_cache._entries.clear()
    router_module.query_limiter._timestamps.clear()
    router_module.ingest_limiter._timestamps.clear()
    yield
    router_module.query_limiter = original_limiter
    query_cache._entries.clear()


# ── Rate limiting over HTTP ──────────────────────────────────────────────────

async def test_query_rate_limit_returns_429_with_retry_after(client, monkeypatch):
    import app.api.router as router_module

    monkeypatch.setattr(
        router_module,
        "query_limiter",
        SimpleRateLimiter(max_requests=2, window_seconds=60, endpoint="query"),
    )
    for i in range(2):
        response = await client.post(
            "/api/v1/query", json={"query": f"rate limited q{i}"}, headers=ALICE_HEADERS
        )
        assert response.status_code == 200

    response = await client.post(
        "/api/v1/query", json={"query": "one too many"}, headers=ALICE_HEADERS
    )
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) >= 1
    assert "Rate limit exceeded" in response.text


async def test_rate_limit_is_scoped_per_identity(client, monkeypatch):
    import app.api.router as router_module

    monkeypatch.setattr(
        router_module,
        "query_limiter",
        SimpleRateLimiter(max_requests=1, window_seconds=60, endpoint="query"),
    )
    first = await client.post(
        "/api/v1/query", json={"query": "alice question"}, headers=ALICE_HEADERS
    )
    assert first.status_code == 200
    # Bob has his own window — Alice's exhaustion must not affect him.
    second = await client.post(
        "/api/v1/query", json={"query": "bob question"}, headers=BOB_HEADERS
    )
    assert second.status_code == 200


# ── Hot-question cache over SSE ──────────────────────────────────────────────

async def test_repeated_query_is_served_from_cache(client, store, collect_sse):
    payload = {"query": "What is HNSW indexing?", "project": "corpus"}
    first = await collect_sse(client, payload, ALICE_HEADERS)
    first_answer = "".join(e["token"] for e in first if e.get("token"))
    assert first[-1]["done"] is True
    assert first[-1]["eval_result"] == "pass"
    assert len(store.eval_logs) == 1

    second = await collect_sse(client, payload, ALICE_HEADERS)
    second_answer = "".join(e["token"] for e in second if e.get("token"))

    # Identical answer, replayed as a single frame (no generation round-trip).
    assert second_answer == first_answer
    assert second[-1]["done"] is True
    assert second[-1]["eval_result"] == "pass"
    assert second[-1]["citations"] == first[-1]["citations"]
    # Conversation history keeps both turns; eval metrics count once only.
    assert len(store.turns) == 2
    assert len(store.eval_logs) == 1


async def test_cache_is_never_cross_tenant(client, store, collect_sse):
    payload = {"query": "tenant isolated question", "project": "corpus"}
    await collect_sse(client, payload, ALICE_HEADERS)
    assert len(store.eval_logs) == 1

    # Bob asks the same question — he must run the full pipeline, not
    # receive Alice's cached answer.
    events = await collect_sse(client, payload, BOB_HEADERS)
    assert events[-1]["done"] is True
    assert len(store.eval_logs) == 2


async def test_ingest_clears_the_query_cache(client, store, collect_sse, sample_md_path):
    payload = {"query": "What is HNSW indexing?", "project": "corpus"}
    await collect_sse(client, payload, ALICE_HEADERS)
    assert len(query_cache) == 1

    response = await client.post(
        "/api/v1/ingest",
        json={"project": "corpus", "paths": [sample_md_path]},
        headers=ALICE_HEADERS,
    )
    assert response.status_code == 200
    # Corpus changed — stale answers are dropped rather than served.
    assert len(query_cache) == 0


# ── Input hardening over HTTP ────────────────────────────────────────────────

async def test_ingest_rejects_traversal_paths_with_422(client):
    response = await client.post(
        "/api/v1/ingest",
        json={"project": "corpus", "paths": ["../../etc/passwd"]},
        headers=ALICE_HEADERS,
    )
    assert response.status_code == 422
    assert response.json()["detail"] == "Invalid request parameters"


async def test_ingest_rejects_hostile_project_names_with_422(client):
    for project in ("../escape", "a/b", "x" * 101):
        response = await client.post(
            "/api/v1/ingest", json={"project": project}, headers=ALICE_HEADERS
        )
        assert response.status_code == 422, project


async def test_query_rejects_whitespace_query_with_422(client):
    response = await client.post(
        "/api/v1/query", json={"query": "    "}, headers=ALICE_HEADERS
    )
    assert response.status_code == 422


# ── Error response sanitisation ──────────────────────────────────────────────

async def test_no_internal_info_in_error_responses(client):
    payloads = [
        {"query": None},
        {"query": "x" * 10001},
        {},
        {"sql": "DROP TABLE chunks; --"},
    ]
    for payload in payloads:
        response = await client.post(
            "/api/v1/query", json=payload, headers=ALICE_HEADERS
        )
        assert response.status_code in (400, 422), payload
        body = response.text
        for pattern in FORBIDDEN_RESPONSE_PATTERNS:
            assert pattern.lower() not in body.lower(), (
                f"Internal info {pattern!r} leaked for payload: {payload}"
            )
        detail = json.loads(body)["detail"]
        assert len(detail) <= 200
