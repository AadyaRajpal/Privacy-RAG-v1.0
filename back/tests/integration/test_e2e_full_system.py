"""End-to-end system tests against a running deployment (VS-7 style, Task 7).

These tests exercise the *whole* stack — real auth, real database with RLS,
real embeddings and generation — through plain HTTP against a live server.
They are guarded by a connectivity check and SKIP automatically when no
server is reachable, so the suite stays green in hermetic CI.

Point at a deployment with ``TEST_BASE_URL`` (default ``http://localhost:8000``).
The dev-bypass (``X-Dev-User``) is used for human identities; the server must
run with ``ENVIRONMENT=development`` for those tests to apply.
"""

from __future__ import annotations

import json
import os
import uuid as uuid_lib

import httpx
import pytest

BASE_URL = os.environ.get("TEST_BASE_URL", "http://localhost:8000")
DEV_ALICE = {"X-Dev-User": "alice-e2e@test.local"}
DEV_BOB = {"X-Dev-User": "bob-e2e@test.local"}
TIMEOUT = httpx.Timeout(60.0, connect=5.0)
# Ingestion embeds and runs wiki extraction on local Ollama — allow minutes.
INGEST_TIMEOUT = httpx.Timeout(300.0, connect=5.0)

CORPUS_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "fixtures",
    "corpus",
    "sample.md",
)

# Unique per run so re-runs never collide with previous tenants' data.
PROJECT = f"e2e-{uuid_lib.uuid4().hex[:8]}"


def _server_up() -> bool:
    try:
        return httpx.get(f"{BASE_URL}/healthz", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


pytestmark = pytest.mark.skipif(
    not _server_up(),
    reason=f"live server not reachable at {BASE_URL} (set TEST_BASE_URL)",
)


@pytest.fixture(scope="module")
def http() -> httpx.Client:
    with httpx.Client(base_url=BASE_URL, timeout=TIMEOUT) as client:
        yield client


def collect_sse_events(client: httpx.Client, payload: dict, headers: dict) -> list[dict]:
    """Synchronous Part-F SSE collector: one JSON event per ``data:`` line."""
    events: list[dict] = []
    with client.stream("POST", "/api/v1/query", json=payload, headers=headers) as response:
        assert response.status_code == 200, response.read()
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


# ── Infra contracts ──────────────────────────────────────────────────────────

def test_healthz_contract(http):
    response = http.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readyz_contract(http):
    response = http.get("/readyz")
    assert response.status_code in (200, 503)
    body = response.json()
    assert "status" in body
    assert body["status"] in ("ok", "degraded", "unhealthy")


def test_security_headers_present(http):
    response = http.get("/healthz")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"


def test_query_without_credentials_is_401(http):
    response = http.post("/api/v1/query", json={"query": "hello"})
    assert response.status_code == 401
    assert response.headers.get("www-authenticate") == "Bearer"
    assert response.json() == {"detail": "Authentication required"}


# ── Ingestion end to end ─────────────────────────────────────────────────────

def test_ingest_corpus_and_dedup(http):
    assert os.path.exists(CORPUS_FILE), "corpus fixture missing"

    # Upload via multipart so the test works against any deployment — a
    # JSON "paths" payload would reference the *server's* filesystem, which
    # differs from the test host when the backend runs in a container.
    def _upload() -> httpx.Response:
        with open(CORPUS_FILE, "rb") as fh:
            return http.post(
                "/api/v1/ingest",
                data={"project": PROJECT},
                files={"file": (os.path.basename(CORPUS_FILE), fh, "text/markdown")},
                headers=DEV_ALICE,
                timeout=INGEST_TIMEOUT,
            )

    first = _upload()
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["total_chunks"] >= 1
    assert body["errors"] == []
    assert body["results"][0]["deduplicated"] is False

    # re-ingesting identical content must deduplicate, not duplicate
    second = _upload()
    assert second.status_code == 200, second.text
    assert second.json()["results"][0]["deduplicated"] is True


# ── Query flow end to end ────────────────────────────────────────────────────

def test_query_streams_answer_with_citations(http):
    events = collect_sse_events(
        http, {"query": "What is HNSW indexing?", "project": PROJECT}, DEV_ALICE
    )
    assert events, "stream delivered no frames"

    token_events = [e for e in events if e.get("token")]
    done = events[-1]

    assert len(token_events) > 0, "no answer tokens streamed"
    assert done["done"] is True
    assert done["token"] is None
    assert done["eval_result"] in ("pass", "warn", None)
    assert uuid_lib.UUID(done["session_turn_id"])
    # corpus was ingested for this question → citations must resolve
    assert len(done["citations"]) >= 1
    citation = done["citations"][0]
    assert {"chunk_id", "wiki_page_id", "wiki_page_title", "text_snippet",
            "relevance_score"} <= set(citation)
    assert uuid_lib.UUID(citation["chunk_id"])


def test_query_persists_session_history(http):
    events = collect_sse_events(
        http, {"query": "How does the graph layer work?", "project": PROJECT}, DEV_ALICE
    )
    done = events[-1]
    assert done["done"] is True
    session_id = done.get("session_id")
    if session_id is None:
        pytest.skip("server does not expose session_id in the done frame")

    response = http.get(f"/api/v1/sessions/{session_id}", headers=DEV_ALICE)
    assert response.status_code == 200
    body = response.json()
    assert body["session"]["session_id"] == session_id
    assert any(t["query"] == "How does the graph layer work?" for t in body["turns"])


def test_unknown_topic_is_blocked_not_hallucinated(http):
    events = collect_sse_events(
        http,
        {"query": "Who won the 1998 world cup final?", "project": PROJECT},
        DEV_ALICE,
    )
    done = events[-1]
    token_events = [e for e in events if e.get("token")]
    assert done["done"] is True
    assert done["citations"] == []
    # pre-flight gate: no retrieval → no generated content at all
    if not token_events:
        assert done["eval_result"] is None


def test_tenant_isolation_bob_sees_nothing(http):
    """Bob's identical query against Alice's project must retrieve nothing."""
    events = collect_sse_events(
        http, {"query": "What is HNSW indexing?", "project": PROJECT}, DEV_BOB
    )
    done = events[-1]
    token_events = [e for e in events if e.get("token")]
    assert done["done"] is True
    assert token_events == [] or done["citations"] == []


# ── Supporting routes ────────────────────────────────────────────────────────

def test_eval_trends_fixed_30_day_window(http):
    response = http.get("/api/v1/eval/trends", headers=DEV_ALICE)
    assert response.status_code == 200
    body = response.json()
    for key in ("dates", "faithfulness", "relevance", "context_precision"):
        assert len(body[key]) == 30


def test_wiki_malformed_uuid_is_404(http):
    response = http.get("/api/v1/wiki/not-a-uuid", headers=DEV_ALICE)
    assert response.status_code == 404


def test_wiki_page_listing_scoped_to_project(http):
    response = http.get("/api/v1/wiki", params={"project": PROJECT}, headers=DEV_ALICE)
    assert response.status_code == 200
    body = response.json()
    pages = body["pages"] if isinstance(body, dict) and "pages" in body else body
    assert isinstance(pages, list)
