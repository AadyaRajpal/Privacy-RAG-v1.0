"""Streaming API integration tests — SSE query flow over the full app (Task 7).

Runs the production FastAPI app in-process (ASGI transport) with the real
middleware stack, auth dependency and query agent; persistence and Ollama
are faked per ``conftest.py``. Covers the Part-F SSE contract, the blocked
path, error degradation, validation masking and tenant scoping.
"""

from __future__ import annotations

import uuid as uuid_lib

import pytest

from tests.integration.conftest import (
    ALICE_HEADERS,
    BOB_HEADERS,
    SERVICE_HEADERS,
    collect_sse_events,
)


@pytest.fixture(autouse=True)
def _clean_rate_limit_state():
    """The limiters are process-wide singletons — several tests here ingest
    as the same dev user, so reset around every test to stay under the
    5-per-60s budget regardless of execution order."""
    import app.api.router as router_module

    router_module.ingest_limiter._timestamps.clear()
    router_module.query_limiter._timestamps.clear()
    yield
    router_module.ingest_limiter._timestamps.clear()
    router_module.query_limiter._timestamps.clear()


# ── Health + hardening ───────────────────────────────────────────────────────

async def test_healthz_public_and_healthy(client):
    response = await client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"


# ── Auth gate at the HTTP boundary ───────────────────────────────────────────

async def test_query_requires_credentials(client):
    response = await client.post("/api/v1/query", json={"query": "hello"})
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.json() == {"detail": "Authentication required"}


async def test_service_token_forbidden_on_query_route(client):
    response = await client.post(
        "/api/v1/query", json={"query": "hello"}, headers=SERVICE_HEADERS
    )
    assert response.status_code == 403
    assert response.json() == {"detail": "Access denied"}


async def test_ingest_accepts_service_token(client, monkeypatch, sample_md_path):
    """POST /api/v1/ingest is the one service-token-allowed route."""
    import uuid as uuid

    import app.auth.jwt as jwt_module
    from app.database.repository import AuthenticatedUser

    async def fake_service_validation(client_id, client_secret):
        assert client_id == "svc-client-id"
        return AuthenticatedUser(
            user_id=str(uuid.uuid4()),
            email="svc@integration.test",
            is_service_account=True,
        )

    monkeypatch.setattr(jwt_module, "validate_service_token", fake_service_validation)
    response = await client.post(
        "/api/v1/ingest",
        json={"project": "svc-corpus", "paths": [sample_md_path]},
        headers=SERVICE_HEADERS,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["total_chunks"] > 0
    assert body["errors"] == []


# ── SSE query contract ───────────────────────────────────────────────────────

async def test_query_streams_contract_shaped_sse(client, store):
    events = await collect_sse_events(
        client, {"query": "What is HNSW indexing?", "project": "corpus"}, ALICE_HEADERS
    )
    assert events, "stream delivered no frames"

    token_events = [e for e in events if e.get("token")]
    done = events[-1]

    # every frame carries the QueryAnswerChunk contract keys
    for event in events:
        assert "done" in event
        assert isinstance(event.get("citations"), list)

    assert len(token_events) == 3  # scripted generation tokens
    assert done["done"] is True
    assert done["token"] is None
    assert done["eval_result"] == "pass"
    assert uuid_lib.UUID(done["session_turn_id"])
    assert len(done["citations"]) >= 1
    citation = done["citations"][0]
    assert {"chunk_id", "wiki_page_id", "wiki_page_title", "text_snippet",
            "relevance_score"} <= set(citation)
    # the citation references a chunk the answer actually cited
    assert citation["chunk_id"] == store.search_rows[0].chunk_id if store.search_rows else True


async def test_query_turn_and_eval_log_persisted(client, store):
    await collect_sse_events(client, {"query": "How does HNSW work?"}, ALICE_HEADERS)
    assert len(store.turns) == 1
    turn = store.turns[0]
    assert turn.query == "How does HNSW work?"
    assert "HNSW" in turn.answer
    assert store.eval_logs[-1]["log_type"] == "query_eval"
    assert store.eval_logs[-1]["result"] == "pass"
    assert store.eval_logs[-1]["turn_id"] == turn.turn_id


async def test_blocked_query_streams_zero_tokens(client, store):
    """Pre-flight gate: empty retrieval → no generation, no citations."""
    store.search_rows = []
    events = await collect_sse_events(
        client, {"query": "What is the weather in Tokyo?"}, ALICE_HEADERS
    )
    token_events = [e for e in events if e.get("token")]
    done = events[-1]
    assert token_events == []
    assert done["done"] is True
    assert done["citations"] == []
    assert done["eval_result"] is None


async def test_judge_block_emits_zero_token_frames(client, store, monkeypatch):
    """F — a BLOCK verdict from the L12 gate must prevent delivery: even
    though generation ran, the SSE stream carries ZERO token frames and the
    terminal frame reports eval_result=block with no citations."""
    from app.eval.judge import LLMJudge

    async def flagging_judge(self, query, answer, contexts):
        return (
            '{"faithfulness": 0.9, "relevance": 0.9, '
            '"context_precision": 0.9, "hallucination": true}'
        )

    monkeypatch.setattr(LLMJudge, "judge", flagging_judge)
    events = await collect_sse_events(
        client,
        # unique query — an earlier test caches the identical "HNSW indexing?"
        # question under the same dev user (pass-only hot-question cache).
        {"query": "What is HNSW indexing? (judge block)", "project": "corpus"},
        ALICE_HEADERS,
    )
    token_events = [e for e in events if e.get("token")]
    done = events[-1]
    assert token_events == []
    assert done["done"] is True
    assert done["token"] is None
    assert done["eval_result"] == "block"
    assert done["citations"] == []


async def test_search_outage_yields_terminal_error_frame(client, store):
    """An embedding failure surfaces as a structured terminal error — the
    stream still terminates cleanly with done=True."""

    from app.ingestion.pipeline import EmbeddingService

    async def broken_embed(self, text):
        raise ConnectionError("ollama down")

    # override the conftest double for this scenario
    EmbeddingService.embed = broken_embed  # monkeypatch undo via fixture teardown
    try:
        events = await collect_sse_events(client, {"query": "anything"}, ALICE_HEADERS)
    finally:
        from tests.integration.conftest import EMBEDDING_DIM

        async def fake_embed(self, text):
            return [1.0 / EMBEDDING_DIM] * EMBEDDING_DIM

        EmbeddingService.embed = fake_embed  # type: ignore[method-assign]

    done = events[-1]
    assert done["done"] is True
    assert done["error"].startswith("Retrieval failed")
    assert done["citations"] == []
    assert done["session_turn_id"] is None


async def test_empty_query_rejected_with_masked_422(client):
    response = await client.post(
        "/api/v1/query", json={"query": ""}, headers=ALICE_HEADERS
    )
    assert response.status_code == 422
    # internal validation details must never leak
    assert response.json() == {"detail": "Invalid request parameters"}


# ── Wiki + session + eval routes ─────────────────────────────────────────────

async def test_wiki_page_roundtrip_and_tenant_isolation(client, store, sample_md_path):
    # Alice ingests → the pipeline creates a wiki page under her tenant
    response = await client.post(
        "/api/v1/ingest",
        json={"project": "corpus", "paths": [sample_md_path]},
        headers=ALICE_HEADERS,
    )
    assert response.status_code == 200
    assert store.wiki_pages, "ingestion must produce at least one wiki page"

    from tests.fakes import WikiPage

    page_id = str(uuid_lib.uuid4())
    alice_id = next(owner for owner, _ in store.wiki_pages.values())
    store.wiki_pages[page_id] = (
        alice_id,
        WikiPage(
            page_id=page_id,
            title="HNSW",
            content="graph index",
            project="corpus",
            source_document_id="",
            created_at="2026-01-01T00:00:00+00:00",
        ),
    )

    owner_response = await client.get(f"/api/v1/wiki/{page_id}", headers=ALICE_HEADERS)
    assert owner_response.status_code == 200
    assert owner_response.json()["title"] == "HNSW"

    # Bob cannot read Alice's page — indistinguishable from missing
    foreign_response = await client.get(f"/api/v1/wiki/{page_id}", headers=BOB_HEADERS)
    assert foreign_response.status_code == 404
    assert foreign_response.json()["detail"] == "Page not found"


async def test_wiki_malformed_uuid_is_404_not_500(client):
    response = await client.get("/api/v1/wiki/not-a-uuid", headers=ALICE_HEADERS)
    assert response.status_code == 404


async def test_session_endpoint_returns_history(client, store):
    await collect_sse_events(client, {"query": "first question"}, ALICE_HEADERS)
    session_id = next(
        sid for sid, (owner, _) in store.sessions.items() if store.turns
    )
    response = await client.get(
        f"/api/v1/sessions/{session_id}", headers=ALICE_HEADERS
    )
    assert response.status_code == 200
    body = response.json()
    assert body["session"]["session_id"] == session_id
    assert len(body["turns"]) == 1
    assert body["turns"][0]["query"] == "first question"


async def test_session_foreign_access_is_404(client, store):
    await collect_sse_events(client, {"query": "alice only"}, ALICE_HEADERS)
    session_id = next(iter(store.sessions))
    response = await client.get(
        f"/api/v1/sessions/{session_id}", headers=BOB_HEADERS
    )
    assert response.status_code == 404


async def test_eval_trends_returns_fixed_window(client):
    response = await client.get("/api/v1/eval/trends", headers=ALICE_HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert len(body["dates"]) == 30
    assert len(body["faithfulness"]) == 30
    assert len(body["relevance"]) == 30
    assert len(body["context_precision"]) == 30


async def test_eval_drilldown_missing_is_404(client):
    response = await client.get(
        f"/api/v1/eval/query/{uuid_lib.uuid4()}", headers=ALICE_HEADERS
    )
    assert response.status_code == 404


# ── Ingestion through the API ────────────────────────────────────────────────

async def test_ingest_batch_response_contract(client, sample_md_path):
    response = await client.post(
        "/api/v1/ingest",
        json={"project": "corpus", "paths": [sample_md_path]},
        headers=ALICE_HEADERS,
    )
    assert response.status_code == 200
    body = response.json()
    assert {"results", "total_chunks", "total_duration_ms", "errors"} <= set(body)
    assert body["errors"] == []
    assert body["total_chunks"] >= 1
    result = body["results"][0]
    assert result["deduplicated"] is False
    assert uuid_lib.UUID(result["document_id"])


async def test_ingest_resolves_bare_filenames_from_browser_upload(
    client, monkeypatch, sample_md_path, tmp_path
):
    """The browser UI sends bare filenames in IngestRequest.paths — they
    must resolve against INGEST_BASE_DIR/<project>, not the backend CWD
    (regression: previously produced 'file not found: <filename>')."""
    import shutil

    from app.core.config import settings

    base_dir = tmp_path / "corpus"
    project_dir = base_dir / "wiki"
    project_dir.mkdir(parents=True)
    shutil.copy(sample_md_path, project_dir / "sample.md")
    monkeypatch.setattr(settings, "INGEST_BASE_DIR", str(base_dir))

    response = await client.post(
        "/api/v1/ingest",
        json={"project": "wiki", "paths": ["sample.md"]},
        headers=ALICE_HEADERS,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["errors"] == []
    assert body["total_chunks"] >= 1


async def test_ingest_multipart_browser_upload(client, monkeypatch, sample_md_path, tmp_path):
    """Browser uploads arrive as multipart/form-data — the endpoint persists
    the bytes under INGEST_BASE_DIR/<project> and ingests them."""
    from pathlib import Path

    from app.core.config import settings

    base_dir = tmp_path / "corpus"
    monkeypatch.setattr(settings, "INGEST_BASE_DIR", str(base_dir))
    content = Path(sample_md_path).read_bytes()

    response = await client.post(
        "/api/v1/ingest",
        data={"project": "uploads", "force": "false"},
        files={"files": ("sample.md", content, "text/markdown")},
        headers=ALICE_HEADERS,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["errors"] == []
    assert body["total_chunks"] >= 1
    assert (base_dir / "uploads" / "sample.md").is_file()


async def test_ingest_multipart_requires_project(client, tmp_path):
    """A multipart upload without a project namespace is a clean 422."""
    response = await client.post(
        "/api/v1/ingest",
        files={"files": ("note.md", b"# hi", "text/markdown")},
        headers=ALICE_HEADERS,
    )
    assert response.status_code == 422


async def test_ingest_collects_per_file_errors(client, sample_md_path, tmp_path):
    missing = str(tmp_path / "ghost.md")
    response = await client.post(
        "/api/v1/ingest",
        json={"project": "corpus", "paths": [sample_md_path, missing]},
        headers=ALICE_HEADERS,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total_chunks"] >= 1  # the good file still landed
    assert len(body["errors"]) == 1
    assert missing in body["errors"][0]
