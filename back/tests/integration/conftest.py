"""Integration-suite fixtures — full FastAPI app over ASGI (Task 7).

The real application (middleware stack, exception handlers, router, query
agent) runs in-process via ``httpx.ASGITransport``. Only the persistence
boundary is faked: the auth dependency still executes for every request,
and the returned repository is an in-memory tenant-scoped double. Ollama
calls are replaced by deterministic doubles so no local model is required.
"""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi import Request

from app.auth.jwt import authenticate_request
from app.core.dependencies import get_repo, get_repo_or_service
from app.eval.judge import LLMJudge
from app.ingestion.pipeline import EMBEDDING_DIM, EmbeddingService
from app.query.agent import GenerationService
from tests.fakes import FakeRepository, FakeStore

DEV_USER_ALICE = "alice@integration.test"
DEV_USER_BOB = "bob@integration.test"
ALICE_HEADERS = {"X-Dev-User": DEV_USER_ALICE}
BOB_HEADERS = {"X-Dev-User": DEV_USER_BOB}
SERVICE_HEADERS = {
    "CF-Access-Client-Id": "svc-client-id",
    "CF-Access-Client-Secret": "svc-client-secret",
}


@pytest.fixture
def store() -> FakeStore:
    return FakeStore()


@pytest.fixture
def app(store, monkeypatch):
    """The production app with a faked persistence boundary.

    The override re-runs the real ``authenticate_request`` dependency so
    auth failures still surface; only the database session is replaced.
    """
    from app.main import create_app

    application = create_app()

    async def repo_override(request: Request):
        user = await authenticate_request(request)
        return FakeRepository(user.user_id, store)

    application.dependency_overrides[get_repo] = repo_override
    application.dependency_overrides[get_repo_or_service] = repo_override

    # Deterministic local-LLM doubles (no Ollama on the box).
    async def fake_embed(self, text: str) -> list[float]:
        return [1.0 / EMBEDDING_DIM] * EMBEDDING_DIM

    async def fake_generate_stream(
        self, query, retrieved_chunks, session_turn_id, abort_event=None
    ):
        if retrieved_chunks:
            yield "HNSW "
            yield f"indexes [CHUNK:{retrieved_chunks[0].chunk_id}] "
            yield "are fast."
        else:
            yield "No information."

    monkeypatch.setattr(EmbeddingService, "embed", fake_embed)
    monkeypatch.setattr(GenerationService, "generate_stream", fake_generate_stream)

    # The L12 judge would otherwise call the real L6 router -> Ollama over
    # HTTP and degrade to the lexical fallback (which blocks). Return a
    # deterministic passing verdict so cache/eval assertions stay hermetic.
    async def fake_judge(self, query, answer, contexts):
        return (
            '{"faithfulness": 0.92, "relevance": 0.9, '
            '"context_precision": 0.85, "hallucination": false}'
        )

    monkeypatch.setattr(LLMJudge, "judge", fake_judge)

    # Keep wiki enrichment hermetic even when a local Ollama is running.
    import app.ingestion.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "OLLAMA_BASE_URL", "http://127.0.0.1:1")

    return application


@pytest.fixture
async def client(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver", timeout=30.0
    ) as http_client:
        yield http_client


async def collect_sse_events(
    client: httpx.AsyncClient, payload: dict, headers: dict
) -> list[dict]:
    """Run a query and collect every Part-F SSE event (``data: <json>``)."""
    events: list[dict] = []
    async with client.stream(
        "POST", "/api/v1/query", json=payload, headers=headers
    ) as response:
        assert response.status_code == 200, await response.aread()
        assert response.headers["content-type"].startswith("text/event-stream")
        async for line in response.aiter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


@pytest.fixture
def collect_sse():
    return collect_sse_events
