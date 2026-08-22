"""Ingestion pipeline unit tests — ACCT-04 (Task 7).

The pipeline runs against an in-memory repository and a deterministic
embedder, so no Ollama instance or database is required. Ollama-facing
behaviour (wiki enrichment degradation, embedding failure → zero vectors)
is exercised through the real code paths.
"""

from __future__ import annotations

import uuid as uuid_lib
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.ingestion.pipeline import (
    EMBEDDING_DIM,
    EmbeddingService,
    IngestionError,
    IngestionPipeline,
    _is_local_only,
    ingest_file,
    ingest_project,
)
from tests.fakes import FakeEmbeddingService, FakeRepository, FakeStore, USER_A


@pytest.fixture
def store():
    return FakeStore()


@pytest.fixture(autouse=True)
def hermetic_ollama(monkeypatch):
    """Point the wiki-enrichment client at a closed port so degradation is
    exercised deterministically even when a real Ollama is running."""
    import app.ingestion.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "OLLAMA_BASE_URL", "http://127.0.0.1:1")


@pytest.fixture
def repo(store):
    return FakeRepository(USER_A, store)


def _write_md(path, body: str = "# Title\n\nBody paragraph for ingestion.\n") -> str:
    path.write_text(body, encoding="utf-8")
    return str(path)


# ── Local-only privacy guard ─────────────────────────────────────────────────

@pytest.mark.parametrize(
    "url,expected",
    [
        ("http://localhost:11434", True),
        ("http://127.0.0.1:11434", True),
        ("http://ollama.internal:11434", False),
        ("https://api.openai.com", False),
    ],
)
def test_is_local_only_guard(url, expected):
    assert _is_local_only(url) is expected


def test_embedding_service_refuses_non_local_url():
    with pytest.raises(ValueError):
        EmbeddingService(ollama_url="https://api.openai.com")


# ── EmbeddingService (mocked transport) ─────────────────────────────────────

@pytest.fixture
def embedding_service(monkeypatch):
    service = EmbeddingService()

    async def fake_post(url, json=None, **kwargs):
        response = MagicMock()
        response.json.return_value = {"embedding": [0.5] * EMBEDDING_DIM}
        response.raise_for_status = MagicMock()
        return response

    monkeypatch.setattr(service._client, "post", fake_post)
    return service


async def test_embed_returns_768_dimensions(embedding_service):
    vector = await embedding_service.embed("test text")
    assert len(vector) == EMBEDDING_DIM
    assert all(isinstance(v, float) for v in vector)


async def test_embed_rejects_wrong_dimension(monkeypatch, embedding_service):
    async def bad_post(url, json=None, **kwargs):
        response = MagicMock()
        response.json.return_value = {"embedding": [0.1] * 8}
        response.raise_for_status = MagicMock()
        return response

    monkeypatch.setattr(embedding_service._client, "post", bad_post)
    with pytest.raises(ValueError):
        await embedding_service.embed("misconfigured model")


async def test_embed_batch_degrades_failed_items_to_zero_vectors():
    service = EmbeddingService()
    call_count = 0

    async def flaky_embed(text):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("ollama timeout")
        return [0.25] * EMBEDDING_DIM

    service.embed = flaky_embed  # type: ignore[method-assign]
    vectors = await service.embed_batch(["one", "two", "three"])
    assert len(vectors) == 3
    assert vectors[1] == [0.0] * EMBEDDING_DIM  # failed item degraded
    assert vectors[0] == [0.25] * EMBEDDING_DIM


# ── Pipeline: happy path ─────────────────────────────────────────────────────

async def test_ingest_file_end_to_end(tmp_path, repo, store):
    path = _write_md(tmp_path / "doc.md")
    result = await ingest_file(
        repo, USER_A, "corpus", path, embedder=FakeEmbeddingService()
    )
    assert result.deduplicated is False
    assert result.chunk_count >= 1
    assert uuid_lib.UUID(result.document_id)
    assert len(store.chunks) == result.chunk_count
    assert all(len(c.embedding) == EMBEDDING_DIM for c in store.chunks)
    assert all(c.user_id == USER_A for c in store.chunks)
    # Wiki enrichment ran and was classified into the L11 namespaces
    # (Ollama offline → deterministic placeholder carrying an "md" concept).
    namespaces = {page.namespace for _, page in store.wiki_pages.values()}
    assert {"summaries", "raw", "entities", "topics"} <= namespaces
    # An ingest_log eval row records the run.
    assert store.eval_logs[-1]["log_type"] == "ingest_log"
    assert store.eval_logs[-1]["chunk_count"] == result.chunk_count


async def test_ingest_deduplicates_unchanged_file(tmp_path, repo, store):
    store.document_exists = True
    path = _write_md(tmp_path / "dup.md")
    result = await ingest_file(
        repo, USER_A, "corpus", path, embedder=FakeEmbeddingService()
    )
    assert result.deduplicated is True
    assert result.chunk_count == 0
    assert store.chunks == []
    assert store.wiki_pages == {}


async def test_force_bypasses_deduplication(tmp_path, repo, store):
    store.document_exists = True
    path = _write_md(tmp_path / "forced.md")
    result = await ingest_file(
        repo, USER_A, "corpus", path, force=True, embedder=FakeEmbeddingService()
    )
    assert result.deduplicated is False
    assert result.chunk_count >= 1


# ── Pipeline: degradation paths ──────────────────────────────────────────────

async def test_missing_file_raises_ingestion_error(tmp_path, repo):
    with pytest.raises(IngestionError):
        await ingest_file(
            repo, USER_A, "corpus", str(tmp_path / "nope.md"),
            embedder=FakeEmbeddingService(),
        )


async def test_unsupported_extension_raises_ingestion_error(tmp_path, repo):
    bad = tmp_path / "archive.zip"
    bad.write_bytes(b"\x00\x01")
    with pytest.raises(IngestionError, match="unsupported format"):
        await ingest_file(
            repo, USER_A, "corpus", str(bad), embedder=FakeEmbeddingService()
        )


async def test_embedding_failure_degrades_to_zero_vectors(tmp_path, repo, store):
    path = tmp_path / "multi.md"
    path.write_text(
        "# One\n\nFirst section body.\n\n# Two\n\nSecond section body.\n",
        encoding="utf-8",
    )
    embedder = FakeEmbeddingService(fail_indexes={0})
    result = await ingest_file(repo, USER_A, "corpus", str(path), embedder=embedder)
    assert result.chunk_count == 2
    assert store.chunks[0].embedding == [0.0] * EMBEDDING_DIM
    assert store.chunks[1].embedding != [0.0] * EMBEDDING_DIM


async def test_pipeline_state_collects_node_errors(tmp_path, repo):
    pipeline = IngestionPipeline(repo, embedder=FakeEmbeddingService())
    state = await pipeline.run(str(tmp_path / "missing.md"), "corpus", USER_A)
    assert state.errors, "missing file must record a node error"
    assert state.inserted_count == 0


# ── Batch orchestration ──────────────────────────────────────────────────────

async def test_ingest_project_collects_errors_without_failing_batch(
    tmp_path, repo, store
):
    """``ingest_project`` constructs its own EmbeddingService; patch embed so
    the batch stays hermetic while the real orchestration code runs."""
    from unittest.mock import patch

    good = _write_md(tmp_path / "good.md")
    missing = str(tmp_path / "missing.md")
    fake = FakeEmbeddingService()
    with patch.object(EmbeddingService, "embed", fake.embed):
        results, errors = await ingest_project(
            repo, USER_A, "corpus", paths=[good, missing]
        )
    assert len(results) == 1
    assert len(errors) == 1
    assert missing in errors[0]
    assert results[0].chunk_count >= 1


async def test_ingest_project_discover_mode_requires_base_dir(repo):
    with pytest.raises(ValueError):
        await ingest_project(repo, USER_A, "corpus", paths=None, base_dir=None)
