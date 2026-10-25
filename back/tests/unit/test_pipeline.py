"""Ingestion pipeline unit tests — ACCT-04 (Task 7).

The pipeline runs against an in-memory repository and a deterministic
embedder, so no Ollama instance or database is required. Ollama-facing
behaviour (wiki enrichment degradation, embedding failure → zero vectors)
is exercised through the real code paths.
"""

from __future__ import annotations

import uuid as uuid_lib
from unittest.mock import MagicMock

import pytest
from app.ingestion.pipeline import (
    EMBEDDING_DIM,
    EmbeddingService,
    IngestionError,
    IngestionPipeline,
    IngestionState,
    _is_local_only,
    ingest_file,
    ingest_project,
    node_embed_and_write,
    node_parse,
)
from tests.fakes import USER_A, FakeEmbeddingService, FakeRepository, FakeStore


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


# ── Strict embedding: retry + abort (Phase 4 bulk ingest) ───────────────────


async def test_embed_batch_retries_transient_then_succeeds(monkeypatch):
    """A transient transport fault is retried then succeeds — no zero vector,
    and embed calls are bounded by EMBED_MAX_RETRIES."""
    import httpx

    import app.ingestion.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "EMBED_RETRY_BASE_S", 0.0)
    monkeypatch.setattr(pipeline_module, "EMBED_MAX_RETRIES", 3)
    service = EmbeddingService()
    attempts = {"n": 0}

    async def flaky(text):
        attempts["n"] += 1
        if attempts["n"] <= 2:  # fail twice, succeed on the 3rd
            raise httpx.ConnectError("connection reset")
        return [0.5] * EMBEDDING_DIM

    service.embed = flaky  # type: ignore[method-assign]
    vectors = await service.embed_batch(["only"], strict=True)
    assert vectors[0] == [0.5] * EMBEDDING_DIM
    assert attempts["n"] == 3  # 1 initial + 2 retries, then success


async def test_embed_batch_strict_reraises_after_exhausted_retries(monkeypatch):
    """Strict mode re-raises EmbeddingError once bounded retries are
    exhausted — it never substitutes a zero vector."""
    import httpx

    import app.ingestion.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "EMBED_RETRY_BASE_S", 0.0)
    monkeypatch.setattr(pipeline_module, "EMBED_MAX_RETRIES", 2)
    service = EmbeddingService()
    attempts = {"n": 0}

    async def always_transient(text):
        attempts["n"] += 1
        raise httpx.ReadTimeout("read timeout")

    service.embed = always_transient  # type: ignore[method-assign]
    with pytest.raises(pipeline_module.EmbeddingError):
        await service.embed_batch(["x"], strict=True)
    assert attempts["n"] == 3  # 1 initial + 2 retries — bounded, not infinite


async def test_embed_batch_non_transient_not_retried(monkeypatch):
    """A non-transient failure (wrong dimension) is NOT retried. In strict
    mode it still aborts — wrapped in EmbeddingError — but after exactly one
    attempt (no backoff retries)."""
    import app.ingestion.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "EMBED_RETRY_BASE_S", 0.0)
    monkeypatch.setattr(pipeline_module, "EMBED_MAX_RETRIES", 5)
    service = EmbeddingService()
    attempts = {"n": 0}

    async def bad_dim(text):
        attempts["n"] += 1
        raise ValueError("Expected 768-dim embedding, got 8")

    service.embed = bad_dim  # type: ignore[method-assign]
    with pytest.raises(pipeline_module.EmbeddingError):
        await service.embed_batch(["x"], strict=True)
    assert attempts["n"] == 1  # no retries for a non-transient error


async def test_embed_batch_non_strict_still_degrades_to_zero(monkeypatch):
    """Non-strict (interactive) behaviour is unchanged: an exhausted transient
    failure degrades to a zero vector rather than raising."""
    import httpx

    import app.ingestion.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "EMBED_RETRY_BASE_S", 0.0)
    monkeypatch.setattr(pipeline_module, "EMBED_MAX_RETRIES", 1)
    service = EmbeddingService()

    async def always_transient(text):
        raise httpx.ConnectError("reset")

    service.embed = always_transient  # type: ignore[method-assign]
    vectors = await service.embed_batch(["x"], strict=False)
    assert vectors[0] == [0.0] * EMBEDDING_DIM  # degraded, not raised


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


async def test_strict_ingest_rejects_embedding_and_rolls_back(
    tmp_path, repo, store
):
    """In strict mode a failing embedding aborts ingestion: IngestionError is
    raised and NO document row or chunks are committed."""
    path = tmp_path / "strict.md"
    path.write_text(
        "# One\n\nFirst section body.\n\n# Two\n\nSecond section body.\n",
        encoding="utf-8",
    )
    embedder = FakeEmbeddingService(fail_indexes={0})
    with pytest.raises(IngestionError):
        await ingest_file(
            repo, USER_A, "corpus", str(path),
            embedder=embedder, strict_embeddings=True,
        )
    assert store.documents == {}, "strict failure must not persist a document"
    assert store.chunks == [], "strict failure must not persist any chunks"


async def test_strict_zero_vector_guard_blocks_write(tmp_path, repo, store):
    """The zero-vector integrity guard rejects the DB write in strict mode
    even if a zero vector reaches node_embed_and_write (belt-and-suspenders)."""
    path = tmp_path / "guard.md"
    path.write_text("# One\n\nFirst body.\n\n# Two\n\nSecond body.\n",
                    encoding="utf-8")
    state = IngestionState(
        file_path=str(path), project="corpus", user_id=USER_A,
        strict_embeddings=True,
    )
    state = await node_parse(state, repo)

    class ZeroFirstEmbedder:
        """Simulates a zero vector slipping through embed_batch (e.g. a model
        that returns an all-zero vector for one input) — the guard must catch
        it before any DB write."""

        async def embed_batch(self, texts, *, strict=False):
            return [[0.0] * EMBEDDING_DIM] + [[0.1] * EMBEDDING_DIM
                                               for _ in texts[1:]]

    result = await node_embed_and_write(state, repo, ZeroFirstEmbedder())
    assert any("zero-vector" in e for e in result.errors), result.errors
    assert store.documents == {}
    assert store.chunks == []


async def test_non_strict_zero_vector_still_writes(tmp_path, repo, store):
    """Non-strict mode keeps historical behaviour: a zero-vector chunk is
    persisted (visible for later repair), so interactive ingest is unchanged."""
    path = tmp_path / "nonstrict.md"
    path.write_text(
        "# One\n\nFirst section body.\n\n# Two\n\nSecond section body.\n",
        encoding="utf-8",
    )
    embedder = FakeEmbeddingService(fail_indexes={0})
    result = await ingest_file(
        repo, USER_A, "corpus", str(path), embedder=embedder,
    )
    assert result.chunk_count == 2
    assert store.chunks[0].embedding == [0.0] * EMBEDDING_DIM  # still written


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


# ── B-1: document row written AFTER embedding (no orphan on embed failure) ───

async def test_parse_does_not_write_document_row(tmp_path, repo, store):
    """node_parse must be read-only w.r.t. the documents table: it dedups and
    parses, but the document row is deferred to node_embed_and_write so a
    failed embedding cannot leave an orphaned row."""
    path = _write_md(tmp_path / "parse_only.md")
    state = IngestionState(file_path=path, project="corpus", user_id=USER_A)
    result = await node_parse(state, repo)
    assert result.deduplicated is False
    assert result.chunks, "parse should still produce chunks"
    assert result.document_id is None, "document row must not be written in parse"
    assert result.content_hash and result.file_type == "md"
    assert store.documents == {}, "no document row may exist after parse alone"


async def test_embedding_failure_leaves_no_document_row(tmp_path, repo, store):
    """A hard embedding failure (raises, not the zero-vector degrade path) must
    not persist a document row — otherwise a retry would see document_exists
    and be wrongly marked deduplicated."""
    path = tmp_path / "boom.md"
    path.write_text("# T\n\nbody.\n", encoding="utf-8")

    class ExplodingEmbedder(FakeEmbeddingService):
        async def embed_batch(self, texts):  # type: ignore[override]
            raise RuntimeError("ollama exploded")

    with pytest.raises(IngestionError):
        await ingest_file(
            repo, USER_A, "corpus", str(path), embedder=ExplodingEmbedder()
        )
    assert store.documents == {}, "failed embedding must not persist a document row"
    assert store.chunks == []


async def test_retry_after_embedding_failure_ingests_fully(tmp_path, repo, store):
    """After a failed embedding, a retry with a working embedder must ingest
    the document + chunks (NOT be short-circuited as a dedup hit)."""
    path = tmp_path / "retry.md"
    path.write_text("# T\n\nbody for retry.\n", encoding="utf-8")

    class ExplodingEmbedder(FakeEmbeddingService):
        async def embed_batch(self, texts):  # type: ignore[override]
            raise RuntimeError("ollama exploded")

    with pytest.raises(IngestionError):
        await ingest_file(
            repo, USER_A, "corpus", str(path), embedder=ExplodingEmbedder()
        )
    assert store.documents == {}

    # Retry with a healthy embedder — must NOT be treated as deduplicated.
    result = await ingest_file(
        repo, USER_A, "corpus", str(path), embedder=FakeEmbeddingService()
    )
    assert result.deduplicated is False
    assert result.chunk_count >= 1
    assert len(store.documents) == 1
    assert len(store.chunks) == result.chunk_count
    assert store.eval_logs[-1]["chunk_count"] == result.chunk_count


async def test_document_and_chunks_written_in_same_phase(tmp_path, repo, store):
    """On the happy path the document row, its chunks, and the ingest eval log
    all reference one document_id and are written together after embedding."""
    path = _write_md(tmp_path / "atomic.md")
    result = await ingest_file(
        repo, USER_A, "corpus", path, embedder=FakeEmbeddingService()
    )
    assert len(store.documents) == 1
    assert store.documents[result.document_id]["file_path"] == path
    assert all(
        c.document_id == result.document_id for c in store.chunks
    ), "every chunk must point at the post-embedding document row"
    assert store.eval_logs[-1]["document_id"] == result.document_id

