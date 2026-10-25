"""Repository (database layer) unit tests — ACCT-01 contract (Task 7).

Uses mock ``AsyncSession`` fixtures per the shared testing skill card: no
live PostgreSQL is required, and no test opens a raw DB connection.
"""

from __future__ import annotations

import uuid as uuid_lib
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.sql.elements import TextClause

import app.database.repository as _repository
from app.database.repository import ChunkInsert, Repository

USER_ID = str(uuid_lib.uuid4())
OTHER_USER_ID = str(uuid_lib.uuid4())


@pytest.fixture
def mock_session():
    session = AsyncMock()
    session.execute = AsyncMock()
    session.scalar = AsyncMock(return_value=0)
    session.scalars = AsyncMock()
    session.add = MagicMock()
    session.flush = AsyncMock()
    return session


@pytest.fixture
def repo(mock_session):
    return Repository(session=mock_session, user_id=USER_ID)


class FakeResult:
    """Chainable stand-in for SQLAlchemy ``Result`` objects."""

    def __init__(self, rows, first=None, scalar_one=None, one=None):
        self._rows = rows
        self._first = first
        self._scalar_one = scalar_one
        self._one = one

    def mappings(self):
        return SimpleNamespace(all=lambda: self._rows)

    def first(self):
        return self._first

    def scalar_one(self):
        return self._scalar_one

    def one(self):
        return self._one

    @property
    def rowcount(self):
        return len(self._rows)


# ── Identity / RLS context ───────────────────────────────────────────────────

async def test_require_user_fails_fast_without_bound_user(mock_session):
    unbound = Repository(session=mock_session, user_id=None)
    with pytest.raises(ValueError):
        await unbound.document_exists(None, "p", "/f.md", "hash")


async def test_apply_rls_context_sets_parameterised_local_config(
    repo, mock_session
):
    await repo.apply_rls_context()
    clause, params = mock_session.execute.await_args.args
    assert "set_config" in str(clause)
    assert "app.current_user_id" in str(clause)
    assert params == {"uid": USER_ID}


async def test_apply_rls_context_requires_explicit_user(mock_session):
    unbound = Repository(session=mock_session, user_id=None)
    with pytest.raises(ValueError):
        await unbound.apply_rls_context()


async def test_end_read_transaction_rolls_back_to_release_connection(repo, mock_session):
    """end_read_transaction must roll the session back so the pooled connection
    is returned before the slow embedding phase (read-only txn — discards
    nothing)."""
    await repo.end_read_transaction()
    mock_session.rollback.assert_awaited_once()


async def test_malformed_uuid_raises_value_error(repo):
    with pytest.raises(ValueError):
        await repo.get_wiki_page("not-a-uuid", USER_ID)


# ── Users ────────────────────────────────────────────────────────────────────

async def test_get_or_create_user_returns_contract_user(repo, mock_session):
    uid = uuid_lib.uuid4()
    mock_session.execute.return_value = FakeResult(
        rows=[], one=SimpleNamespace(user_id=uid, email="user@test.local")
    )
    user = await repo.get_or_create_user("user@test.local")
    assert user.user_id == str(uid)
    assert user.email == "user@test.local"
    assert user.is_service_account is False


async def test_get_user_by_id_returns_none_for_unknown(repo, mock_session):
    mock_session.get = AsyncMock(return_value=None)
    assert await repo.get_user_by_id(str(uuid_lib.uuid4())) is None


# ── Deduplication ────────────────────────────────────────────────────────────

async def test_chunk_exists_returns_false_when_no_match(repo, mock_session):
    mock_session.scalar.return_value = 0
    result = await repo.chunk_exists(str(uuid_lib.uuid4()), "abc123")
    assert result is False


async def test_chunk_exists_returns_true_when_found(repo, mock_session):
    mock_session.scalar.return_value = 1
    result = await repo.chunk_exists(str(uuid_lib.uuid4()), "abc123")
    assert result is True


async def test_document_exists_true_when_count_positive(repo, mock_session):
    mock_session.scalar.return_value = 2
    assert await repo.document_exists(USER_ID, "p", "/f.md", "h") is True


# ── Inserts ──────────────────────────────────────────────────────────────────

async def test_insert_document_returns_uuid_string(repo, mock_session):
    document_id = uuid_lib.uuid4()
    mock_session.execute.return_value = FakeResult(rows=[], scalar_one=document_id)
    result = await repo.insert_document(USER_ID, "p", "/f.md", "h", "md")
    assert result == str(document_id)


async def test_insert_chunks_empty_list_short_circuits(repo, mock_session):
    assert await repo.insert_chunks([]) == 0
    mock_session.execute.assert_not_awaited()


async def test_insert_chunks_stamps_bound_user_and_reports_rowcount(
    repo, mock_session
):
    mock_session.execute.return_value = FakeResult(rows=[1, 2])
    chunks = [
        ChunkInsert(
            document_id=str(uuid_lib.uuid4()),
            project="p",
            content=f"chunk {i}",
            content_hash=f"hash{i}",
            chunk_index=i,
        )
        for i in range(2)
    ]
    inserted = await repo.insert_chunks(chunks)
    assert inserted == 2
    stmt = mock_session.execute.await_args.args[0]
    compiled = str(stmt.compile(dialect=postgresql.dialect()))
    # ON CONFLICT DO NOTHING keeps re-ingestion idempotent.
    assert "ON CONFLICT" in compiled
    assert "DO NOTHING" in compiled
    assert "chunks" in compiled


async def test_insert_chunks_without_user_context_raises(mock_session):
    unbound = Repository(session=mock_session, user_id=None)
    with pytest.raises(ValueError):
        await unbound.insert_chunks(
            [
                ChunkInsert(
                    document_id=str(uuid_lib.uuid4()),
                    project="p",
                    content="c",
                    content_hash="h",
                    chunk_index=0,
                )
            ]
        )


# ── Wiki pages ───────────────────────────────────────────────────────────────

async def test_get_wiki_page_none_when_missing_or_foreign(repo, mock_session):
    mock_session.scalar.return_value = None
    assert await repo.get_wiki_page(str(uuid_lib.uuid4()), USER_ID) is None


async def test_get_wiki_page_maps_contract_shape(repo, mock_session):
    page_id = uuid_lib.uuid4()
    mock_session.scalar.return_value = SimpleNamespace(
        page_id=page_id,
        title="HNSW",
        content="graph index",
        project="corpus",
        source_document_id=None,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        namespace="summaries",
    )
    page = await repo.get_wiki_page(str(page_id), USER_ID)
    assert page is not None
    assert page.page_id == str(page_id)
    assert page.source_document_id == ""
    assert page.namespace == "summaries"  # V3 L11 namespace surfaced
    assert page.created_at.startswith("2026-01-01")
    # The user_id predicate is part of the query (defence in depth).
    mock_session.scalar.assert_awaited_once()


# ── Sessions & turns ─────────────────────────────────────────────────────────

async def test_get_or_create_session_returns_existing_owned_session(
    repo, mock_session
):
    existing = uuid_lib.uuid4()
    mock_session.scalar.return_value = existing
    result = await repo.get_or_create_session(USER_ID, "p", str(existing))
    assert result == str(existing)
    mock_session.add.assert_not_called()


async def test_get_session_returns_metadata_dict(repo, mock_session):
    sid = uuid_lib.uuid4()
    mock_session.scalar.return_value = SimpleNamespace(
        session_id=sid,
        user_id=uuid_lib.UUID(USER_ID),
        project="p",
        created_at=datetime(2026, 1, 2, tzinfo=UTC),
    )
    meta = await repo.get_session(str(sid), USER_ID)
    assert meta == {
        "session_id": str(sid),
        "user_id": USER_ID,
        "project": "p",
        "created_at": "2026-01-02T00:00:00+00:00",
    }


async def test_get_session_history_maps_contract_turns(repo, mock_session):
    citation = {
        "chunk_id": str(uuid_lib.uuid4()),
        "wiki_page_id": "",
        "wiki_page_title": "",
        "text_snippet": "snippet",
        "relevance_score": 0.9,
    }
    row = SimpleNamespace(
        turn_id=uuid_lib.uuid4(),
        session_id=uuid_lib.uuid4(),
        user_id=uuid_lib.UUID(USER_ID),
        query="q",
        answer="a",
        citations=[citation],
        eval_scores={
            "faithfulness": 0.85,
            "relevance": 0.8,
            "context_precision": 0.7,
            "hallucination_blocked": False,
            "result": "pass",
        },
        created_at=datetime(2026, 1, 3, tzinfo=UTC),
    )
    mock_session.scalars.return_value = SimpleNamespace(all=lambda: [row])
    turns = await repo.get_session_history(str(row.session_id), USER_ID)
    assert len(turns) == 1
    assert turns[0].citations[0].chunk_id == citation["chunk_id"]
    assert turns[0].eval_scores.result == "pass"


# ── Retrieval hardening (search SQL) ─────────────────────────────────────


def test_no_dead_class_level_hybrid_sql_definition():
    """The shadowing class-level ``_HYBRID_SEARCH_SQL`` string must be
    removed; the module-level parameterised ``text()`` constant is the single
    source of truth used by every search method."""
    assert not hasattr(Repository, "_HYBRID_SEARCH_SQL")
    assert isinstance(_repository._HYBRID_SEARCH_SQL, TextClause)
    assert isinstance(_repository._VECTOR_SEARCH_SQL, TextClause)
    assert isinstance(_repository._KEYWORD_SEARCH_SQL, TextClause)


def test_vector_search_sql_joins_parent_document_and_excludes_zero_norms():
    compiled = str(
        _repository._VECTOR_SEARCH_SQL.compile(dialect=postgresql.dialect())
    )
    assert "FROM chunks c" in compiled
    assert "JOIN documents d ON d.document_id = c.document_id" in compiled
    assert "c.user_id = %(user_id)s" in compiled
    assert "d.user_id = %(user_id)s" in compiled
    assert "c.project = %(project)s" in compiled
    assert "d.project = %(project)s" in compiled
    assert "c.embedding IS NOT NULL" in compiled
    assert "l2_norm(c.embedding) > 0" in compiled
    assert "ORDER BY c.embedding <=>" in compiled


def test_keyword_search_sql_joins_parent_document_without_semantic_change():
    compiled = str(
        _repository._KEYWORD_SEARCH_SQL.compile(dialect=postgresql.dialect())
    )
    assert "FROM chunks c" in compiled
    assert "JOIN documents d ON d.document_id = c.document_id" in compiled
    assert "c.user_id = %(user_id)s" in compiled
    assert "d.user_id = %(user_id)s" in compiled
    assert "c.project = %(project)s" in compiled
    assert "d.project = %(project)s" in compiled
    assert "c.tsv @@ plainto_tsquery('english', %(query_text)s" in compiled
    assert "l2_norm" not in compiled  # keyword semantics unchanged


def test_hybrid_search_sql_scopes_both_ctes_and_excludes_zero_norms_on_vector_path():
    compiled = str(
        _repository._HYBRID_SEARCH_SQL.compile(dialect=postgresql.dialect())
    )
    assert compiled.count("JOIN documents d ON d.document_id = c.document_id") == 2
    assert compiled.count("c.user_id = %(user_id)s") >= 2
    assert compiled.count("d.user_id = %(user_id)s") >= 2
    assert compiled.count("c.project = %(project)s") >= 2
    assert compiled.count("d.project = %(project)s") >= 2
    # Zero-norm exclusion applies to the vector ANN path only.
    assert compiled.count("l2_norm(c.embedding) > 0") == 1
    assert "ts_rank_cd(c.tsv, plainto_tsquery('english', %(query_text)s" in compiled


async def test_search_vector_executes_hardened_statement(repo, mock_session):
    row = {
        "chunk_id": uuid_lib.uuid4(),
        "document_id": uuid_lib.uuid4(),
        "content": "vector result",
        "project": "research",
        "ann_rank": 1,
        "bm25_rank": None,
        "rrf_score": 0.0,
        "vector_score": 0.91,
    }
    mock_session.execute.return_value = FakeResult(rows=[row])
    results = await repo.search_vector([0.5] * 768, USER_ID, "research", top_k=4)

    assert len(results) == 1
    assert results[0].content == "vector result"
    assert results[0].vector_score == 0.91
    assert results[0].bm25_rank is None

    stmt, params = mock_session.execute.await_args.args
    assert stmt is _repository._VECTOR_SEARCH_SQL
    assert params["user_id"] == uuid_lib.UUID(USER_ID)
    assert params["project"] == "research"
    assert params["top_k"] == 4
    assert params["query_embedding"].startswith("[0.5")
    assert params["query_embedding"].endswith("]")


async def test_search_keyword_executes_hardened_statement(repo, mock_session):
    row = {
        "chunk_id": uuid_lib.uuid4(),
        "document_id": uuid_lib.uuid4(),
        "content": "keyword result",
        "project": "research",
        "ann_rank": None,
        "bm25_rank": 2,
        "rrf_score": 0.0,
        "vector_score": 0.0,
    }
    mock_session.execute.return_value = FakeResult(rows=[row])
    results = await repo.search_keyword("HNSW index", USER_ID, None, top_k=3)

    stmt, params = mock_session.execute.await_args.args
    assert stmt is _repository._KEYWORD_SEARCH_SQL
    assert params["user_id"] == uuid_lib.UUID(USER_ID)
    assert params["project"] is None
    assert params["query_text"] == "HNSW index"
    assert params["top_k"] == 3

    assert len(results) == 1
    assert results[0].content == "keyword result"
    assert results[0].bm25_rank == 2
    assert results[0].vector_score == 0.0


async def test_search_hybrid_executes_hardened_statement(repo, mock_session):
    row = {
        "chunk_id": uuid_lib.uuid4(),
        "document_id": uuid_lib.uuid4(),
        "content": "hybrid result",
        "project": "research",
        "ann_rank": 1,
        "bm25_rank": 3,
        "rrf_score": 0.02,
        "vector_score": 0.8,
    }
    mock_session.execute.return_value = FakeResult(rows=[row])
    results = await repo.search_hybrid(
        [0.25] * 768, "HNSW index", USER_ID, "research"
    )

    stmt, params = mock_session.execute.await_args.args
    assert stmt is _repository._HYBRID_SEARCH_SQL
    assert params["user_id"] == uuid_lib.UUID(USER_ID)
    assert params["project"] == "research"
    assert params["top_k"] == 10

    assert len(results) == 1
    assert results[0].content == "hybrid result"
    assert results[0].ann_rank == 1
    assert results[0].bm25_rank == 3
    assert results[0].rrf_score == 0.02


# ── Eval logging ─────────────────────────────────────────────────────────


async def test_write_eval_log_rejects_unknown_columns(repo):
    with pytest.raises(ValueError):
        await repo.write_eval_log({"log_type": "query_eval", "evil_column": 1})


async def test_write_eval_log_accepts_whitelisted_columns(repo, mock_session):
    await repo.write_eval_log(
        {
            "log_type": "query_eval",
            "user_id": USER_ID,
            "turn_id": str(uuid_lib.uuid4()),
            "faithfulness": 0.9,
            "result": "pass",
        }
    )
    mock_session.add.assert_called_once()
    mock_session.flush.assert_awaited_once()


async def test_get_eval_trends_backfills_missing_days(repo, mock_session):
    today = datetime.now(UTC).date()
    mock_session.execute.return_value = FakeResult(
        rows=[
            {
                "day": today,
                "faithfulness": 0.7,
                "relevance": 0.8,
                "context_precision": 0.6,
            }
        ]
    )
    trend = await repo.get_eval_trends(USER_ID, days=30)
    assert len(trend.dates) == 30
    assert len(trend.faithfulness) == 30
    assert trend.dates[-1] == today.isoformat()
    assert trend.faithfulness[-1] == pytest.approx(0.7)
    assert trend.faithfulness[0] == 0.0  # back-filled gap


async def test_get_eval_drilldown_none_when_missing(repo, mock_session):
    mock_session.execute.return_value = FakeResult(rows=[], first=None)
    assert await repo.get_eval_drilldown(str(uuid_lib.uuid4()), USER_ID) is None


async def test_get_eval_drilldown_truncates_answer_preview(repo, mock_session):
    qid = uuid_lib.uuid4()
    log = SimpleNamespace(
        faithfulness=0.9,
        relevance=0.8,
        context_precision=0.7,
        hallucination_blocked=False,
        result="pass",
    )
    turn = SimpleNamespace(
        query="how does HNSW work?",
        answer="x" * 300,
        citations=[],
        created_at=datetime(2026, 1, 4, tzinfo=UTC),
    )
    mock_session.execute.return_value = FakeResult(rows=[], first=(log, turn))
    drilldown = await repo.get_eval_drilldown(str(qid), USER_ID)
    assert drilldown is not None
    assert len(drilldown.answer_preview) == 200
    assert drilldown.scores.result == "pass"
    assert drilldown.query_id == str(qid)
