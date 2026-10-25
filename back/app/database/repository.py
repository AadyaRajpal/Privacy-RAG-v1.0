"""Data-access layer for the Privacy-Optimised RAG System.

Owner: ACCT-01 (Database & Schema Team)

Every other team calls ONLY the functions in this module — no other module
issues raw SQL. All methods are async, run on SQLAlchemy 2.0 ``AsyncSession``
with the asyncpg driver, and use parameterised queries exclusively (NFR-3.3:
zero raw string interpolation in SQL).

Security model (NFR-2.3):
    Row-level security is NOT enabled on the live tables
    (``relrowsecurity = false`` on ``documents``, ``chunks`` and every other
    data table), so the database itself does not enforce user isolation.
    Enforcement in this module is entirely SQL-side: every query filters
    explicitly on ``user_id``, and the search queries additionally join the
    parent ``documents`` row and match ``user_id``/``project`` on both sides
    (``project=None`` searches all of the user's projects). The FastAPI
    dependency may still call :meth:`Repository.apply_rls_context`
    (``set_config('app.current_user_id', ..., is_local=true)``) as harmless
    defence in depth, but the explicit predicates are the actual access
    control — a missing RLS context can never leak another user's rows.

TODO(integration:ACCT-06): auth middleware will call apply_rls_context() /
    SET LOCAL app.current_user_id before each transaction. Verify in VS-4 tests.
TODO(integration:ACCT-04): insert_chunks() will be called by IngestionAgent
    with real 768-dim vectors once EmbeddingService ships in VS-2.
TODO(integration:ACCT-05): search_hybrid() will be called by QueryAgent
    with real query embeddings once VS-3 ships.
TODO(integration:ACCT-07): write_eval_log() will be called by EvalService
    after every scored answer once VS-5 ships.
"""

from __future__ import annotations

import csv
import io
import uuid as uuid_lib
from datetime import UTC, date, datetime, timedelta
from typing import Any

from pydantic import BaseModel
from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..wiki.catalog import WIKI_LOG_EMPTY, WIKI_LOG_HEADER
from . import models

try:  # Machine-readable contract (PM-owned) is the source of truth.
    from shared.contracts.shared_schemas import (  # type: ignore[import-not-found]
        AuthenticatedUser,
        Citation,
        EvalDrilldown,
        EvalScores,
        EvalTrend,
        SessionTurn,
        WikiPage,
    )
except ImportError:  # pragma: no cover — fallback until shared package is on sys.path
    from typing import Literal

    class AuthenticatedUser(BaseModel):  # type: ignore[no-redef]
        user_id: str
        email: str
        is_service_account: bool = False

    class Citation(BaseModel):  # type: ignore[no-redef]
        chunk_id: str
        wiki_page_id: str
        wiki_page_title: str
        text_snippet: str
        relevance_score: float

    class EvalScores(BaseModel):  # type: ignore[no-redef]
        faithfulness: float
        relevance: float
        context_precision: float
        hallucination_blocked: bool
        result: Literal["pass", "warn", "block"]

    class EvalTrend(BaseModel):  # type: ignore[no-redef]
        dates: list[str]
        faithfulness: list[float]
        relevance: list[float]
        context_precision: list[float]

    class EvalDrilldown(BaseModel):  # type: ignore[no-redef]
        query_id: str
        query: str
        answer_preview: str
        scores: EvalScores
        retrieved_chunks: list[Citation]
        created_at: str

    class WikiPage(BaseModel):  # type: ignore[no-redef]
        page_id: str
        title: str
        content: str
        project: str
        source_document_id: str
        created_at: str
        #: V3 L11 — summaries | entities | topics | raw.
        namespace: str = "summaries"

    class SessionTurn(BaseModel):  # type: ignore[no-redef]
        turn_id: str
        session_id: str
        user_id: str
        query: str
        answer: str
        citations: list[Citation]
        eval_scores: EvalScores | None
        created_at: str


class ChunkInsert(BaseModel):
    """Input DTO for :meth:`Repository.insert_chunks`."""

    document_id: str
    user_id: str | None = None  # defaults to the repository's bound user_id
    project: str
    content: str
    content_hash: str  # SHA-256 hex digest of the chunk content
    embedding: list[float] | None = None  # 768-dim; None until embedded
    chunk_index: int


class ChunkSearchResult(BaseModel):
    """One merged hybrid-search row handed to QueryAgent for re-ranking."""

    chunk_id: str
    document_id: str
    content: str
    project: str
    ann_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    #: Cosine similarity (1 - distance) of the query vector; 0.0 when the
    #: chunk only ranked on the keyword side.
    vector_score: float = 0.0


#: Whitelist of columns accepted by write_eval_log — guards against typos
#: and guarantees no unvalidated key reaches the INSERT.
_EVAL_LOG_COLUMNS = frozenset(
    {
        "log_type",
        "user_id",
        "project",
        "turn_id",
        "faithfulness",
        "relevance",
        "context_precision",
        "hallucination_blocked",
        "result",
        "document_id",
        "chunk_count",
        "embedding_duration_ms",
        "created_at",
    }
)

#: Whitelist of columns accepted by write_activity_log (V3 L13).
_ACTIVITY_LOG_COLUMNS = frozenset(
    {
        "user_id",
        "action",
        "tokens_used",
        "latency_ms",
        "model_used",
        "project",
    }
)

def _vector_literal(values: list[float]) -> str:
    """Render an embedding as pgvector's textual literal form (``[0.1,...]``).

    Raw ``text()`` statements bypass the ORM ``Vector`` column's bind
    processor, and no asyncpg codec is registered for the vector OID, so
    binding a bare Python list raises ``DataError: expected str, got list``.
    ``CAST(:query_embedding AS vector)`` in the SQL parses this form.
    """
    return "[" + ",".join(f"{v:.7g}" for v in values) + "]"


#: Vector search: pgvector ANN cosine over ``chunks.embedding``.
#: Joins the parent ``documents`` row and matches ``user_id``/``project`` on
#: both sides. Zero-norm embeddings (``l2_norm = 0``) are excluded so failed
#: embeddings can never be returned as results. All access is parameterised;
#: the explicit predicates are the access control (RLS is not enabled on live
#: tables).
_VECTOR_SEARCH_SQL = text(
    """
    SELECT
        c.chunk_id,
        c.document_id,
        c.content,
        c.project,
        ROW_NUMBER() OVER (
            ORDER BY c.embedding <=> CAST(:query_embedding AS vector)
        ) AS ann_rank,
        NULL::bigint AS bm25_rank,
        0.0::double precision AS rrf_score,
        1.0 - (c.embedding <=> CAST(:query_embedding AS vector)) AS vector_score
    FROM chunks c
    JOIN documents d ON d.document_id = c.document_id
    WHERE c.user_id = :user_id
      AND d.user_id = :user_id
      AND (CAST(:project AS text) IS NULL OR c.project = :project)
      AND (CAST(:project AS text) IS NULL OR d.project = :project)
      AND c.embedding IS NOT NULL
      AND l2_norm(c.embedding) > 0
    ORDER BY c.embedding <=> CAST(:query_embedding AS vector)
    LIMIT :top_k
    """
)


# ── Keyword search SQL ───────────────────────────────────────────────────

_KEYWORD_SEARCH_SQL = text(
    """
    SELECT
        c.chunk_id,
        c.document_id,
        c.content,
        c.project,
        NULL::bigint AS ann_rank,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(
                c.tsv,
                plainto_tsquery('english', :query_text)
            ) DESC
        ) AS bm25_rank,
        0.0::double precision AS rrf_score,
        0.0::double precision AS vector_score
    FROM chunks c
    JOIN documents d ON d.document_id = c.document_id
    WHERE c.user_id = :user_id
      AND d.user_id = :user_id
      AND (CAST(:project AS text) IS NULL OR c.project = :project)
      AND (CAST(:project AS text) IS NULL OR d.project = :project)
    AND c.tsv @@ plainto_tsquery('english', :query_text)
    ORDER BY ts_rank_cd(
        c.tsv,
        plainto_tsquery('english', :query_text)
    ) DESC
    LIMIT :top_k
    """
)


# ── Hybrid search ────────────────────────────────────────────────────────

_HYBRID_SEARCH_SQL = text(
    """
    WITH vector_results AS (
        SELECT c.chunk_id, c.document_id, c.content, c.project,
               1 - (c.embedding <=> CAST(:query_embedding AS vector)) AS vector_score,
               ROW_NUMBER() OVER (
                   ORDER BY c.embedding <=> CAST(:query_embedding AS vector)
               ) AS ann_rank
        FROM chunks c
        JOIN documents d ON d.document_id = c.document_id
        WHERE c.user_id = :user_id
          AND d.user_id = :user_id
          AND (CAST(:project AS text) IS NULL OR c.project = :project)
          AND (CAST(:project AS text) IS NULL OR d.project = :project)
          AND c.embedding IS NOT NULL
          AND l2_norm(c.embedding) > 0
        ORDER BY c.embedding <=> CAST(:query_embedding AS vector)
        LIMIT 20
    ),
    keyword_results AS (
        SELECT c.chunk_id, c.document_id, c.content, c.project,
               ts_rank_cd(c.tsv, plainto_tsquery('english', :query_text)) AS bm25_score,
               ROW_NUMBER() OVER (
                   ORDER BY ts_rank_cd(c.tsv, plainto_tsquery('english', :query_text)) DESC
               ) AS bm25_rank
        FROM chunks c
        JOIN documents d ON d.document_id = c.document_id
        WHERE c.user_id = :user_id
          AND d.user_id = :user_id
          AND (CAST(:project AS text) IS NULL OR c.project = :project)
          AND (CAST(:project AS text) IS NULL OR d.project = :project)
          AND c.tsv @@ plainto_tsquery('english', :query_text)
        ORDER BY ts_rank_cd(c.tsv, plainto_tsquery('english', :query_text)) DESC
        LIMIT 20
    ),
    rrf AS (
        SELECT
            COALESCE(v.chunk_id, k.chunk_id)       AS chunk_id,
            COALESCE(v.document_id, k.document_id) AS document_id,
            COALESCE(v.content, k.content)         AS content,
            COALESCE(v.project, k.project)         AS project,
            v.ann_rank                             AS ann_rank,
            k.bm25_rank                            AS bm25_rank,
            COALESCE(v.vector_score, 0.0)          AS vector_score,
            (1.0 / (60 + COALESCE(v.ann_rank, 1000)) +
             1.0 / (60 + COALESCE(k.bm25_rank, 1000))) AS rrf_score
        FROM vector_results v
        FULL OUTER JOIN keyword_results k USING (chunk_id)
    )
    SELECT chunk_id, document_id, content, project, ann_rank, bm25_rank,
           rrf_score, vector_score
    FROM rrf
    ORDER BY rrf_score DESC
    LIMIT :top_k
    """
)


def _to_uuid(value: str | uuid_lib.UUID) -> uuid_lib.UUID:
    """Parse and validate a UUID — raises ValueError on malformed input."""
    return value if isinstance(value, uuid_lib.UUID) else uuid_lib.UUID(str(value))


def _iso(value: datetime) -> str:
    """ISO-8601 serialisation for contract timestamp fields."""
    return value.isoformat()


class Repository:
    """All data access for the Privacy-Optimised RAG System.

    Instantiate once per request with the request-scoped ``AsyncSession`` and
    the authenticated user's id. ``user_id`` is always passed explicitly —
    never via ContextVar — so scoping is visible at every call site.

    RLS implications:
        The session must have ``app.current_user_id`` set for the current
        transaction (see :meth:`apply_rls_context`) before any statement
        touches an RLS-protected table. Every method additionally filters on
        ``user_id`` explicitly, so neither layer alone is a single point of
        failure.
    """

    def __init__(self, session: AsyncSession, user_id: str | None = None) -> None:
        self.session = session
        self.user_id = user_id

    # ── RLS context ──────────────────────────────────────────────────────────

    async def apply_rls_context(self, user_id: str | None = None) -> None:
        """Set ``app.current_user_id`` for the current transaction.

        Uses ``set_config(..., is_local=true)`` — the function form of
        ``SET LOCAL`` — because SET cannot take bind parameters while
        set_config can, keeping the call fully parameterised. The setting is
        automatically cleared at transaction end, preventing RLS bleed
        between concurrent requests on the same pooled connection.

        Must be called inside an open transaction, before any data query.
        """
        uid = user_id or self.user_id
        if uid is None:
            raise ValueError("RLS context requires an explicit user_id")
        await self.session.execute(
            text("SELECT set_config('app.current_user_id', :uid, true)"),
            {"uid": str(_to_uuid(uid))},
        )

    async def end_read_transaction(self) -> None:
        """End the current (read-only) transaction and release the pooled
        connection back to the pool.

        The ingestion pipeline calls this between the read-only parse phase
        (dedup check) and the embedding phase. Without it, the connection
        checked out for the dedup read would sit idle-in-transaction for the
        entire — potentially minutes-long — Ollama embedding call, which is
        what leaves it exposed to being closed by a server/proxy idle timeout.

        Rolling back a read-only transaction discards nothing and returns the
        connection to the pool; the subsequent write phase
        (``node_embed_and_write``) opens a fresh transaction and re-applies the
        RLS context.
        """
        await self.session.rollback()

    def _require_user(self, user_id: str | None) -> uuid_lib.UUID:
        """Resolve the effective user_id or fail fast — never fall back silently."""
        uid = user_id or self.user_id
        if uid is None:
            raise ValueError(
                "Repository has no bound user_id and none was passed explicitly"
            )
        return _to_uuid(uid)

    # ── User management ──────────────────────────────────────────────────────

    async def get_or_create_user(self, email: str) -> AuthenticatedUser:
        """UPSERT the user row for a CF Access email. Called by ACCT-06 auth
        middleware on every authenticated request — must stay fast (indexed
        on email, single atomic statement).

        RLS implications: ``users`` is not RLS-scoped; this is the only
        method permitted to operate without an RLS context.
        """
        stmt = (
            pg_insert(models.User)
            .values(email=email)
            .on_conflict_do_update(
                index_elements=["email"], set_={"updated_at": func.now()}
            )
            .returning(models.User.user_id, models.User.email)
        )
        row = (await self.session.execute(stmt)).one()
        return AuthenticatedUser(user_id=str(row.user_id), email=row.email)

    async def ensure_user(self, user_id: str, email: str) -> None:
        """Idempotently insert a user row with an explicit PK.

        The development ``X-Dev-User`` bypass derives a deterministic UUID
        without a DB round-trip (ACCT-06); without this row the first
        tenant-scoped write violates the documents/wiki/sessions FK to
        ``users``. ``users`` is not RLS-scoped; ON CONFLICT DO NOTHING
        keeps this a cheap no-op once the row exists.
        """
        stmt = (
            pg_insert(models.User)
            .values(user_id=_to_uuid(user_id), email=email)
            .on_conflict_do_nothing(index_elements=["user_id"])
        )
        await self.session.execute(stmt)

    async def get_user_by_id(self, user_id: str) -> AuthenticatedUser | None:
        """Fetch a user by primary key. Returns None when the id is unknown.

        RLS implications: ``users`` is not RLS-scoped; callers (ACCT-06)
        restrict this to the authenticated principal or service accounts.
        """
        row = await self.session.get(models.User, _to_uuid(user_id))
        if row is None:
            return None
        return AuthenticatedUser(user_id=str(row.user_id), email=row.email)

    # ── Documents ────────────────────────────────────────────────────────────

    async def document_exists(
        self, user_id: str, project: str, file_path: str, content_hash: str
    ) -> bool:
        """Deduplication check — True when the exact file+hash is already
        stored for this user/project. Called by ACCT-04 before ingesting.

        RLS implications: scoped to ``user_id`` explicitly; RLS policy on
        ``documents`` enforces the same bound independently.
        """
        uid = self._require_user(user_id)
        count = await self.session.scalar(
            select(func.count())
            .select_from(models.Document)
            .where(
                models.Document.user_id == uid,
                models.Document.project == project,
                models.Document.file_path == file_path,
                models.Document.content_hash == content_hash,
            )
        )
        return (count or 0) > 0

    async def insert_document(
        self,
        user_id: str,
        project: str,
        file_path: str,
        content_hash: str,
        file_type: str,
    ) -> str:
        """Insert the document row, or refresh hash/timestamp when the path
        was already registered (re-ingestion with changed content).
        Returns the document_id (UUID string).

        RLS implications: row carries the caller's user_id; RLS policy on
        ``documents`` verifies the write via WITH CHECK.
        """
        uid = self._require_user(user_id)
        stmt = (
            pg_insert(models.Document)
            .values(
                user_id=uid,
                project=project,
                file_path=file_path,
                content_hash=content_hash,
                file_type=file_type,
            )
            .on_conflict_do_update(
                index_elements=["user_id", "project", "file_path"],
                set_={
                    "content_hash": content_hash,
                    "file_type": file_type,
                    "updated_at": func.now(),
                },
            )
            .returning(models.Document.document_id)
        )
        document_id = (await self.session.execute(stmt)).scalar_one()
        return str(document_id)

    # ── Chunks ───────────────────────────────────────────────────────────────

    async def insert_chunks(self, chunks: list[ChunkInsert]) -> int:
        """Bulk-insert chunks idempotently; returns the number of rows
        actually inserted.

        Conflicts on ``(document_id, chunk_index)`` are skipped
        (ON CONFLICT DO NOTHING), so re-running ingestion of an unchanged
        document never duplicates rows. Callers should deduplicate by
        ``chunk_exists`` first when they need the semantic "already stored".

        RLS implications: every row is stamped with the owning user_id
        (chunk-level or repository-level); RLS WITH CHECK validates each row.
        """
        if not chunks:
            return 0
        uid_default = self.user_id
        values: list[dict[str, Any]] = []
        for c in chunks:
            uid = _to_uuid(c.user_id) if c.user_id else self._require_user(uid_default)
            values.append(
                {
                    "document_id": _to_uuid(c.document_id),
                    "user_id": uid,
                    "project": c.project,
                    "content": c.content,
                    "content_hash": c.content_hash,
                    "embedding": c.embedding,
                    "chunk_index": c.chunk_index,
                }
            )
        stmt = (
            pg_insert(models.Chunk)
            .values(values)
            .on_conflict_do_nothing(
                index_elements=["document_id", "chunk_index"]
            )
        )
        result = await self.session.execute(stmt)
        return result.rowcount or 0

    async def chunk_exists(self, document_id: str, content_hash: str) -> bool:
        """Chunk-level deduplication — True when an identical content_hash is
        already stored under this document for the bound user.

        RLS implications: scoped to the repository's bound user_id.
        """
        uid = self._require_user(None)
        count = await self.session.scalar(
            select(func.count())
            .select_from(models.Chunk)
            .where(
                models.Chunk.user_id == uid,
                models.Chunk.document_id == _to_uuid(document_id),
                models.Chunk.content_hash == content_hash,
            )
        )
        return (count or 0) > 0

    # ── Wiki pages ───────────────────────────────────────────────────────────

    async def upsert_wiki_page(
        self,
        user_id: str,
        project: str,
        title: str,
        content: str,
        source_doc_id: str | None,
        namespace: str = "summaries",
    ) -> str:
        """INSERT, or UPDATE content/source when
        ``(user_id, project, namespace, title)`` already exists. Returns the
        page_id (UUID string). ``namespace`` partitions the wiki store
        (V3 L11): 'summaries' | 'entities' | 'topics' | 'raw'.

        RLS implications: row is stamped with the caller's user_id; RLS
        policy on ``wiki_pages`` enforces ownership on write.
        """
        uid = self._require_user(user_id)
        stmt = (
            pg_insert(models.WikiPage)
            .values(
                user_id=uid,
                project=project,
                title=title,
                namespace=namespace,
                content=content,
                source_document_id=(
                    _to_uuid(source_doc_id) if source_doc_id else None
                ),
            )
            .on_conflict_do_update(
                index_elements=["user_id", "project", "namespace", "title"],
                set_={
                    "content": content,
                    "source_document_id": (
                        _to_uuid(source_doc_id) if source_doc_id else None
                    ),
                    "updated_at": func.now(),
                },
            )
            .returning(models.WikiPage.page_id)
        )
        page_id = (await self.session.execute(stmt)).scalar_one()
        return str(page_id)

    async def get_wiki_page(self, page_id: str, user_id: str) -> WikiPage | None:
        """Fetch one wiki page. Returns None when the page does not exist OR
        belongs to a different user — cross-user reads are indistinguishable
        from missing rows by design.

        RLS implications: double-scoped (explicit predicate + RLS policy).
        """
        uid = self._require_user(user_id)
        row = await self.session.scalar(
            select(models.WikiPage).where(
                models.WikiPage.page_id == _to_uuid(page_id),
                models.WikiPage.user_id == uid,
            )
        )
        if row is None:
            return None
        return WikiPage(
            page_id=str(row.page_id),
            title=row.title,
            content=row.content,
            project=row.project,
            source_document_id=str(row.source_document_id or ""),
            created_at=_iso(row.created_at),
            namespace=row.namespace,
        )

    async def list_wiki_pages(
        self, user_id: str, project: str | None = None
    ) -> list[WikiPage]:
        """The caller's wiki pages, newest first; ``project=None`` spans all
        of the user's projects.

        RLS implications: double-scoped (explicit predicate + RLS policy),
        same as every other read in this repository.
        """
        uid = self._require_user(user_id)
        conditions = [models.WikiPage.user_id == uid]
        if project is not None:
            conditions.append(models.WikiPage.project == project)
        rows = (
            await self.session.execute(
                select(models.WikiPage)
                .where(*conditions)
                .order_by(models.WikiPage.created_at.desc(), models.WikiPage.title)
            )
        ).scalars().all()
        return [
            WikiPage(
                page_id=str(row.page_id),
                title=row.title,
                content=row.content,
                project=row.project,
                source_document_id=str(row.source_document_id or ""),
                created_at=_iso(row.created_at),
                namespace=row.namespace,
            )
            for row in rows
        ]

    # ── Wiki change log (log.md — V3 L11 append-only audit trail) ──────────

    async def append_wiki_log(
        self, user_id: str, project: str, entry_line: str
    ) -> str:
        """Append one line to the project's append-only wiki change log
        (a reserved ``raw``-namespace page titled ``log.md``). Returns the
        page_id.

        The conflict branch appends at the SQL level
        (``content || :entry_line``) — a single atomic statement, so
        concurrent batch ingests never lose entries to a read-modify-write
        race.

        RLS implications: row is stamped with the caller's user_id; RLS
        policy on ``wiki_pages`` enforces ownership on write.
        """
        uid = self._require_user(user_id)
        stmt = (
            pg_insert(models.WikiPage)
            .values(
                user_id=uid,
                project=project,
                title="log.md",
                namespace="raw",
                content=WIKI_LOG_HEADER + entry_line,
                source_document_id=None,
            )
            .on_conflict_do_update(
                index_elements=["user_id", "project", "namespace", "title"],
                set_={
                    "content": models.WikiPage.content + entry_line,
                    "updated_at": func.now(),
                },
            )
            .returning(models.WikiPage.page_id)
        )
        return str((await self.session.execute(stmt)).scalar_one())

    async def read_wiki_log(self, user_id: str, project: str) -> str:
        """The project's log.md content; a header-only placeholder when no
        change has been recorded yet. Cross-user reads behave like an empty
        log (RLS hides foreign rows).

        RLS implications: double-scoped (explicit predicate + RLS policy).
        """
        uid = self._require_user(user_id)
        content = await self.session.scalar(
            select(models.WikiPage.content).where(
                models.WikiPage.user_id == uid,
                models.WikiPage.project == project,
                models.WikiPage.namespace == "raw",
                models.WikiPage.title == "log.md",
            )
        )
        return content or WIKI_LOG_EMPTY

    # ── Sessions & turns ─────────────────────────────────────────────────────

    async def get_or_create_session(
        self, user_id: str, project: str | None, session_id: str | None = None
    ) -> str:
        """Return ``session_id`` when it exists and belongs to this user;
        otherwise create a fresh session. A session_id owned by another user
        is treated as invalid and a new session is created — never returned.

        RLS implications: ownership verified explicitly and by RLS policy.
        """
        uid = self._require_user(user_id)
        if session_id is not None:
            existing = await self.session.scalar(
                select(models.Session.session_id).where(
                    models.Session.session_id == _to_uuid(session_id),
                    models.Session.user_id == uid,
                )
            )
            if existing is not None:
                return str(existing)
        row = models.Session(user_id=uid, project=project)
        self.session.add(row)
        await self.session.flush()
        return str(row.session_id)

    async def get_session(self, session_id: str, user_id: str) -> dict | None:
        """Session metadata for GET /api/v1/sessions/{session_id}. None when
        missing or owned by another user.

        RLS implications: double-scoped (explicit predicate + RLS policy).
        """
        uid = self._require_user(user_id)
        row = await self.session.scalar(
            select(models.Session).where(
                models.Session.session_id == _to_uuid(session_id),
                models.Session.user_id == uid,
            )
        )
        if row is None:
            return None
        return {
            "session_id": str(row.session_id),
            "user_id": str(row.user_id),
            "project": row.project,
            "created_at": _iso(row.created_at),
        }

    async def write_session_turn(self, turn: SessionTurn) -> str:
        """Persist one query-answer pair. Returns the turn_id (UUID string).
        Citations and eval_scores are stored as JSONB per the contract.

        RLS implications: turn is stamped with the caller's user_id; RLS
        policy on ``session_turns`` validates the write.
        """
        uid = self._require_user(turn.user_id)
        citations = [
            c.model_dump() if hasattr(c, "model_dump") else dict(c)
            for c in turn.citations
        ]
        eval_scores = (
            turn.eval_scores.model_dump()
            if turn.eval_scores is not None and hasattr(turn.eval_scores, "model_dump")
            else (dict(turn.eval_scores) if turn.eval_scores is not None else None)
        )
        row = models.SessionTurn(
            turn_id=_to_uuid(turn.turn_id) if turn.turn_id else None,
            session_id=_to_uuid(turn.session_id),
            user_id=uid,
            query=turn.query,
            answer=turn.answer,
            citations=citations,
            eval_scores=eval_scores,
        )
        if row.turn_id is None:  # server default may be None pre-flush
            row.turn_id = uuid_lib.uuid4()
        self.session.add(row)
        await self.session.flush()
        return str(row.turn_id)

    async def get_session_history(
        self, session_id: str, user_id: str, limit: int = 20
    ) -> list[SessionTurn]:
        """Last ``limit`` turns of a session, newest first.

        RLS implications: scoped to the owning user; a foreign session_id
        yields an empty list rather than an error.
        """
        uid = self._require_user(user_id)
        rows = (
            await self.session.scalars(
                select(models.SessionTurn)
                .where(
                    models.SessionTurn.session_id == _to_uuid(session_id),
                    models.SessionTurn.user_id == uid,
                )
                .order_by(models.SessionTurn.created_at.desc())
                .limit(limit)
            )
        ).all()
        return [self._turn_to_contract(row) for row in rows]

    @staticmethod
    def _turn_to_contract(row: models.SessionTurn) -> SessionTurn:
        """Map an ORM session_turns row to the contract SessionTurn schema."""
        return SessionTurn(
            turn_id=str(row.turn_id),
            session_id=str(row.session_id),
            user_id=str(row.user_id),
            query=row.query,
            answer=row.answer,
            citations=[Citation(**c) for c in (row.citations or [])],
            eval_scores=(
                EvalScores(**row.eval_scores) if row.eval_scores else None
            ),
            created_at=_iso(row.created_at),
        )


    async def search_vector(
        self,
        query_embedding: list[float],
        user_id: str,
        project: str | None,
        top_k: int = 10,
    ) -> list[ChunkSearchResult]:
        """Vector-only retrieval using pgvector cosine similarity."""

        uid = self._require_user(user_id)

        rows = (
            await self.session.execute(
                _VECTOR_SEARCH_SQL,
                {
                    "query_embedding": _vector_literal(query_embedding),
                    "user_id": uid,
                    "project": project,
                    "top_k": top_k,
                },
            )
        ).mappings().all()

        return [
            ChunkSearchResult(
                chunk_id=str(r["chunk_id"]),
                document_id=str(r["document_id"]),
                content=r["content"],
                project=r["project"],
                ann_rank=int(r["ann_rank"])
                if r["ann_rank"] is not None
                else None,
                bm25_rank=None,
                rrf_score=0.0,
                vector_score=float(r["vector_score"]),
            )
            for r in rows
        ]


    async def search_keyword(
        self,
        query_text: str,
        user_id: str,
        project: str | None,
        top_k: int = 10,
    ) -> list[ChunkSearchResult]:
        """Keyword-only retrieval using PostgreSQL tsvector search."""

        uid = self._require_user(user_id)

        rows = (
            await self.session.execute(
                _KEYWORD_SEARCH_SQL,
                {
                    "query_text": query_text,
                    "user_id": uid,
                    "project": project,
                    "top_k": top_k,
                },
            )
        ).mappings().all()

        return [
            ChunkSearchResult(
                chunk_id=str(r["chunk_id"]),
                document_id=str(r["document_id"]),
                content=r["content"],
                project=r["project"],
                ann_rank=None,
                bm25_rank=int(r["bm25_rank"])
                if r["bm25_rank"] is not None
                else None,
                rrf_score=0.0,
                vector_score=0.0,
            )
            for r in rows
        ]


# ── Hybrid search ────────────────────────────────────────────────────────

    async def search_hybrid(
        self,
        query_embedding: list[float],
        query_text: str,
        user_id: str,
        project: str | None,
        top_k: int = 10,
    ) -> list[ChunkSearchResult]:
        """Hybrid retrieval: pgvector HNSW cosine ANN + tsvector keyword
        search, fused server-side with reciprocal rank fusion (k=60),
        ordered by combined score. Returns candidate rows with both
        ``ann_rank`` and ``bm25_rank`` so ACCT-05 can re-rank.

        A single round-trip executes both signals (CTE + FULL OUTER JOIN).
        ``project=None`` searches across all of the user's projects.

        RLS implications: RLS is not enabled on live tables; the explicit
        ``user_id``/document predicates are the access control.
        """
        uid = self._require_user(user_id)

        rows = (
            await self.session.execute(
                _HYBRID_SEARCH_SQL,
                {
                    # text-literal form — see _vector_literal docstring.
                    "query_embedding": _vector_literal(query_embedding),
                    "query_text": query_text,
                    "user_id": uid,
                    "project": project,
                    "top_k": top_k,
                },
            )
        ).mappings().all()

        return [
            ChunkSearchResult(
                chunk_id=str(r["chunk_id"]),
                document_id=str(r["document_id"]),
                content=r["content"],
                project=r["project"],
                ann_rank=(
                    int(r["ann_rank"])
                    if r["ann_rank"] is not None
                    else None
                ),
                bm25_rank=(
                    int(r["bm25_rank"])
                    if r["bm25_rank"] is not None
                    else None
                ),
                rrf_score=float(r["rrf_score"]),
                vector_score=float(r["vector_score"]),
            )
            for r in rows
        ]
    # ── Eval logging ─────────────────────────────────────────────────────────

    async def write_eval_log(self, log_data: dict) -> str:
        """Insert one eval_logs row. ``log_data`` keys must be a subset of the
        eval_logs columns (whitelist-validated; unknown keys raise
        ValueError). Returns the log_id (UUID string).

        RLS implications: user_id from log_data stamps the row; RLS policy
        on ``eval_logs`` validates the write.
        """
        unknown = set(log_data) - _EVAL_LOG_COLUMNS
        if unknown:
            raise ValueError(f"Unknown eval_logs columns: {sorted(unknown)}")
        values = dict(log_data)
        for key in ("user_id", "turn_id", "document_id"):
            if values.get(key) is not None:
                values[key] = _to_uuid(values[key])
        row = models.EvalLog(**values)
        self.session.add(row)
        await self.session.flush()
        return str(row.log_id)

    async def get_eval_trends(self, user_id: str, days: int = 30) -> EvalTrend:
        """Daily mean faithfulness/relevance/context_precision over the last
        ``days`` days for ``query_eval`` rows. Missing days are back-filled
        with 0.0 so callers always receive exactly ``days`` data points.

        RLS implications: scoped to the owning user's eval rows.
        """
        uid = self._require_user(user_id)
        rows = (
            await self.session.execute(
                text(
                    """
                    SELECT DATE(created_at)              AS day,
                           AVG(faithfulness)             AS faithfulness,
                           AVG(relevance)                AS relevance,
                           AVG(context_precision)        AS context_precision
                    FROM eval_logs
                    WHERE log_type = 'query_eval'
                      AND user_id = :user_id
                      AND created_at >= NOW() - CAST(:days AS integer) * INTERVAL '1 day'
                    GROUP BY DATE(created_at)
                    ORDER BY day ASC
                    """
                ),
                {"user_id": uid, "days": days},
            )
        ).mappings().all()
        by_day: dict[date, Any] = {r["day"]: r for r in rows}

        today = datetime.now(UTC).date()
        dates: list[str] = []
        faithfulness: list[float] = []
        relevance: list[float] = []
        context_precision: list[float] = []
        for offset in range(days - 1, -1, -1):
            day = today - timedelta(days=offset)
            row = by_day.get(day)
            dates.append(day.isoformat())
            faithfulness.append(float(row["faithfulness"]) if row else 0.0)
            relevance.append(float(row["relevance"]) if row else 0.0)
            context_precision.append(float(row["context_precision"]) if row else 0.0)
        return EvalTrend(
            dates=dates,
            faithfulness=faithfulness,
            relevance=relevance,
            context_precision=context_precision,
        )

    async def get_eval_drilldown(
        self, query_id: str, user_id: str
    ) -> EvalDrilldown | None:
        """Full detail for one scored query: eval_logs joined to
        session_turns on turn_id. ``query_id`` is the turn_id (as exposed by
        ``/api/v1/eval/query/{query_id}``). Returns None when missing or not
        owned by this user.

        RLS implications: both sides of the join are scoped to the user.
        """
        uid = self._require_user(user_id)
        qid = _to_uuid(query_id)
        row = (
            await self.session.execute(
                select(models.EvalLog, models.SessionTurn)
                .join(
                    models.SessionTurn,
                    models.EvalLog.turn_id == models.SessionTurn.turn_id,
                )
                .where(
                    models.EvalLog.user_id == uid,
                    models.EvalLog.log_type == "query_eval",
                    models.EvalLog.turn_id == qid,
                )
            )
        ).first()
        if row is None:
            return None
        log, turn = row
        return EvalDrilldown(
            query_id=str(qid),
            query=turn.query,
            answer_preview=turn.answer[:200],
            scores=EvalScores(
                faithfulness=log.faithfulness or 0.0,
                relevance=log.relevance or 0.0,
                context_precision=log.context_precision or 0.0,
                hallucination_blocked=bool(log.hallucination_blocked),
                result=log.result or "block",
            ),
            retrieved_chunks=[Citation(**c) for c in (turn.citations or [])],
            created_at=_iso(turn.created_at),
        )

    # ── Activity tracking & chargeback (V3 L13) ────────────────────────

    async def write_activity_log(self, log_data: dict) -> str:
        """Insert one activity_logs row. ``log_data`` keys must be a subset of
        the activity_logs columns (whitelist-validated; unknown keys raise
        ValueError). Returns the log_id (UUID string).

        Privacy contract: counters and model id only — never query/answer
        text. ``users`` is not RLS-scoped on the FK target; the row itself
        carries the acting user's UUID.
        """
        unknown = set(log_data) - _ACTIVITY_LOG_COLUMNS
        if unknown:
            raise ValueError(f"Unknown activity_logs columns: {sorted(unknown)}")
        values = dict(log_data)
        if values.get("user_id") is not None:
            values["user_id"] = _to_uuid(values["user_id"])
        row = models.ActivityLog(**values)
        self.session.add(row)
        await self.session.flush()
        return str(row.log_id)

    async def refresh_chargeback_view(self) -> None:
        """Refresh the chargeback_summary materialised view.

        Uses CONCURRENTLY (non-blocking) when the view has been populated
        once; falls back to a blocking refresh on first/empty state, where
        CONCURRENTLY is not permitted.
        """
        try:
            await self.session.execute(
                text("REFRESH MATERIALIZED VIEW CONCURRENTLY chargeback_summary")
            )
        except Exception:
            await self.session.execute(
                text("REFRESH MATERIALIZED VIEW chargeback_summary")
            )

    async def get_chargeback_summary(
        self,
        period: str | None = None,
        email: str | None = None,
        department: str | None = None,
    ) -> list[dict[str, Any]]:
        """Rows from the chargeback_summary materialised view.

        ``period`` filters by billing month in ``YYYY-MM`` form; ``email``
        narrows to a single user; ``department`` narrows to one email
        domain (an ``@``-bearing value is treated as an exact email).
        Admin-only at the API layer — the view spans all users by design
        (that is what chargeback means).
        """
        sql = (
            "SELECT to_char(billing_period, 'YYYY-MM') AS billing_period,"
            "       email, COALESCE(model_used, '') AS model_used,"
            "       request_count, total_tokens, avg_latency_ms "
            "FROM chargeback_summary WHERE 1=1"
        )
        params: dict[str, Any] = {}
        if period is not None:
            sql += " AND to_char(billing_period, 'YYYY-MM') = :period"
            params["period"] = period
        if email is not None:
            sql += " AND email = :email"
            params["email"] = email
        if department is not None:
            if "@" in department:
                sql += " AND email = :department"
            else:
                sql += " AND split_part(email, '@', 2) = :department"
            params["department"] = department
        sql += " ORDER BY billing_period DESC, email, model_used"
        rows = (await self.session.execute(text(sql), params)).mappings().all()
        return [
            {
                "billing_period": r["billing_period"],
                "email": r["email"],
                "model_used": r["model_used"],
                "request_count": int(r["request_count"]),
                "total_tokens": int(r["total_tokens"]),
                "avg_latency_ms": round(float(r["avg_latency_ms"]), 1),
            }
            for r in rows
        ]

    async def export_chargeback_csv(
        self,
        period: str | None = None,
        email: str | None = None,
        department: str | None = None,
    ) -> str:
        """The chargeback summary as CSV text (header + rows)."""
        rows = await self.get_chargeback_summary(
            period=period, email=email, department=department
        )
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "billing_period",
                "email",
                "model_used",
                "request_count",
                "total_tokens",
                "avg_latency_ms",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["billing_period"],
                    r["email"],
                    r["model_used"],
                    r["request_count"],
                    r["total_tokens"],
                    r["avg_latency_ms"],
                ]
            )
        return buf.getvalue()
