"""SQLAlchemy 2.0 async ORM models for the Privacy-Optimised RAG System.

Owner: ACCT-01 (Database & Schema Team)
Source of truth: shared/contracts/02_SHARED_CONTRACTS.md Part D — these models
must match the contract DDL exactly. Any change requires a PM-approved
contract change and an Alembic migration.

Tables:
    users              — CF Access email -> internal UUID mapping (no RLS)
    documents          — ingested source file metadata (RLS per user_id)
    chunks             — text chunks + 768-dim pgvector embeddings (RLS per user_id)
    wiki_pages         — structured knowledge pages (RLS per user_id)
    sessions           — conversation session metadata (RLS per user_id)
    session_turns      — query-answer pairs with citations + eval scores (RLS per user_id)
    eval_logs          — eval scores per query AND ingestion logs (RLS per user_id)
    activity_logs      — L13 activity tracking: per-request usage counters (chargeback)
    graph_runs         — one row per tracked graph-workflow execution (RLS per user_id)
    graph_run_nodes    — one row per node invocation linked to graph_runs (RLS per user_id via run_id)
    graph_workflow_evaluations — one row per workflow-evaluation result (RLS per user_id via run_id)

Notes:
    * All primary keys are UUIDs with server-side ``gen_random_uuid()``.
    * All timestamps are TIMESTAMPTZ (timezone-aware).
    * ``chunks.tsv`` is a stored generated tsvector column — never write to it.
    * RLS policies are defined in ``rls_policies.sql`` / migrations, not here.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    Computed,
    Float,
    ForeignKey,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMPTZ, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

#: Embedding dimensionality — nomic-embed-text output (contract-fixed, do not change).
EMBEDDING_DIM = 768

#: Server-side defaults shared across tables.
_UUID_DEFAULT = text("gen_random_uuid()")
_NOW_DEFAULT = text("NOW()")


def _utcnow() -> datetime:
    """Timezone-aware client-side default for onupdate hooks."""
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for all ACCT-01 owned tables."""


class User(Base):
    """CF Access email to internal UUID mapping.

    Populated on the first successful JWT validation by ACCT-06 auth
    middleware via ``Repository.get_or_create_user``. This table is NOT
    RLS-scoped (it is the identity root); access is controlled at the
    application layer.
    """

    __tablename__ = "users"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=_UUID_DEFAULT
    )
    email: Mapped[str] = mapped_column(Text, unique=True, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT, onupdate=_utcnow
    )

    documents: Mapped[list["Document"]] = relationship(back_populates="owner")
    wiki_pages: Mapped[list["WikiPage"]] = relationship(back_populates="owner")
    sessions: Mapped[list["Session"]] = relationship(back_populates="owner")


class Document(Base):
    """Ingested source file metadata. RLS-scoped per user_id.

    ``UNIQUE(user_id, project, file_path)`` enforces one row per file path
    inside a user's project namespace; ``content_hash`` (SHA-256 hex) drives
    deduplication on re-ingestion.
    """

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint(
            "user_id", "project", "file_path", name="uq_documents_user_project_path"
        ),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=_UUID_DEFAULT
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("users.user_id"), nullable=False, index=True
    )
    project: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    # 'md','txt','pdf','html','json','csv','docx','code'
    file_type: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT, onupdate=_utcnow
    )

    owner: Mapped["User"] = relationship(back_populates="documents")
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )
    wiki_pages: Mapped[list["WikiPage"]] = relationship(back_populates="source_document")


class Chunk(Base):
    """Text chunk + 768-dim pgvector embedding. RLS-scoped per user_id.

    Indexes (contract-critical):
        * ``chunks_hnsw_idx`` — HNSW ANN index, cosine ops, m=16, ef_construction=64
        * ``chunks_gin_idx``  — GIN index over the generated ``tsv`` tsvector
        * ``chunks_project_idx`` — B-tree ``(user_id, project)`` namespace scoping

    ``tsv`` is GENERATED ALWAYS AS (to_tsvector('english', content)) STORED —
    writes must never target this column.
    """

    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "chunk_index", name="uq_chunks_document_chunk_index"
        ),
        Index(
            "chunks_hnsw_idx",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("chunks_gin_idx", "tsv", postgresql_using="gin"),
        Index("chunks_project_idx", "user_id", "project"),
    )

    chunk_id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=_UUID_DEFAULT
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID,
        ForeignKey("documents.document_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("users.user_id"), nullable=False
    )
    project: Mapped[str] = mapped_column(Text, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(Text, nullable=False)
    tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', content)", persisted=True),
        nullable=False,
    )
    # NULL until the EmbeddingService (ACCT-04) has produced the vector.
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT
    )

    document: Mapped["Document"] = relationship(back_populates="chunks")


class WikiPage(Base):
    """Structured knowledge page derived from ingested entities.

    RLS-scoped per user_id. ``UNIQUE(user_id, project, namespace, title)``
    backs the ``Repository.upsert_wiki_page`` ON CONFLICT path — re-ingesting
    the same title inside a project updates the existing page instead of
    duplicating it. ``namespace`` (V3 L11) partitions the wiki store into
    ``summaries`` / ``entities`` / ``topics`` / ``raw``.
    """

    __tablename__ = "wiki_pages"
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "project",
            "namespace",
            "title",
            name="uq_wiki_pages_user_project_ns_title",
        ),
        Index("wiki_pages_lookup_idx", "user_id", "project"),
    )

    page_id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=_UUID_DEFAULT
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("users.user_id"), nullable=False
    )
    project: Mapped[str] = mapped_column(Text, nullable=False)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    #: L11 wiki namespace — 'summaries' | 'entities' | 'topics' | 'raw'.
    namespace: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'summaries'")
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    source_document_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID, ForeignKey("documents.document_id")
    )
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT, onupdate=_utcnow
    )

    owner: Mapped["User"] = relationship(back_populates="wiki_pages")
    source_document: Mapped["Document | None"] = relationship(
        back_populates="wiki_pages"
    )


class Session(Base):
    """Conversation session metadata. RLS-scoped per user_id."""

    __tablename__ = "sessions"

    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=_UUID_DEFAULT
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("users.user_id"), nullable=False, index=True
    )
    project: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT
    )

    owner: Mapped["User"] = relationship(back_populates="sessions")
    turns: Mapped[list["SessionTurn"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )


class SessionTurn(Base):
    """One query-answer pair with citations and eval scores. RLS-scoped per user_id.

    ``citations`` is JSONB holding an array of Citation contract objects;
    ``eval_scores`` is JSONB holding an EvalScores contract object (nullable
    until ACCT-07 scores the answer).
    """

    __tablename__ = "session_turns"
    __table_args__ = (
        Index(
            "session_turns_session_idx",
            "session_id",
            text("created_at DESC"),
        ),
    )

    turn_id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=_UUID_DEFAULT
    )
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID,
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        nullable=False,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("users.user_id"), nullable=False
    )
    query: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[list] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    eval_scores: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT
    )

    session: Mapped["Session"] = relationship(back_populates="turns")


class EvalLog(Base):
    """One row per scored query (``query_eval``) or ingestion event (``ingest_log``).

    RLS-scoped per user_id. The table is intentionally wide: query-eval rows
    populate the score columns, ingest rows populate document_id/chunk_count/
    embedding_duration_ms. ``log_type`` discriminates.
    """

    __tablename__ = "eval_logs"
    __table_args__ = (
        Index("eval_logs_user_idx", "user_id", text("created_at DESC")),
        Index("eval_logs_type_idx", "log_type", text("created_at DESC")),
    )

    log_id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=_UUID_DEFAULT
    )
    log_type: Mapped[str] = mapped_column(Text, nullable=False)  # query_eval | ingest_log
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID, ForeignKey("users.user_id")
    )
    project: Mapped[str | None] = mapped_column(Text)
    # Query-eval fields
    turn_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID, ForeignKey("session_turns.turn_id")
    )
    faithfulness: Mapped[float | None] = mapped_column(Float)
    relevance: Mapped[float | None] = mapped_column(Float)
    context_precision: Mapped[float | None] = mapped_column(Float)
    hallucination_blocked: Mapped[bool | None] = mapped_column(Boolean)
    result: Mapped[str | None] = mapped_column(Text)  # pass | warn | block
    # Ingest-log fields
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID, ForeignKey("documents.document_id")
    )
    chunk_count: Mapped[int | None] = mapped_column(Integer)
    embedding_duration_ms: Mapped[int | None] = mapped_column(Integer)
    # Common
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT
    )


# ── Graph-workflow evaluation constants (V3 Layer 14) ─────────────────────────────

WORKFLOW_QUERY = "query"
WORKFLOW_INGESTION = "ingestion"
WORKFLOW_LINT = "lint"
WORKFLOW_NAMES = frozenset({WORKFLOW_QUERY, WORKFLOW_INGESTION, WORKFLOW_LINT})

GRAPH_VERSION_QUERY = "query_v1"
GRAPH_VERSION_INGESTION = "ingestion_v1"
GRAPH_VERSION_LINT = "lint_v1"

ENGINE_LANGGRAPH = "langgraph"
ENGINE_LINEAR_FALLBACK = "linear_fallback"

RUN_STATUS_RUNNING = "running"
RUN_STATUS_SUCCEEDED = "succeeded"
RUN_STATUS_FAILED = "failed"

VERDICT_PASS = "pass"
VERDICT_FAIL = "fail"
VERDICT_WARN = "warn"
VERDICT_ERROR = "error"
VERDICT_SKIPPED = "skipped"
VERDICT_UNASSESSED = "unassessed"

ENV_TEST = "test"
ENV_EVALUATION = "evaluation"
ENV_RUNTIME = "runtime"

NODE_STATUS_RUNNING = "running"
NODE_STATUS_SUCCEEDED = "succeeded"
NODE_STATUS_FAILED = "failed"


class ActivityLog(Base):
    """One row per tracked request (V3 L13 — activity tracking & chargeback).

    Privacy contract: only the user UUID, action name, token/latency counters
    and model id are recorded — NEVER query text or answer content. Feeds the
    ``chargeback_summary`` materialised view (created by infra/scripts/
    migrate.sh, not by create_all).
    """

    __tablename__ = "activity_logs"
    __table_args__ = (
        Index("idx_activity_user", "user_id", text("created_at DESC")),
    )

    log_id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=_UUID_DEFAULT
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("users.user_id"), nullable=False
    )
    action: Mapped[str] = mapped_column(Text, nullable=False)  # query | ingest | eval ...
    tokens_used: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    latency_ms: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0")
    )
    model_used: Mapped[str | None] = mapped_column(Text)
    project: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT
    )


class GraphRun(Base):
    __tablename__ = "graph_runs"
    __table_args__ = (
        Index("graph_runs_user_idx", "user_id", text("created_at DESC")),
        Index("graph_runs_workflow_idx", "workflow_name", text("created_at DESC")),
        Index("graph_runs_version_idx", "graph_version"),
        Index("graph_runs_status_idx", "status"),
        Index("graph_runs_test_case_idx", "test_case_id"),
        Index("graph_runs_parent_run_idx", "parent_run_id"),
    )

    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=_UUID_DEFAULT
    )
    workflow_name: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    graph_version: Mapped[str] = mapped_column(Text, nullable=False)
    execution_engine: Mapped[str] = mapped_column(Text, nullable=False)
    execution_environment: Mapped[str] = mapped_column(Text, nullable=False)
    test_case_id: Mapped[uuid.UUID | None] = mapped_column(UUID, nullable=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID, ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True
    )
    parent_run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID, ForeignKey("graph_runs.run_id", ondelete="SET NULL"), nullable=True
    )
    status: Mapped[str] = mapped_column(
        Text, nullable=False, default=RUN_STATUS_RUNNING
    )
    started_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT
    )
    finished_at: Mapped[datetime | None] = mapped_column(TIMESTAMPTZ, nullable=True)
    execution_duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    final_verdict: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_type: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    input_fingerprint: Mapped[str | None] = mapped_column(Text, nullable=True)
    final_state_summary: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    trace_metadata: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT
    )


class GraphRunNode(Base):

    __tablename__ = "graph_run_nodes"
    __table_args__ = (
        Index("graph_run_nodes_run_idx", "run_id", "sequence_index"),
        Index("graph_run_nodes_name_idx", "node_name"),
    )

    node_event_id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=_UUID_DEFAULT
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("graph_runs.run_id", ondelete="CASCADE"), nullable=False
    )
    node_name: Mapped[str] = mapped_column(Text, nullable=False)
    sequence_index: Mapped[int] = mapped_column(Integer, nullable=False)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, default=NODE_STATUS_RUNNING
    )
    started_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT
    )
    finished_at: Mapped[datetime | None] = mapped_column(TIMESTAMPTZ, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    input_summary: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    output_summary: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    state_change_summary: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    next_node: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_type: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    event_metadata: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT
    )


class GraphWorkflowEvaluation(Base):

    __tablename__ = "graph_workflow_evaluations"
    __table_args__ = (
        Index("graph_evals_run_idx", "run_id"),
        Index("graph_evals_workflow_idx", "workflow_name"),
        Index("graph_evals_version_idx", "graph_version"),
        Index("graph_evals_test_case_idx", "test_case_id"),
        Index("graph_evals_scope_idx", "evaluation_scope"),
        Index("graph_evals_verdict_idx", "final_verdict"),
        Index("graph_evals_evaluated_idx", text("evaluated_at DESC")),
    )

    evaluation_id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=_UUID_DEFAULT
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("graph_runs.run_id", ondelete="CASCADE"), nullable=False
    )
    workflow_name: Mapped[str] = mapped_column(Text, nullable=False)
    graph_version: Mapped[str] = mapped_column(Text, nullable=False)
    test_case_id: Mapped[uuid.UUID | None] = mapped_column(UUID, nullable=True)
    evaluation_scope: Mapped[str] = mapped_column(Text, nullable=False)
    evaluator_name: Mapped[str] = mapped_column(Text, nullable=False)
    evaluator_version: Mapped[str] = mapped_column(Text, nullable=False)
    metrics: Mapped[dict] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    expected_vs_actual: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    failed_checks: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    diagnostic_reasons: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    final_verdict: Mapped[str | None] = mapped_column(Text, nullable=True)
    evaluation_duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    evaluated_at: Mapped[datetime] = mapped_column(
        TIMESTAMPTZ, nullable=False, server_default=_NOW_DEFAULT
    )