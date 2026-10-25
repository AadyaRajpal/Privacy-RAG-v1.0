"""In-memory test doubles shared by the unit and integration suites.

``FakeStore`` + ``FakeRepository`` mirror the semantics of
``app.database.repository.Repository`` (None-for-missing, cross-user reads
indistinguishable from missing rows, explicit user_id scoping) without a
live PostgreSQL, so streaming/auth tests stay hermetic and deterministic.
"""

from __future__ import annotations

import math
import uuid as uuid_lib

from app.database.repository import (
    ChunkInsert,
    ChunkSearchResult,
    EvalTrend,
    SessionTurn,
    WikiPage,
)
from app.wiki.catalog import WIKI_LOG_EMPTY, WIKI_LOG_HEADER

USER_A = str(uuid_lib.uuid4())
USER_B = str(uuid_lib.uuid4())

#: Two deterministic hybrid-search hits — rank 1 in both signals so the
#: client-side RRF normalises to 1.0 and passes the pre-flight gate.
_CHUNK_A_ID = str(uuid_lib.uuid4())
_CHUNK_B_ID = str(uuid_lib.uuid4())


def default_search_rows() -> list[ChunkSearchResult]:
    return [
        ChunkSearchResult(
            chunk_id=_CHUNK_A_ID,
            document_id=str(uuid_lib.uuid4()),
            content="HNSW indexing builds a multi-layer proximity graph.",
            project="integration-corpus",
            ann_rank=1,
            bm25_rank=1,
            rrf_score=2.0 / 61.0,
            vector_score=0.8,
        ),
        ChunkSearchResult(
            chunk_id=_CHUNK_B_ID,
            document_id=str(uuid_lib.uuid4()),
            content="Reciprocal rank fusion merges vector and keyword ranks.",
            project="integration-corpus",
            ann_rank=2,
            bm25_rank=2,
            rrf_score=2.0 / 62.0,
            vector_score=0.75,
        ),
    ]


class FakeStore:
    """Tenant-scoped in-memory data shared across request repositories."""

    def __init__(self) -> None:
        self.documents: dict[str, dict] = {}
        self.chunks: list[ChunkInsert] = []
        self.wiki_pages: dict[str, tuple[str, WikiPage]] = {}  # id -> (owner, page)
        self.sessions: dict[str, tuple[str, dict]] = {}  # id -> (owner, meta)
        self.turns: list[SessionTurn] = []
        self.eval_logs: list[dict] = []
        #: Hybrid-search behaviour knobs for scenario tests.
        self.search_rows: list[ChunkSearchResult] | None = None
        self.search_error: Exception | None = None
        self.document_exists: bool = False


class FakeRepository:
    """Drop-in replacement for ``Repository`` over a :class:`FakeStore`.

    Ownership rules follow the production repository: reads scoped to the
    bound user, cross-user lookups behave exactly like missing rows.
    """

    def __init__(self, user_id: str, store: FakeStore) -> None:
        self.user_id = user_id
        self.store = store
        self.session = _MockSession()

    # ── Minimal async session stand-in for recorder unit tests ──────────────────────────


class _MockSession:
    """Minimal async session stand-in for recorder unit tests."""

    def __init__(self) -> None:
        self.added = []
        self.flushed = 0

    def add(self, obj):
        self.added.append(obj)

    async def flush(self):
        self.flushed += 1

    async def get(self, cls, ident):
        if cls.__name__ == "GraphRunNode":
            for obj in reversed(self.added):
                if hasattr(obj, "node_event_id") and str(obj.node_event_id) == str(ident):
                    return obj
        if cls.__name__ == "GraphRun":
            for obj in reversed(self.added):
                if hasattr(obj, "run_id") and str(obj.run_id) == str(ident):
                    return obj
        return None
    #: The production pipeline calls these around the embedding phase; the
    #: in-memory store has no pooled connection, so both are intentional
    #: no-ops that keep the double faithful to the Repository surface.

    async def apply_rls_context(self, user_id: str | None = None) -> None:
        return None

    async def end_read_transaction(self) -> None:
        return None

    # ── Sessions & turns (query agent) ──────────────────────────────────────

    async def get_or_create_session(
        self, user_id: str, project: str | None, session_id: str | None = None
    ) -> str:
        if session_id is not None:
            existing = self.store.sessions.get(session_id)
            if existing is not None and existing[0] == self.user_id:
                return session_id
        sid = str(uuid_lib.uuid4())
        self.store.sessions[sid] = (
            self.user_id,
            {
                "session_id": sid,
                "user_id": self.user_id,
                "project": project,
                "created_at": "2026-01-01T00:00:00+00:00",
            },
        )
        return sid

    async def get_session(self, session_id: str, user_id: str) -> dict | None:
        entry = self.store.sessions.get(session_id)
        if entry is None or entry[0] != self.user_id:
            return None
        return entry[1]

    async def write_session_turn(self, turn: SessionTurn) -> str:
        turn_id = turn.turn_id or str(uuid_lib.uuid4())
        stored = turn.model_copy(update={"turn_id": turn_id})
        self.store.turns.append(stored)
        return turn_id

    async def get_session_history(
        self, session_id: str, user_id: str, limit: int = 20
    ) -> list[SessionTurn]:
        turns = [
            t
            for t in self.store.turns
            if t.session_id == session_id and t.user_id == self.user_id
        ]
        return list(reversed(turns))[:limit]

    # ── Retrieval ────────────────────────────────────────────────────────────

    async def search_hybrid(
        self,
        query_embedding: list[float],
        query_text: str,
        user_id: str,
        project: str | None,
        top_k: int = 10,
    ) -> list[ChunkSearchResult]:
        if self.store.search_error is not None:
            raise self.store.search_error
        rows = (
            self.store.search_rows
            if self.store.search_rows is not None
            else default_search_rows()
        )
        return rows[:top_k]

    # ── Ingestion ────────────────────────────────────────────────────────────

    async def document_exists(
        self, user_id: str, project: str, file_path: str, content_hash: str
    ) -> bool:
        return self.store.document_exists

    async def insert_document(
        self,
        user_id: str,
        project: str,
        file_path: str,
        content_hash: str,
        file_type: str,
    ) -> str:
        document_id = str(uuid_lib.uuid4())
        self.store.documents[document_id] = {
            "user_id": user_id,
            "project": project,
            "file_path": file_path,
            "content_hash": content_hash,
            "file_type": file_type,
        }
        return document_id

    async def insert_chunks(self, chunks: list[ChunkInsert]) -> int:
        self.store.chunks.extend(chunks)
        return len(chunks)

    async def upsert_wiki_page(
        self,
        user_id: str,
        project: str,
        title: str,
        content: str,
        source_doc_id: str | None,
        namespace: str = "summaries",
    ) -> str:
        for page_id, (owner, page) in self.store.wiki_pages.items():
            if (
                owner == self.user_id
                and page.project == project
                and page.namespace == namespace
                and page.title == title
            ):
                self.store.wiki_pages[page_id] = (
                    owner,
                    page.model_copy(update={"content": content}),
                )
                return page_id
        page_id = str(uuid_lib.uuid4())
        self.store.wiki_pages[page_id] = (
            self.user_id,
            WikiPage(
                page_id=page_id,
                title=title,
                content=content,
                project=project,
                source_document_id=source_doc_id or "",
                created_at="2026-01-01T00:00:00+00:00",
                namespace=namespace,
            ),
        )
        return page_id

    async def get_wiki_page(self, page_id: str, user_id: str) -> WikiPage | None:
        entry = self.store.wiki_pages.get(page_id)
        if entry is None or entry[0] != self.user_id:
            return None
        return entry[1]

    async def list_wiki_pages(
        self, user_id: str, project: str | None = None
    ) -> list[WikiPage]:
        pages = [
            page
            for owner, page in self.store.wiki_pages.values()
            if owner == self.user_id
            and (project is None or page.project == project)
        ]
        return sorted(pages, key=lambda p: p.title)

    # ── Wiki change log (log.md — V3 L11) ─────────────────────────────

    async def append_wiki_log(
        self, user_id: str, project: str, entry_line: str
    ) -> str:
        for page_id, (owner, page) in self.store.wiki_pages.items():
            if (
                owner == self.user_id
                and page.project == project
                and page.namespace == "raw"
                and page.title == "log.md"
            ):
                self.store.wiki_pages[page_id] = (
                    owner,
                    page.model_copy(update={"content": page.content + entry_line}),
                )
                return page_id
        return await self.upsert_wiki_page(
            user_id, project, "log.md", WIKI_LOG_HEADER + entry_line, None,
            namespace="raw",
        )

    async def read_wiki_log(self, user_id: str, project: str) -> str:
        for owner, page in self.store.wiki_pages.values():
            if (
                owner == self.user_id
                and page.project == project
                and page.namespace == "raw"
                and page.title == "log.md"
            ):
                return page.content
        return WIKI_LOG_EMPTY

    # ── Eval logging ─────────────────────────────────────────────────────────

    async def write_eval_log(self, log_data: dict) -> str:
        record = dict(log_data)
        record["log_id"] = str(uuid_lib.uuid4())
        self.store.eval_logs.append(record)
        return record["log_id"]

    async def get_eval_trends(self, user_id: str, days: int = 30) -> EvalTrend:
        return EvalTrend(
            dates=[f"2026-01-{(d % 28) + 1:02d}" for d in range(days)],
            faithfulness=[0.0] * days,
            relevance=[0.0] * days,
            context_precision=[0.0] * days,
        )

    async def get_eval_drilldown(self, query_id: str, user_id: str):
        return None


class FakeEmbeddingService:
    """Deterministic unit-vector embedder — no Ollama required."""

    DIM = 768

    def __init__(self, fail_indexes: set[int] | None = None) -> None:
        self.calls: list[str] = []
        self.fail_indexes = fail_indexes or set()

    async def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        return [1.0 / math.sqrt(self.DIM)] * self.DIM

    async def embed_batch(
        self, texts: list[str], *, strict: bool = False
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for index, text in enumerate(texts):
            if index in self.fail_indexes:
                if strict:
                    # Mirror EmbeddingService strict mode: fail the batch
                    # instead of substituting a zero vector.
                    from app.ingestion.pipeline import EmbeddingError

                    raise EmbeddingError(
                        f"fake embedding failed at index {index}"
                    )
                vectors.append([0.0] * self.DIM)
                continue
            vectors.append(await self.embed(text))
        return vectors


class FakeGenerationService:
    """Scripted token streamer standing in for local Ollama generation."""

    def __init__(self, tokens: list[str] | None = None, fail: bool = False) -> None:
        self.tokens = tokens if tokens is not None else [
            "HNSW ", "indexes ", "are ", "fast. ",
        ]
        self.fail = fail
        self.generate_calls: list[str] = []

    async def generate_stream(
        self,
        query: str,
        retrieved_chunks,
        session_turn_id: str,
        abort_event=None,
    ):
        self.generate_calls.append(query)
        if self.fail:
            raise ConnectionError("ollama unavailable")
        for token in self.tokens:
            if abort_event is not None and abort_event.is_set():
                return
            yield token

    def extract_citations(self, answer_text: str, retrieved_chunks):
        from app.query.agent import GenerationService

        return GenerationService.extract_citations(self, answer_text, retrieved_chunks)
