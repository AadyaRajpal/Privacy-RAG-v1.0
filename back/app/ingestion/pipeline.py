"""Ingestion pipeline and embedding service — ACCT-04 (VS-2).

Two production components:

``EmbeddingService``
    Wraps the local Ollama ``nomic-embed-text`` model. Privacy requirement
    (NFR): ZERO external HTTP calls — the client is constructed with the
    Ollama base URL as ``base_url`` and every request goes through relative
    paths, so nothing can leave localhost:11434.

``IngestionPipeline``
    4-node state machine mirroring the LangGraph design in
    ``TeamPseudocode/TEAM_04_INGESTION_IMPL.md``:

        parse → extract_entities (wiki) → embed_and_write → write_wiki

    The wiki upsert runs LAST so its row is never held uncommitted while a
    slow embedding batch runs — concurrent files whose titles collide would
    otherwise block on the ON CONFLICT unique index until the 30s asyncpg
    command timeout cancels the statement.

    Implemented as plain async node functions over a typed state so the
    pipeline runs without a LangGraph runtime installed (the node topology
    is identical; swapping in ``langgraph.graph.StateGraph`` later is a
    one-line change per node).

All DB writes go through :class:`app.database.repository.Repository`
(pgvector storage of ``chunks.embedding``) — this module issues no raw SQL.

TODO(integration:ACCT-02): Ollama must be running with nomic-embed-text
    pulled; check /readyz for ollama=ok before the first embed call.
TODO(integration:ACCT-03): the ingest router (routers/ingest.py) mounts
    :func:`ingest_project`; this module stays router-free.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from ..core.db import get_session_factory
from ..core.metrics import (
    EMBEDDING_DURATION_SECONDS,
    INGEST_CHUNKS_TOTAL,
    OLLAMA_REQUEST_DURATION_SECONDS,
)
from ..database.repository import ChunkInsert, Repository
from ..llm_router import get_llm_router
from ..wiki.catalog import format_log_entry, parse_key_concepts
from .parsers import SUPPORTED_EXTENSIONS, Chunk, get_parser

logger = logging.getLogger("app.ingestion.pipeline")

# ── Configuration (env-driven; app.core.config optional) ────────────────────

#: Contract-fixed embedding dimensionality (nomic-embed-text output).
EMBEDDING_DIM = 768
#: Local Ollama endpoint — the ONLY network target this module may touch.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
#: Embedding model name (contract: nomic-embed-text).
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
#: Wiki-extraction generation model (local only).
OLLAMA_WIKI_MODEL = os.getenv("OLLAMA_WIKI_MODEL", "llama3.2:3b")
#: Hard cap per source file (protects the pipeline from huge uploads).
MAX_FILE_SIZE_MB = float(os.getenv("INGEST_MAX_FILE_MB", "50"))
#: Embedding batches are issued in groups of this size (throughput NFR-1.5).
EMBED_BATCH_SIZE = 10
#: Concurrent embedding calls — matched to Ollama's OLLAMA_NUM_PARALLEL so
#: requests never queue behind each other and trip the client read timeout
#: (a queued batch of 10 against 2 workers produced zero-vector chunks).
EMBED_MAX_CONCURRENT = max(2, int(os.getenv("OLLAMA_NUM_PARALLEL", "2")))
#: Bounded retries for transient Ollama transport faults (connect/read/pool
#: timeouts, connection resets) during embedding. Non-transient errors
#: (wrong-dim ValueError, HTTP 4xx) are NOT retried and fail fast.
EMBED_MAX_RETRIES = max(0, int(os.getenv("EMBED_MAX_RETRIES", "3")))
#: Base backoff (seconds) between embedding retries; doubles each attempt.
#: Tests set this to 0 to stay fast and deterministic.
EMBED_RETRY_BASE_S = float(os.getenv("EMBED_RETRY_BASE_S", "0.5"))
#: Wiki-extraction generation is CPU-bound and slow on the local box (a
#: single /api/generate can take ~90s). Batch ingest runs up to 5 files
#: concurrently; 5 queued generates against OLLAMA_NUM_PARALLEL=2 all died
#: with ReadTimeout at the old 60s budget, so every page fell back to the
#: placeholder summary. Serialize extraction and give it a real budget.
WIKI_EXTRACT_MAX_CONCURRENT = max(1, int(os.getenv("WIKI_EXTRACT_MAX_CONCURRENT", "1")))
WIKI_EXTRACT_TIMEOUT_SECONDS = float(os.getenv("WIKI_EXTRACT_TIMEOUT_S", "300"))
#: Cap the summary output so generation stays short even if the model rambles.
WIKI_EXTRACT_MAX_TOKENS = int(os.getenv("WIKI_EXTRACT_MAX_TOKENS", "512"))

_wiki_sem: asyncio.Semaphore | None = None


def _wiki_semaphore() -> asyncio.Semaphore:
    """Lazy per-event-loop semaphore bounding concurrent /api/generate calls."""
    global _wiki_sem
    if _wiki_sem is None:
        _wiki_sem = asyncio.Semaphore(WIKI_EXTRACT_MAX_CONCURRENT)
    return _wiki_sem


def _is_local_only(url: str) -> bool:
    """Guard: the Ollama endpoint must be a loopback address (privacy NFR)."""
    host = httpx.URL(url).host
    return host in {"localhost", "127.0.0.1", "ollama", "::1", "0.0.0.0", "host.docker.internal"}


# ── EmbeddingService ─────────────────────────────────────────────────────────

def _is_transient_embed_error(exc: BaseException) -> bool:
    """True when ``exc`` (or anything in its cause chain) is a transient
    Ollama transport fault worth retrying: connection/read/pool timeouts or
    resets. Wrong-dimension validation errors and HTTP status errors are not
    transient. Router-wrapped :class:`ProviderError` is unwrapped via
    ``__cause__`` (``raise ... from exc``)."""
    seen: BaseException | None = exc
    depth = 0
    while seen is not None and depth < 8:
        if isinstance(seen, httpx.TransportError):
            return True
        seen = seen.__cause__
        depth += 1
    return False


class EmbeddingError(RuntimeError):
    """Raised in strict mode when a chunk cannot be embedded (transient
    retries exhausted or a non-transient failure). Lets ``ingest_file`` abort
    and roll back instead of committing a zero-vector chunk."""


class EmbeddingService:
    """Async client for local nomic-embed-text embeddings.

    ``embed()`` returns exactly ``EMBEDDING_DIM`` floats and raises when the
    model returns anything else (misconfigured Ollama model). ``embed_batch``
    parallelises with a bounded semaphore — Ollama has no native batch API.
    Per-item failures degrade to zero vectors (logged), so one bad chunk can
    never abort a whole document; the zero rows stay retrievable-by-keyword
    and are visible in monitoring.
    """

    MAX_CONCURRENT = EMBED_MAX_CONCURRENT  # concurrent Ollama calls during batching
    TIMEOUT_SECONDS = 30.0
    PROMPT_CHAR_LIMIT = 2000     # truncate input to avoid OOM on huge chunks

    def __init__(self, ollama_url: str = OLLAMA_BASE_URL, router=None) -> None:
        if not _is_local_only(ollama_url):
            raise ValueError(
                f"EmbeddingService refuses non-local Ollama URL {ollama_url!r} "
                "(privacy requirement: zero external HTTP calls)"
            )
        self.ollama_url = ollama_url
        self.model = OLLAMA_EMBED_MODEL
        #: V3 L6 — when an LLMRouter is injected, embed calls go through its
        #: policy-configured local provider instead of the direct client.
        self.router = router
        self._client = httpx.AsyncClient(
            base_url=ollama_url,
            timeout=self.TIMEOUT_SECONDS,
            limits=httpx.Limits(max_connections=self.MAX_CONCURRENT),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def embed(self, text: str) -> list[float]:
        """Single text -> 768-dim vector. Calls ONLY localhost Ollama."""
        started = time.monotonic()
        try:
            return await self._embed(text)
        finally:
            # V3 L14 — embedding latency + raw Ollama response time.
            duration = time.monotonic() - started
            EMBEDDING_DURATION_SECONDS.observe(duration)
            OLLAMA_REQUEST_DURATION_SECONDS.labels(
                endpoint="/api/embeddings"
            ).observe(duration)

    async def _embed(self, text: str) -> list[float]:
        if self.router is not None:
            vector = await self.router.embed(text[: self.PROMPT_CHAR_LIMIT])
            if len(vector) != EMBEDDING_DIM:
                raise ValueError(
                    f"Expected {EMBEDDING_DIM}-dim embedding, got {len(vector)}"
                )
            return vector
        response = await self._client.post(
            "/api/embeddings",
            json={"model": self.model, "prompt": text[: self.PROMPT_CHAR_LIMIT]},
        )
        response.raise_for_status()
        vector = response.json()["embedding"]
        if len(vector) != EMBEDDING_DIM:
            raise ValueError(
                f"Expected {EMBEDDING_DIM}-dim embedding, got {len(vector)} "
                f"(check OLLAMA_EMBED_MODEL={self.model})"
            )
        return [float(v) for v in vector]

    async def embed_batch(
        self, texts: list[str], *, strict: bool = False
    ) -> list[list[float]]:
        """Batch embedding for ingestion throughput. Each result is
        ``EMBEDDING_DIM``-dim.

        Transient Ollama transport faults (connect/read/pool timeout, reset)
        are retried with bounded exponential backoff. When retries are
        exhausted — or a non-transient error occurs (wrong dim, HTTP 4xx) —
        behaviour depends on ``strict``:

        * ``strict=False`` (default, interactive ingest): the item degrades to
          a zero vector (logged), so one bad chunk cannot abort the document.
        * ``strict=True`` (bulk Phase-4 ingest): an :class:`EmbeddingError` is
          raised so ``ingest_file`` aborts and rolls back — no document with
          zero-vector chunks is ever committed.
        """
        semaphore = asyncio.Semaphore(self.MAX_CONCURRENT)

        async def _one(index: int, text: str) -> list[float]:
            async with semaphore:
                attempt = 0
                while True:
                    try:
                        return await self.embed(text)
                    except Exception as exc:
                        transient = _is_transient_embed_error(exc)
                        if transient and attempt < EMBED_MAX_RETRIES:
                            backoff = EMBED_RETRY_BASE_S * (2 ** attempt)
                            logger.warning(
                                "embed_retry index=%d attempt=%d/%d "
                                "backoff=%.2fs error=%r",
                                index, attempt + 1, EMBED_MAX_RETRIES,
                                backoff, exc,
                            )
                            await asyncio.sleep(backoff)
                            attempt += 1
                            continue
                        logger.error(
                            "embed_failed index=%d transient=%s attempts=%d "
                            "error=%r",
                            index, transient, attempt + 1, exc,
                        )
                        if strict:
                            raise EmbeddingError(
                                f"embedding failed at index {index} "
                                f"after {attempt + 1} attempt(s): {exc!r}"
                            ) from exc
                        return [0.0] * EMBEDDING_DIM

        return await asyncio.gather(*[_one(i, t) for i, t in enumerate(texts)])

    async def check_health(self) -> bool:
        """True when Ollama answers and returns a valid embedding."""
        try:
            await self.embed("health check")
            return True
        except Exception:
            return False


async def check_ollama() -> bool:
    """Lightweight /readyz probe for Ollama availability (ACCT-02/03)."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            return response.status_code == 200
    except Exception:
        return False


# ── Pipeline state ───────────────────────────────────────────────────────────

@dataclass
class IngestionState:
    """Typed state flowing through the 4 pipeline nodes."""

    file_path: str
    project: str
    user_id: str
    force: bool = False
    #: When True (bulk Phase-4 ingest), a failed embedding aborts ingestion
    #: and rolls back instead of substituting a zero vector, and a zero-vector
    #: integrity guard rejects the write. Defaults False for interactive use.
    strict_embeddings: bool = False
    document_id: str | None = None
    #: Captured by node_parse, consumed by node_embed_and_write. The document
    #: row is written AFTER embedding (in the same transaction as the chunks)
    #: rather than before it, so a failed embedding cannot leave an orphaned
    #: document row that a later retry would misread as "deduplicated".
    content_hash: str | None = None
    file_type: str | None = None
    chunks: list[Chunk] = field(default_factory=list)
    embeddings: list[list[float]] = field(default_factory=list)
    wiki_content: str | None = None
    deduplicated: bool = False
    embedding_duration_ms: int = 0
    inserted_count: int = 0
    #: Chunks stored for the document after the write node — equals
    #: ``inserted_count`` on first ingest, but stays correct on re-ingest
    #: where ON CONFLICT DO NOTHING inserts nothing new.
    total_chunks: int = 0
    #: Wiki pages upserted by the write node across all L11 namespaces.
    wiki_pages_written: int = 0
    errors: list[str] = field(default_factory=list)


class IngestionError(Exception):
    """Raised by :func:`ingest_file` when the pipeline records an error."""


def _safe_node(fn):
    """Node wrapper: exceptions become ``state.errors`` entries — a node
    failure degrades the pipeline instead of crashing the whole batch."""

    async def wrapper(state: IngestionState, *args, **kwargs) -> IngestionState:
        try:
            return await fn(state, *args, **kwargs)
        except Exception as exc:
            detail = f"{type(exc).__name__}: {str(exc)[:200]}"
            state.errors.append(f"{fn.__name__}: {detail}")
            logger.warning("ingestion_node_failed node=%s error=%s", fn.__name__, detail)
            return state

    wrapper.__name__ = fn.__name__
    return wrapper


# ── Node 1: parse (+ dedup + document row) ──────────────────────────────────

@_safe_node
async def node_parse(state: IngestionState, repo: Repository) -> IngestionState:
    path = Path(state.file_path)
    if not path.is_file():
        state.errors.append(f"file not found: {state.file_path}")
        return state
    if path.stat().st_size > MAX_FILE_SIZE_MB * 1024 * 1024:
        state.errors.append(f"file too large (> {MAX_FILE_SIZE_MB:.0f}MB): {state.file_path}")
        return state

    parser = get_parser(path.suffix)
    if parser is None:
        state.errors.append(f"unsupported format: {path.suffix or state.file_path}")
        return state

    # Document-level deduplication — SHA-256 of the raw bytes.
    content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if not state.force and await repo.document_exists(
        state.user_id, state.project, state.file_path, content_hash
    ):
        state.deduplicated = True
        return state

    # Parse into chunks but DO NOT write the document row here. The document
    # row is inserted by node_embed_and_write AFTER embedding succeeds, in the
    # same transaction as the chunks — so a failed embedding cannot leave an
    # orphaned document row that a later retry would misread as "deduplicated".
    state.content_hash = content_hash
    state.file_type = path.suffix.lstrip(".").lower()
    state.chunks = parser.parse(state.file_path)
    if not state.chunks:
        state.errors.append(f"no chunks produced from {state.file_path}")
    # Release the pooled connection before the slow Ollama calls so it is not
    # held idle-in-transaction across embedding. node_embed_and_write re-opens
    # a fresh transaction (re-applying RLS) for the writes.
    await repo.end_read_transaction()
    return state


# ── Node 2: wiki entity extraction (local Ollama, non-fatal) ────────────────

_WIKI_PROMPT = (
    "Extract a structured knowledge summary from this document excerpt.\n"
    "Format exactly as:\n"
    "Title: <title>\n"
    "Summary: <2-3 sentence overview>\n"
    "Key concepts: <comma-separated list>\n\n"
    "Document:\n{sample}"
)


@_safe_node
async def node_extract_entities(state: IngestionState, repo: Repository) -> IngestionState:
    if state.deduplicated or state.errors or not state.chunks:
        return state
    sample = "\n\n".join(c.content for c in state.chunks[:3])[:2000]
    try:
        async with _wiki_semaphore():
            async with httpx.AsyncClient(
                base_url=OLLAMA_BASE_URL, timeout=WIKI_EXTRACT_TIMEOUT_SECONDS
            ) as client:
                gen_started = time.monotonic()
                response = await client.post(
                    "/api/generate",
                    json={
                        "model": OLLAMA_WIKI_MODEL,
                        "prompt": _WIKI_PROMPT.format(sample=sample),
                        "stream": False,
                        "options": {"num_predict": WIKI_EXTRACT_MAX_TOKENS},
                    },
                )
                # V3 L14 — wiki-extraction is the slowest Ollama call; the
                # dashboard tracks it separately from embeddings.
                OLLAMA_REQUEST_DURATION_SECONDS.labels(
                    endpoint="/api/generate"
                ).observe(time.monotonic() - gen_started)
                response.raise_for_status()
                state.wiki_content = response.json().get("response", "").strip()
    except Exception as exc:
        # Wiki extraction is enrichment, not core ingestion — degrade with a
        # deterministic summary so the page is still written. The title is
        # the source file stem (unique per document): first-line titles of
        # degraded documents collide across files ("Open in app" from two
        # Medium articles) and concurrent upserts of the same title block
        # each other on the unique index.
        logger.warning(
            "wiki_extraction_failed error=%s",
            f"{type(exc).__name__}: {str(exc)[:100]}",
        )
        state.wiki_content = (
            f"Title: {Path(state.file_path).stem}\n"
            f"Summary: Auto-generated placeholder (Ollama unavailable). "
            f"Source: {Path(state.file_path).name}, {len(state.chunks)} chunks.\n"
            f"Key concepts: {Path(state.file_path).suffix.lstrip('.')}"
        )
    return state


# ── Node 3: write wiki page ──────────────────────────────────────────────────

_TITLE_RE = re.compile(r"^Title:\s*(.+)$", re.MULTILINE)

#: V3 L11 — raw pages carry the parsed text verbatim; bounded so a huge
#: document cannot blow up a single wiki row.
RAW_PAGE_CHAR_LIMIT = 4000


@_safe_node
async def node_write_wiki(state: IngestionState, repo: Repository) -> IngestionState:
    """Classify the extraction into the L11 wiki namespaces:

    * ``summaries`` — the LLM structured summary (one page per document);
    * ``raw``       — the parsed source text verbatim (provenance);
    * ``entities``  — one stub page per extracted key concept;
    * ``topics``    — the document's topic map (its key concepts).

    Every write also appends one dated line to the project's log.md
    audit trail. Upserts are keyed on (user, project, namespace, title),
    so re-ingesting a document refreshes its pages instead of
    duplicating them.
    """
    if state.deduplicated or state.errors or not state.wiki_content:
        return state
    match = _TITLE_RE.search(state.wiki_content)
    title = (match.group(1).strip()[:200] if match else Path(state.file_path).stem)

    written = 0
    await repo.upsert_wiki_page(
        user_id=state.user_id,
        project=state.project,
        title=title,
        content=state.wiki_content,
        source_doc_id=state.document_id,
        namespace="summaries",
    )
    written += 1

    raw_text = "\n\n".join(c.content for c in state.chunks)[:RAW_PAGE_CHAR_LIMIT]
    if raw_text:
        await repo.upsert_wiki_page(
            user_id=state.user_id,
            project=state.project,
            title=title,
            content=raw_text,
            source_doc_id=state.document_id,
            namespace="raw",
        )
        written += 1

    concepts = parse_key_concepts(state.wiki_content)
    for concept in concepts:
        await repo.upsert_wiki_page(
            user_id=state.user_id,
            project=state.project,
            title=concept,
            content=(
                f"# {concept}\n\nEntity page — mentioned in: {title} "
                f"({Path(state.file_path).name}).\n"
            ),
            source_doc_id=state.document_id,
            namespace="entities",
        )
        written += 1
    if concepts:
        await repo.upsert_wiki_page(
            user_id=state.user_id,
            project=state.project,
            title=title,
            content=f"# {title} — topics\n\n"
            + "\n".join(f"- {c}" for c in concepts)
            + "\n",
            source_doc_id=state.document_id,
            namespace="topics",
        )
        written += 1
    state.wiki_pages_written = written

    await repo.append_wiki_log(
        state.user_id,
        state.project,
        format_log_entry(
            "ingest",
            f'pages={written} entities={len(concepts)} title="{title}" '
            f"source={Path(state.file_path).name}",
        ),
    )
    return state


# ── Node 4: embed + write chunks (pgvector) ─────────────────────────────────

@_safe_node
async def node_embed_and_write(
    state: IngestionState, repo: Repository, embedder: EmbeddingService
) -> IngestionState:
    if state.deduplicated or state.errors or not state.chunks:
        return state

    embed_start = time.monotonic()
    embeddings: list[list[float]] = []
    for batch_start in range(0, len(state.chunks), EMBED_BATCH_SIZE):
        batch = state.chunks[batch_start : batch_start + EMBED_BATCH_SIZE]
        embeddings.extend(await embedder.embed_batch(
            [c.content for c in batch], strict=state.strict_embeddings
        ))
    state.embeddings = embeddings
    state.embedding_duration_ms = int((time.monotonic() - embed_start) * 1000)

    # Strict integrity guard: never persist a zero-vector embedding. In strict
    # mode embed_batch already raises on failure, but this also rejects a zero
    # vector from any other source before a single row is written.
    if state.strict_embeddings:
        zero_idx = [i for i, v in enumerate(embeddings) if not any(v)]
        if zero_idx:
            state.errors.append(
                f"strict_embeddings: refusing to write {len(zero_idx)} "
                f"zero-vector embedding(s) at chunk index {zero_idx[:10]}"
            )
            return state

    # Open a fresh transaction for the write phase and insert the document
    # row HERE (after embedding succeeded), so document + chunks + eval log
    # commit atomically. node_parse released the connection after parsing, so
    # RLS must be re-applied on this new transaction before any data write.
    await repo.apply_rls_context()
    state.document_id = await repo.insert_document(
        user_id=state.user_id,
        project=state.project,
        file_path=state.file_path,
        content_hash=state.content_hash,
        file_type=state.file_type,
    )

    inserts = [
        ChunkInsert(
            document_id=state.document_id,
            user_id=state.user_id,
            project=state.project,
            content=chunk.content,
            content_hash=chunk.content_hash or Parser_hash(chunk.content),
            embedding=vector,
            chunk_index=chunk.chunk_index,
        )
        for chunk, vector in zip(state.chunks, embeddings, strict=True)
    ]
    state.inserted_count = await repo.insert_chunks(inserts)
    # V3 L14 — ingest throughput panel sums this counter over time.
    if state.inserted_count:
        INGEST_CHUNKS_TOTAL.inc(state.inserted_count)
    # Re-ingesting an unchanged document inserts zero new rows (idempotent
    # ON CONFLICT DO NOTHING) — report the stored total, not the delta, so
    # the API answer doesn't claim an empty document.
    state.total_chunks = len(inserts)

    await repo.write_eval_log(
        {
            "log_type": "ingest_log",
            "user_id": state.user_id,
            "project": state.project,
            "document_id": state.document_id,
            "chunk_count": state.inserted_count,
            "embedding_duration_ms": state.embedding_duration_ms,
        }
    )
    return state


def Parser_hash(text: str) -> str:
    """Chunk-level SHA-256 fallback (parsers always fill content_hash)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ── Orchestration ────────────────────────────────────────────────────────────

@dataclass
class IngestResult:
    """Per-document outcome — mirrors the shared-contract IngestResult."""

    document_id: str
    chunk_count: int
    embedding_duration_ms: int
    deduplicated: bool


class IngestionPipeline:
    """Runs the 4-node graph over one file: parse -> wiki extract ->
    embed+write -> wiki write (last, so the upsert row is committed right
    after insertion instead of being held across the embedding batch).
    Reuses a single :class:`EmbeddingService` for the whole batch."""

    def __init__(self, repo: Repository, embedder: EmbeddingService | None = None) -> None:
        self.repo = repo
        self.embedder = embedder or EmbeddingService(router=get_llm_router())  # V3 L6

    async def run(
        self, file_path: str, project: str, user_id: str, force: bool = False,
        strict_embeddings: bool = False,
    ) -> IngestionState:
        state = IngestionState(
            file_path=file_path, project=project, user_id=user_id, force=force,
            strict_embeddings=strict_embeddings,
        )
        try:
            # V3 L7 — the 4-node LangGraph workflow is the orchestrator.
            from app.agents.ingestion.graph import run_ingestion_graph

            return await run_ingestion_graph(state, self.repo, self.embedder)
        except ImportError:  # langgraph absent — legacy linear chain
            state = await node_parse(state, self.repo)
            state = await node_extract_entities(state, self.repo)
            state = await node_embed_and_write(state, self.repo, self.embedder)
            state = await node_write_wiki(state, self.repo)
            return state


async def ingest_file(
    repo: Repository,
    user_id: str,
    project: str,
    file_path: str,
    force: bool = False,
    embedder: EmbeddingService | None = None,
    strict_embeddings: bool = False,
) -> IngestResult:
    """Ingest one file end-to-end. Raises :class:`IngestionError` when any
    node recorded a failure; deduplicated files return immediately."""
    pipeline = IngestionPipeline(repo, embedder)
    state = await pipeline.run(
        file_path, project, user_id, force, strict_embeddings
    )
    if state.errors:
        raise IngestionError(state.errors[0])
    return IngestResult(
        document_id=state.document_id or "",
        chunk_count=state.total_chunks if not state.deduplicated else 0,
        embedding_duration_ms=state.embedding_duration_ms,
        deduplicated=state.deduplicated,
    )


async def ingest_project(
    repo: Repository,
    user_id: str,
    project: str,
    paths: list[str] | None = None,
    force: bool = False,
    base_dir: str | None = None,
    max_concurrency: int = 5,
    strict_embeddings: bool = False,
) -> tuple[list[IngestResult], list[str]]:
    """Batch entry point for the /api/v1/ingest router. ``paths=None``
    discovers every supported file under ``base_dir/project``. File-level
    concurrency is bounded (``max_concurrency``); per-file errors are
    collected, never raised, so one bad file cannot fail the batch."""
    if paths is None:
        if not base_dir:
            raise ValueError("discover mode requires base_dir")
        project_dir = Path(base_dir) / project
        paths = sorted(
            str(p)
            for p in project_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

    embedder = EmbeddingService(router=get_llm_router())  # V3 L6
    semaphore = asyncio.Semaphore(max_concurrency)
    results: list[IngestResult] = []
    errors: list[str] = []

    async def _run(file_repo: Repository, file_path: str, own_session: bool) -> None:
        try:
            result = await ingest_file(
                file_repo, user_id, project, file_path, force, embedder,
                strict_embeddings,
            )
            if own_session:
                await file_repo.session.commit()
            results.append(result)
        except IngestionError as exc:
            if own_session:
                # Partial writes (document row without chunks) must not
                # survive a failed file — also keeps dedup from skipping it.
                await file_repo.session.rollback()
            errors.append(f"{file_path}: {exc}")
        except Exception as exc:  # defensive — batch must survive
            if own_session:
                await file_repo.session.rollback()
            logger.error("ingest_unexpected_error file=%s error=%s", file_path, str(exc)[:200])
            errors.append(f"{file_path}: unexpected error: {str(exc)[:200]}")

    async def _one(file_path: str) -> None:
        async with semaphore:
            if isinstance(repo, Repository):
                # Production: one session per file. A single AsyncSession
                # cannot serve concurrent batch writers ("Session is already
                # flushing"); test doubles run on the caller's repo as-is.
                async with get_session_factory()() as session:
                    file_repo = Repository(session, user_id)
                    await file_repo.apply_rls_context()
                    await _run(file_repo, file_path, own_session=True)
            else:
                await _run(repo, file_path, own_session=False)

    await asyncio.gather(*[_one(p) for p in paths])
    return results, errors
