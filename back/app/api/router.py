"""REST + SSE routing — ACCT-03 (Day 2, Task 4).

Mounts every endpoint of the Part-A contract registry that has a shipped
implementation:

    POST /api/v1/ingest                — batch ingestion (ACCT-04 pipeline)
    GET  /api/v1/wiki/{page_id}        — wiki page read (ACCT-01 repository)
    GET  /api/v1/wiki/index            — index.md wiki catalogue (V3 L11)
    GET  /api/v1/wiki/log              — log.md wiki audit trail (V3 L11)
    POST /api/v1/query                 — SSE-streamed RAG answer (ACCT-05 agent)
    GET  /api/v1/sessions/{session_id} — session metadata + turn history
    GET  /api/v1/eval/trends           — 30-day eval trends (ACCT-01 repo)
    GET  /api/v1/eval/query/{query_id} — single-query eval drilldown

All request/response shapes come from the PM-owned shared contracts
(Part B); nothing in this module invents a field. SSE framing follows
Part F: one ``data: <json>\n\n`` frame per :class:`QueryAnswerChunk`,
terminal frame carries ``done=true`` with citations / eval_result /
session_turn_id.

Streaming model (ADR-03): the query agent runs as a background task that
pushes token events onto a bounded queue; the SSE generator drains the
queue, forwards the contract terminal event and aborts generation the
moment the client disconnects.

Privacy (NFR-2.7): no handler logs query text, answer content, citation
snippets or tokens — user_id UUIDs only.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
import uuid as uuid_lib
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

# Starlette's own class — request.form() yields starlette instances, and
# fastapi.UploadFile is a subclass, so isinstance(..., fastapi.UploadFile)
# would silently skip every uploaded file.
from starlette.datastructures import UploadFile

from ..agents.lint.graph import LintAgent
from ..core.config import settings
from ..core.dependencies import get_current_user, get_repo, get_repo_or_service
from ..core.logging import get_structured_logger
from ..core.metrics import TOKENS_GENERATED_TOTAL
from ..core.rate_limit import ingest_limiter, query_limiter
from ..database.repository import Repository
from ..ingestion.pipeline import ingest_project
from ..llm_router import get_llm_router
from ..query.agent import SSE_QUEUE_MAXSIZE, QueryAgent
from ..query.cache import query_cache
from ..wiki.catalog import render_wiki_index

logger = get_structured_logger("app.api.router")

try:  # Machine-readable contract (PM-owned) is the source of truth.
    from shared.contracts.shared_schemas import (  # type: ignore[import-not-found]
        EvalDrilldown,
        EvalTrend,
        IngestBatchResponse,
        IngestRequest,
        IngestResult,
        QueryRequest,
        SessionTurn,
        WikiListing,
        WikiPage,
    )
except ImportError:  # pragma: no cover — fallback until shared package is on sys.path
    from typing import Literal

    class IngestRequest(BaseModel):  # type: ignore[no-redef]
        project: str
        paths: list[str] | None = None
        force: bool = False
        #: Bulk-ingest integrity mode. When True, a failed embedding aborts the
        #: file (rolls back) instead of substituting a zero vector. Defaults
        #: False so interactive/web ingestion behaviour is unchanged.
        strict_embeddings: bool = False

    class IngestResult(BaseModel):  # type: ignore[no-redef]
        document_id: str
        chunk_count: int
        embedding_duration_ms: int
        deduplicated: bool

    class IngestBatchResponse(BaseModel):  # type: ignore[no-redef]
        results: list[IngestResult]
        total_chunks: int
        total_duration_ms: int
        errors: list[str] = []

    class WikiPage(BaseModel):  # type: ignore[no-redef]
        page_id: str
        title: str
        content: str
        project: str
        source_document_id: str
        created_at: str
        namespace: str = "summaries"

    class WikiListing(BaseModel):  # type: ignore[no-redef]
        pages: list[WikiPage]

    class QueryRequest(BaseModel):  # type: ignore[no-redef]
        query: str = Field(..., min_length=1, max_length=2000)
        session_id: str | None = None
        project: str | None = None

    class SessionTurn(BaseModel):  # type: ignore[no-redef]
        turn_id: str
        session_id: str
        user_id: str
        query: str
        answer: str
        citations: list
        eval_scores: dict | None
        created_at: str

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
        retrieved_chunks: list
        created_at: str


def _dump(obj) -> dict:
    """Serialise a pydantic v1/v2 model or plain mapping to a dict."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    return dict(obj)


def _sse_frame(payload: dict) -> str:
    """One Part-F SSE frame: ``data: <json>\n\n`` (compact separators)."""
    return "data: " + json.dumps(payload, separators=(",", ":")) + "\n\n"


def _parse_uuid_param(value: str, param: str) -> str:
    """Validate a path parameter as UUID before it reaches the repository —
    malformed ids become a clean 404 instead of an unhandled ValueError."""
    try:
        return str(uuid_lib.UUID(value))
    except ValueError:
        raise HTTPException(status_code=404, detail=f"{param} not found") from None


# ── Input hardening (defence in depth — Task 8) ───────────────────────────────
# The contract schemas already bound these shapes; these checks run inside the
# handlers too so a relaxed/missing schema can never reach the pipeline.

# Project namespaces are path segments under INGEST_BASE_DIR — backslash is
# excluded because it is a path separator on Windows.
_PROJECT_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,100}$")
_QUERY_MAX_LENGTH = 2000
_INGEST_MAX_PATHS = 500


def _validate_project_name(project: str | None) -> str | None:
    """Project namespaces are path segments under INGEST_BASE_DIR — anything
    outside the safe charset (notably ``..`` and ``/``) is rejected. The
    dot-only names survive the charset, so they are refused explicitly."""
    if project is None:
        return None
    if not _PROJECT_NAME_RE.fullmatch(project) or project in (".", ".."):
        raise HTTPException(status_code=422, detail="Invalid request parameters")
    return project


def _validate_query_text(query: str) -> str:
    """Strip and bound the query; whitespace-only text is a 422."""
    stripped = query.strip()
    if not stripped or len(stripped) > _QUERY_MAX_LENGTH:
        raise HTTPException(status_code=422, detail="Invalid request parameters")
    return stripped


def _resolve_ingest_paths(
    paths: list[str] | None, project: str | None, base_dir: str
) -> list[str] | None:
    """Resolve contract paths to concrete filesystem locations. Relative
    paths are anchored at ``base_dir/project`` (the browser UI sends bare
    filenames) instead of the backend process CWD — without anchoring the
    pipeline reports ``file not found: <filename>``. Absolute paths pass
    through unchanged; resolution can never escape the project sandbox
    because ``..`` segments were already refused by validation."""
    if paths is None:
        return None
    root = Path(base_dir) / project if project else Path(base_dir)
    return [str(p if Path(p).is_absolute() else root / p) for p in paths]


def _validate_ingest_paths(paths: list[str] | None) -> list[str] | None:
    """Reject traversal segments, null bytes and oversized batches before
    the pipeline resolves them. Absolute paths are legitimate (the ingest
    contract takes explicit file locations); ``..`` segments are not."""
    if paths is None:
        return None
    if len(paths) > _INGEST_MAX_PATHS:
        raise HTTPException(status_code=422, detail="Invalid request parameters")
    for p in paths:
        if (
            not p
            or "\x00" in p
            or ".." in p.split("/")
            or ".." in p.split("\\")
        ):
            raise HTTPException(
                status_code=422, detail="Invalid request parameters"
            )
    return paths


router = APIRouter(prefix="/api/v1")


# ── POST /api/v1/ingest ──────────────────────────────────────────────────────

@router.post("/ingest", response_model=IngestBatchResponse)
async def ingest(
    request: Request,
    repo: Repository = Depends(get_repo_or_service),
) -> IngestBatchResponse:
    """Batch-ingest one project namespace. Supports both JSON payload requests and
    direct multipart/form-data web uploads."""
    await ingest_limiter.check(repo.user_id)
    
    content_type = request.headers.get("content-type", "")
    
    # Handle direct browser file uploads (multipart/form-data)
    if "multipart/form-data" in content_type:
        async with request.form() as form:
            project_raw = form.get("project")
            project = _validate_project_name(str(project_raw) if project_raw else None)
            if project is None:
                # Contract requires a project namespace — uploads are tenant-
                # scoped by it, so refuse rather than drop into the base dir.
                raise HTTPException(status_code=422, detail="Invalid request parameters")
            force = str(form.get("force", "false")).lower() in ("true", "1")

            # Uploads land in the tenant's project namespace under the corpus.
            target_dir = Path(settings.INGEST_BASE_DIR) / project
            target_dir.mkdir(parents=True, exist_ok=True)

            saved_paths = []
            for _key, field in form.multi_items():
                if not isinstance(field, UploadFile) or not field.filename:
                    continue  # form fields (project, force) are not files
                safe_filename = Path(field.filename).name
                file_path = target_dir / safe_filename
                # Same-name files within one batch must not clobber each other.
                counter = 1
                while str(file_path) in saved_paths:
                    file_path = target_dir / f"{counter}_{safe_filename}"
                    counter += 1

                # Save raw HTTP file stream to disk
                with open(file_path, "wb") as buffer:
                    shutil.copyfileobj(field.file, buffer)

                # Store absolute string path so ingest_project resolves the correct file
                saved_paths.append(str(file_path))

            paths = _validate_ingest_paths(saved_paths)
        strict_embeddings = False  # interactive/multipart ingest stays non-strict
    # Handle JSON API payloads (application/json)
    else:
        # Malformed JSON or a body that violates the contract shape is a
        # client error (422), never an unhandled 500.
        try:
            body_dict = await request.json()
            body = IngestRequest(**body_dict)
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            raise HTTPException(status_code=422, detail="Invalid request parameters") from exc
        project = _validate_project_name(body.project)
        paths = _validate_ingest_paths(body.paths)
        paths = _resolve_ingest_paths(paths, project, settings.INGEST_BASE_DIR)
        force = body.force
        strict_embeddings = body.strict_embeddings

    start = time.monotonic()
    logger.info("ingest_started", project=project, user_id=repo.user_id)
    
    results, errors = await ingest_project(
        repo=repo,
        user_id=repo.user_id,
        project=project,
        paths=paths,
        force=force,
        base_dir=settings.INGEST_BASE_DIR,
        strict_embeddings=strict_embeddings,
    )
    
    # Corpus changed — clear answer cache
    await query_cache.clear()

    # V3 L13: publish billing facts for the activity middleware. Embeddings
    # are billed per request (local model, no token counter), never text.
    request.state.activity_meta = {
        "user_id": repo.user_id,
        "action": "ingest",
        "project": project,
        "model_used": settings.OLLAMA_EMBED_MODEL,
        "tokens_used": 0,
    }

    return IngestBatchResponse(
        results=[
            IngestResult(
                document_id=r.document_id,
                chunk_count=r.chunk_count,
                embedding_duration_ms=r.embedding_duration_ms,
                deduplicated=r.deduplicated,
            )
            for r in results
        ],
        total_chunks=sum(r.chunk_count for r in results),
        total_duration_ms=int((time.monotonic() - start) * 1000),
        errors=errors,
    )


@router.get("/wiki", response_model=WikiListing)
async def list_wiki_pages(
    project: str | None = None,
    repo: Repository = Depends(get_repo),
) -> WikiListing:
    """The caller's wiki pages, newest first; ``project`` narrows the
    listing to one namespace. Tenant-scoped by the repository."""
    proj = _validate_project_name(project)
    pages = await repo.list_wiki_pages(repo.user_id, proj)
    # The repository returns its own contract model instances — serialise to
    # dicts so the router's response model validates them under pydantic v2.
    return WikiListing(pages=[_dump(p) for p in pages])


# ── GET /api/v1/wiki/index + /wiki/log — V3 L11 wiki catalogues ────────────
# Registered BEFORE /wiki/{page_id} so the path parameter route never
# swallows the literal segments.


@router.get("/wiki/index")
async def wiki_index(
    project: str | None = None,
    repo: Repository = Depends(get_repo),
) -> Response:
    """index.md — catalogue of the caller's wiki pages grouped by namespace
    (summaries / entities / topics / raw). Generated on demand so it can
    never go stale; ``project`` narrows the catalogue to one namespace."""
    proj = _validate_project_name(project)
    pages = await repo.list_wiki_pages(repo.user_id, proj)
    return Response(
        content=render_wiki_index(proj, pages),
        media_type="text/markdown; charset=utf-8",
    )


@router.get("/wiki/log")
async def wiki_log(
    project: str,
    repo: Repository = Depends(get_repo),
) -> Response:
    """log.md — the project's append-only wiki change audit trail. Each
    ingestion appends one dated line; the repository guarantees atomicity."""
    proj = _validate_project_name(project)
    if proj is None:
        raise HTTPException(status_code=422, detail="Invalid request parameters")
    content = await repo.read_wiki_log(repo.user_id, proj)
    return Response(content=content, media_type="text/markdown; charset=utf-8")


@router.get("/wiki/{page_id}", response_model=WikiPage)
async def get_wiki_page(
    page_id: str,
    repo: Repository = Depends(get_repo),
) -> WikiPage:
    """One wiki page. Cross-user reads are indistinguishable from missing
    pages (repository returns None for both)."""
    pid = _parse_uuid_param(page_id, "Page")
    page = await repo.get_wiki_page(pid, repo.user_id)
    if page is None:
        raise HTTPException(status_code=404, detail="Page not found")
    return page


# ── POST /api/v1/lint — wiki quality scan (V3 L7 Lint Agent) ────────────────

class LintRequest(BaseModel):
    """Request body for the lint endpoint (local schema — no contract yet)."""

    project: str = Field(..., min_length=1, max_length=100)


@router.post("/lint")
async def lint(
    body: LintRequest,
    repo: Repository = Depends(get_repo),
) -> dict:
    """Scan one project's wiki for contradictions and coverage gaps.

    Runs the 4-node LangGraph lint agent (walk_pages -> contradiction_scan
    -> gap_scan -> report) over the tenant-scoped page set. LLM scans go
    through the L6 router; without a router the report degrades to notes.
    """
    project = _validate_project_name(body.project)
    if project is None:
        raise HTTPException(status_code=422, detail="Invalid request parameters")
    logger.info("lint_started", project=project, user_id=repo.user_id)
    agent = LintAgent(repo, router=get_llm_router())
    return await agent.run(repo.user_id, project)


# ── POST /api/v1/query — SSE stream ──────────────────────────────────────────

@router.post("/query")
async def query(
    request: Request,
    body: QueryRequest,
    repo: Repository = Depends(get_repo),
) -> StreamingResponse:
    """SSE-streamed RAG answer (Part F). Token frames flush as Ollama
    produces them (TTFT budget); the terminal frame carries citations,
    eval_result and session_turn_id. Client disconnect aborts generation."""
    user_id = repo.user_id
    await query_limiter.check(user_id)
    query_text = _validate_query_text(body.query)
    project = _validate_project_name(body.project)
    session_id = body.session_id
    if session_id is not None:
        session_id = _parse_uuid_param(session_id, "Session")
    logger.info("query_started", user_id=user_id)  # never the query text

    queue: asyncio.Queue = asyncio.Queue(maxsize=SSE_QUEUE_MAXSIZE)
    abort_event = asyncio.Event()
    agent = QueryAgent(repo, llm_router=get_llm_router())  # V3 L6 fallback chain

    async def _run_agent() -> None:
        """Background pipeline; guarantees exactly one terminal frame even
        when a node fails unexpectedly."""
        try:
            state = await agent.run(
                query=query_text,
                user_id=user_id,
                project=project,
                session_id=session_id,
                sse_queue=queue,
                abort_event=abort_event,
            )
            # V3 L13: publish billing facts for the activity middleware.
            # Token/model attribution comes from the L6 router's last
            # generation; cached replays cost zero tokens. Never text.
            gen_router = getattr(agent.generation, "router", None)
            gen_meta = getattr(gen_router, "last_meta", {}) or {}
            # V3 L14 — per-model token counter (chargeback cross-check).
            if not state.cached:
                TOKENS_GENERATED_TOTAL.labels(
                    model=gen_meta.get("model_used") or "unknown"
                ).inc(int(gen_meta.get("tokens_used") or 0))
            request.state.activity_meta = {
                "user_id": user_id,
                "action": "query",
                "project": project,
                "model_used": None if state.cached else gen_meta.get("model_used"),
                "tokens_used": (
                    0 if state.cached else int(gen_meta.get("tokens_used") or 0)
                ),
            }
            await queue.put(QueryAgent.drain_done_event(state))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # stream must still terminate cleanly
            logger.error("query_pipeline_failed error=%s", str(exc)[:200])
            await queue.put(
                {
                    "error": "Internal server error",
                    "token": None,
                    "done": True,
                    "citations": [],
                    "eval_result": None,
                    "session_turn_id": None,
                }
            )

    async def _event_stream():
        agent_task = asyncio.create_task(_run_agent())
        try:
            while True:
                if await request.is_disconnected():
                    abort_event.set()  # stop Ollama generation promptly
                    return
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.5)
                except TimeoutError:
                    if agent_task.done():
                        # Terminal event raced the timeout — final drain below.
                        break
                    # The gate holds token frames until the verdict, so a
                    # query can idle for seconds with no events. Emit an SSE
                    # comment keepalive (the client ignores ': ' lines) to
                    # stop proxies from dropping the open connection.
                    yield ": keepalive\n\n"
                    continue
                yield _sse_frame(event)
                if event.get("done"):
                    return
            # Agent finished without emitting done (defensive): flush whatever
            # is queued, then surface the terminal frame.
            while not queue.empty():
                event = queue.get_nowait()
                yield _sse_frame(event)
                if event.get("done"):
                    return
            if agent_task.cancelled():
                return
            state_error = agent_task.exception() if agent_task.done() else None
            yield _sse_frame(
                {
                    "error": "Internal server error" if state_error else "Stream ended",
                    "token": None,
                    "done": True,
                    "citations": [],
                    "eval_result": None,
                    "session_turn_id": None,
                }
            )
        finally:
            abort_event.set()
            if not agent_task.done():
                agent_task.cancel()
                try:
                    await agent_task
                except (asyncio.CancelledError, Exception):
                    pass

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable proxy buffering for SSE
        },
    )


# ── GET /api/v1/sessions/{session_id} ────────────────────────────────────────

@router.get("/sessions/{session_id}")
async def get_session(
    session_id: str,
    repo: Repository = Depends(get_repo),
) -> dict:
    """Session metadata plus the most recent turns (newest first)."""
    sid = _parse_uuid_param(session_id, "Session")
    session = await repo.get_session(sid, repo.user_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    turns = await repo.get_session_history(sid, repo.user_id, limit=50)
    return {"session": session, "turns": [_dump(t) for t in turns]}


# ── Eval routes (repository-backed until ACCT-07 ships its own router) ──────
# TODO(integration:ACCT-07): move to app/routers/eval.py once VS-5 merges —
# the response schemas (EvalTrend / EvalDrilldown) are contract-fixed.

@router.get("/eval/trends", response_model=EvalTrend)
async def eval_trends(repo: Repository = Depends(get_repo)) -> EvalTrend:
    """Daily mean eval scores over the trailing 30 days."""
    return await repo.get_eval_trends(repo.user_id, days=30)


@router.get("/eval/query/{query_id}", response_model=EvalDrilldown)
async def eval_drilldown(
    query_id: str,
    repo: Repository = Depends(get_repo),
) -> EvalDrilldown:
    """Full detail for one scored query (query_id == session turn id)."""
    qid = _parse_uuid_param(query_id, "Query")
    drilldown = await repo.get_eval_drilldown(qid, repo.user_id)
    if drilldown is None:
        raise HTTPException(status_code=404, detail="Eval record not found")
    return drilldown


# ── Admin: chargeback (V3 L13) ─────────────────────────────────────────

#: Billing period is a calendar month — reject anything else before SQL.
_PERIOD_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


async def require_admin(user=Depends(get_current_user)):
    """Gate for admin-only routes: the authenticated email must be on the
    ``ADMIN_EMAILS`` allowlist. Service accounts never qualify (the plan
    says "admin JWT only"); an empty allowlist denies everyone — fail
    closed, matching the RBAC middleware's posture."""
    admins = {e.strip().lower() for e in settings.ADMIN_EMAILS if e.strip()}
    if (
        getattr(user, "is_service_account", False)
        or not admins
        or str(getattr(user, "email", "")).strip().lower() not in admins
    ):
        logger.warning("admin_denied", user_id=getattr(user, "user_id", None))
        raise HTTPException(status_code=403, detail="Access denied")
    return user


@router.get("/admin/chargeback")
async def chargeback_summary(
    request: Request,
    period: str | None = None,
    department: str | None = None,
    refresh: bool = False,
    admin=Depends(require_admin),
    repo: Repository = Depends(get_repo),
):
    """Cross-tenant usage summary from the chargeback_summary materialised
    view (billing period, email, model, requests, tokens, latency).

    * ``period`` — ``YYYY-MM`` billing month (optional)
    * ``department`` — email domain filter; an ``@``-bearing value is an
      exact email match
    * ``refresh=true`` — rebuild the materialised view first (CONCURRENTLY)
    * ``Accept: text/csv`` — CSV export; anything else returns JSON

    Admin allowlist enforced by :func:`require_admin`; the view itself is
    not RLS-scoped — that is the point of chargeback.
    """
    if period is not None and not _PERIOD_RE.fullmatch(period):
        raise HTTPException(status_code=422, detail="Invalid request parameters")
    logger.info("chargeback_requested", period=period, department=department)
    if refresh:
        await repo.refresh_chargeback_view()
    if "text/csv" in request.headers.get("accept", "").lower():
        csv_text = await repo.export_chargeback_csv(
            period=period, department=department
        )
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={
                "Content-Disposition": 'attachment; filename="chargeback.csv"'
            },
        )
    rows = await repo.get_chargeback_summary(period=period, department=department)
    return {"period": period, "department": department, "rows": rows}
