"""Query agent, streaming generation and SSE plumbing — ACCT-05 (VS-3).

Five-node query pipeline mirroring the LangGraph design in
``TeamPseudocode/TEAM_05_QUERY_AGENT_IMPL.md``:

    resolve_session -> retrieve -> generate -> eval -> persist

Implemented as plain async node functions over a typed :class:`QueryState`
so the agent runs without a LangGraph runtime installed (the node topology
is identical; swapping in ``langgraph.graph.StateGraph`` later is a
one-line change per node) — same pattern as the ingestion pipeline.

Streaming model (ADR-03, revised for the pre-delivery gate):
    * ``QueryAgent.run()`` accepts an ``sse_queue`` / ``abort_event`` pair.
      Generation is BUFFERED in state — tokens are never emitted while
      Ollama streams. Once the V3 L12 gate has scored the answer,
      ``node_eval`` replays the buffer as SSE token frames on pass/warn; a
      ``block`` verdict emits ZERO token frames, so the guard genuinely
      prevents delivery instead of asking the client to redact text it
      already received. TTFT is therefore measured at the first byte
      actually delivered to the client (post-gate).
    * A pre-flight relevance gate blocks generation before any Ollama call
      when retrieval produced nothing usable.
    * ``drain_done_event()`` hands the router the contract-shaped terminal
      event (``done=True`` with citations / eval_result / session_turn_id).

Privacy (NFR): generation targets local Ollama only — the client refuses
non-loopback base URLs. Zero external AI calls.

TODO(integration:ACCT-06): the dev user bypass in get_current_user_id must
    be confirmed disabled in production after VS-4 merges.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid as uuid_lib
from dataclasses import dataclass, field

import httpx
from pydantic import BaseModel

from ..core.metrics import QUERY_TTFT_SECONDS
from ..database.repository import Repository
from ..ingestion.pipeline import EmbeddingService, _is_local_only
from .cache import query_cache
from .retriever import Citation, RetrievalService, RetrievedChunk

logger = logging.getLogger("app.query.agent")

# Single Citation definition (retriever's, contract-backed) — the eval and
# persist nodes pass citation instances straight through, so both modules
# must agree on the class.

try:  # Machine-readable contract (PM-owned) is the source of truth.
    from shared.contracts.shared_schemas import (  # type: ignore[import-not-found]
        EvalScores,
        GenerationResult,
        SessionTurn,
    )
except ImportError:  # pragma: no cover — fallback until shared package is on sys.path
    from typing import Literal

    class EvalScores(BaseModel):  # type: ignore[no-redef]
        faithfulness: float
        relevance: float
        context_precision: float
        hallucination_blocked: bool
        result: Literal["pass", "warn", "block"]

    class GenerationResult(BaseModel):  # type: ignore[no-redef]
        answer_text: str
        retrieved_chunks: list[Citation]
        query: str
        session_turn_id: str
        user_id: str

    class SessionTurn(BaseModel):  # type: ignore[no-redef]
        turn_id: str
        session_id: str
        user_id: str
        query: str
        answer: str
        citations: list[Citation]
        eval_scores: EvalScores | None
        created_at: str


# ── Configuration (env-driven; app.core.config optional) ────────────────────

#: Local Ollama endpoint — the ONLY network target this module may touch.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
#: Generation model (local only).
OLLAMA_GEN_MODEL = os.getenv("OLLAMA_GEN_MODEL", "llama3.2:3b")
#: Bounded SSE queue — prevents unbounded memory growth on abandoned streams.
SSE_QUEUE_MAXSIZE = 200
#: Pre-flight gate: below this normalised RRF score, block before generating.
PREFLIGHT_MIN_SCORE = 0.02
#: Pre-flight gate (semantic): ANN always returns *something*, and any
#: rank-1 hit scores ~0.53 normalised RRF, so rank-based scoring alone can
#: never reject an off-topic question. The top chunk must also be genuinely
#: similar to the query embedding (calibrated against the live corpus:
#: on-topic queries land >= 0.5, off-topic <= 0.45).
PREFLIGHT_MIN_SIMILARITY = 0.45
#: Fixed reply when retrieval is empty or gated — never call Ollama for it.
NO_INFO_ANSWER = (
    "I don't have enough information in the provided documents to answer this."
)


def _dump(obj) -> dict:
    """Serialise a pydantic v1/v2 model or plain mapping to a dict."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    return dict(obj)


# ── GenerationService ────────────────────────────────────────────────────────

RAG_SYSTEM_PROMPT = """You are a precise Q&A assistant.
Answer ONLY using the provided context passages.
Cite every fact using [CHUNK:chunk_id] markers inline.
If the context does not contain the answer, say:
"I don't have enough information in the provided documents to answer this."
Do NOT guess, speculate, or use knowledge outside the context."""

#: Inline citation marker emitted by the model: [CHUNK:<uuid>].
CHUNK_CITE_RE = re.compile(r"\[CHUNK:([a-f0-9-]+)\]", re.IGNORECASE)


class GenerationService:
    """Streaming RAG generation via local Ollama ``/api/generate``.

    Tokens are yielded one at a time as Ollama produces them; the client
    read timeout is generous (120s) because local 3B inference streams for
    the full answer length. Non-loopback base URLs are refused outright.
    """

    CONNECT_TIMEOUT = 5.0
    #: Read budget between stream chunks. On the local CPU box a cold model
    #: load + prompt processing took >120s before the first token, which the
    #: old 120s budget turned into an empty-message ReadTimeout; 300s covers
    #: cold starts while a flowing stream resets the clock per token.
    READ_TIMEOUT = float(os.getenv("GEN_READ_TIMEOUT_S", "300"))
    CONTEXT_CHAR_LIMIT = 800  # per-chunk context budget in the prompt

    def __init__(self, ollama_url: str = OLLAMA_BASE_URL, router=None) -> None:
        if not _is_local_only(ollama_url):
            raise ValueError(
                f"GenerationService refuses non-local Ollama URL {ollama_url!r} "
                "(privacy requirement: zero external AI calls)"
            )
        self.model = OLLAMA_GEN_MODEL
        #: V3 L6 — when an LLMRouter is injected, generation goes through the
        #: policy fallback chain; the direct client below stays the fallback
        #: transport when no router is configured.
        self.router = router
        self._client = httpx.AsyncClient(
            base_url=ollama_url,
            timeout=httpx.Timeout(
                connect=self.CONNECT_TIMEOUT,
                read=self.READ_TIMEOUT,
                write=self.CONNECT_TIMEOUT,
                pool=self.CONNECT_TIMEOUT,
            ),
        )

    async def close(self) -> None:
        await self._client.aclose()

    def build_rag_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks into a cited context block + question."""
        context_parts = [
            f"[CHUNK:{c.chunk_id}]\n{c.content[: self.CONTEXT_CHAR_LIMIT]}"
            for c in chunks
        ]
        return (
            "Context passages:\n\n"
            + "\n\n---\n\n".join(context_parts)
            + f"\n\nQuestion: {query}\n\n"
            "Answer (cite chunks inline using [CHUNK:chunk_id]):"
        )

    async def generate_stream(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
        session_turn_id: str,
        abort_event: asyncio.Event | None = None,
    ):
        """Stream tokens from Ollama. Yields raw token strings; returns when
        Ollama signals ``done``. Honours ``abort_event`` between tokens so a
        disconnected client cancels generation promptly."""
        if self.router is not None:
            async for token in self.router.generate_stream(
                prompt=self.build_rag_prompt(query, retrieved_chunks),
                system=RAG_SYSTEM_PROMPT,
                options={
                    "temperature": 0.1,
                    "num_predict": 512,
                    "stop": ["\n\nQuestion:"],
                },
                abort_event=abort_event,
            ):
                yield token
            return
        request_body = {
            "model": self.model,
            "prompt": self.build_rag_prompt(query, retrieved_chunks),
            "system": RAG_SYSTEM_PROMPT,
            "stream": True,
            "options": {
                "temperature": 0.1,  # low temp = more factual
                "num_predict": 512,  # max tokens
                "stop": ["\n\nQuestion:"],
            },
        }
        async with self._client.stream(
            "POST", "/api/generate", json=request_body
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if abort_event is not None and abort_event.is_set():
                    return
                if not line:
                    continue
                data = json.loads(line)
                if data.get("done"):
                    return
                token = data.get("response", "")
                if token:
                    yield token

    def extract_citations(
        self, answer_text: str, retrieved_chunks: list[RetrievedChunk]
    ) -> list[Citation]:
        """Collect the chunks the answer actually references via
        ``[CHUNK:uuid]`` markers. Fallback when the model ignored the
        citation format: the top-3 retrieved chunks."""
        referenced = set(CHUNK_CITE_RE.findall(answer_text))
        chunk_map = {c.chunk_id: c for c in retrieved_chunks}

        citations = [
            RetrievalService.to_citation(chunk_map[cid])
            for cid in referenced
            if cid in chunk_map
        ]
        if not citations:
            citations = [
                RetrievalService.to_citation(c) for c in retrieved_chunks[:3]
            ]
        return citations


# ── Eval (mock kept as a test double; real gate lives in app.eval — V3 L12) ──────────

class MockEvalService:
    """Constant-pass stand-in for hermetic unit tests.

    Production traffic is scored by :class:`app.eval.service.EvalService`
    (local LLM judge + hallucination guard, V3 L12); the call signature
    (score(GenerationResult)) is the shared contract and stays unchanged.
    """

    async def score(self, result: GenerationResult, contexts=None) -> EvalScores:
        return EvalScores(
            faithfulness=0.85,
            relevance=0.82,
            context_precision=0.78,
            hallucination_blocked=False,
            result="pass",
        )


def preflight_relevance_check(chunks: list[RetrievedChunk]) -> bool:
    """Fast gate (no Ollama call) before the expensive generation step —
    False when retrieval produced nothing usable (ADR-03). The top chunk
    must clear both the rank-fusion floor and the cosine-similarity floor,
    otherwise an off-topic question would still get a hallucination-prone
    generation pass over unrelated context."""
    if not chunks:
        return False
    top = chunks[0]
    return (
        top.relevance_score >= PREFLIGHT_MIN_SCORE
        and top.vector_score >= PREFLIGHT_MIN_SIMILARITY
    )


# ── Query agent state & nodes ────────────────────────────────────────────────

@dataclass
class QueryState:
    """Typed state flowing through the 5 agent nodes."""

    query: str
    user_id: str
    project: str | None = None
    session_id: str | None = None
    sse_queue: asyncio.Queue | None = None
    abort_event: asyncio.Event | None = None
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    answer_tokens: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    eval_scores: EvalScores | None = None
    session_turn_id: str | None = None
    blocked: bool = False
    error: str | None = None
    #: True when the answer came from the hot-question cache (Task 8) —
    #: internal bookkeeping only, never serialised into SSE frames.
    cached: bool = False
    #: Monotonic run start — basis for the L14 TTFT histogram.
    run_started_at: float = field(default_factory=time.perf_counter)
    #: Per-stage wall timings in ms (benchmark E2, Phase 3) — filled by the
    #: retrieve/generate/eval nodes below. Empty for cached replays; carried
    #: only on the terminal done event, never on token frames.
    stage_timings: dict = field(default_factory=dict)


async def _push_token(state: QueryState, token: str) -> None:
    """Enqueue one token event; a full queue means the consumer went away —
    abort generation instead of blocking forever."""
    if state.sse_queue is None:
        return
    try:
        state.sse_queue.put_nowait(
            {"token": token, "done": False, "citations": [], "eval_result": None}
        )
    except asyncio.QueueFull:
        logger.warning("sse_queue_full — aborting generation")
        if state.abort_event is not None:
            state.abort_event.set()


async def _replay_answer(state: QueryState) -> None:
    """Deliver the buffered answer as SSE token frames — called by
    :func:`node_eval` ONLY after the quality gate has passed it
    (pass/warn verdict, or fail-open when the gate crashed and left
    ``eval_scores`` None). A blocked answer never reaches this point.

    Bounded ``await put`` lets a long answer exceed ``SSE_QUEUE_MAXSIZE``
    without dropping tail tokens while the router drains concurrently; a
    disconnected client (``abort_event`` set) stops the replay promptly.

    Also records the TTFT histogram at the first frame actually delivered
    (run start → first client-visible byte), which now includes judge
    latency — the honest client experience for a pre-delivery gate.
    """
    if state.sse_queue is None:
        return
    ttft_recorded = False
    for token in state.answer_tokens:
        if state.abort_event is not None and state.abort_event.is_set():
            logger.warning("sse_replay_aborted — client disconnected")
            return
        if not ttft_recorded:
            # V3 L14 — TTFT spans run start (retrieval included) to the
            # first streamed token; the p95 < 1.5s SLO alerts on it.
            _ttft = time.perf_counter() - state.run_started_at
            QUERY_TTFT_SECONDS.observe(_ttft)
            # Benchmark E2 — server-measured TTFT (ms) on the terminal frame.
            state.stage_timings["ttft_ms"] = round(_ttft * 1000, 3)
            ttft_recorded = True
        event = {"token": token, "done": False, "citations": [], "eval_result": None}
        try:
            await asyncio.wait_for(state.sse_queue.put(event), timeout=0.5)
        except TimeoutError:
            logger.warning("sse_replay_timeout — dropping remaining tokens")
            return


# ── Node 1: resolve session ──────────────────────────────────────────────────

async def node_resolve_session(state: QueryState, repo: Repository) -> QueryState:
    """Reuse the caller's session_id when it belongs to this user, otherwise
    create a fresh session row (Repository enforces ownership)."""
    state.session_id = await repo.get_or_create_session(
        user_id=state.user_id,
        project=state.project,
        session_id=state.session_id,
    )
    return state


# ── Node 2a: cache replay (hot questions — Task 8) ────────────────────────────

async def node_replay_cached(state: QueryState, entry: dict) -> QueryState:
    """Serve a cached passing answer: skip retrieval/generation/eval, push the
    stored answer onto the SSE queue and restore citations + eval scores so
    the terminal frame is contract-shaped. Persistence still runs so the
    conversation history stays complete."""
    state.cached = True
    answer = entry["answer"]
    state.answer_tokens = [answer]
    state.citations = list(entry.get("citations", []))
    scores = entry.get("eval_scores")
    if scores:
        state.eval_scores = EvalScores(**scores)
    state.session_turn_id = str(uuid_lib.uuid4())
    await _push_token(state, answer)
    return state


# ── Node 2: hybrid retrieve (+ expansion + RRF) ──────────────────────────────

async def node_retrieve(
    state: QueryState, repo: Repository, retrieval_svc: RetrievalService
) -> QueryState:
    """Embed -> expanded hybrid search -> RRF re-rank -> top-5 chunks.
    The pre-flight gate blocks generation when nothing usable came back."""
    t0 = time.perf_counter()
    retrieval_timings: dict[str, float] = {}
    try:
        state.retrieved_chunks = await retrieval_svc.retrieve(
            query=state.query,
            user_id=state.user_id,
            project=state.project,
            top_k=5,
            timings=retrieval_timings,
        )
    except Exception as exc:
        logger.error("retrieval_failed error=%s", str(exc)[:200])
        state.error = f"Retrieval failed: {str(exc)[:200]}"
        return state
    # Benchmark E2 — retrieval_ms covers the whole node; expand/embed/
    # search/rank are the RetrievalService-internal breakdown.
    state.stage_timings["retrieval_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    state.stage_timings.update(retrieval_timings)
    if not preflight_relevance_check(state.retrieved_chunks):
        state.blocked = True
    return state


# ── Node 3: generate (streaming accumulator) ─────────────────────────────────

async def node_generate(state: QueryState, generation_svc: GenerationService) -> QueryState:
    """Stream tokens from Ollama into a BUFFER (no SSE frames yet) and
    accumulate the full answer for the quality gate + persistence.
    Delivery is deferred to :func:`node_eval`, which replays the buffer
    only after the V3 L12 verdict — a blocked answer never reaches the
    client."""
    if state.error or state.blocked:
        state.answer_tokens = [NO_INFO_ANSWER]
        return state

    state.session_turn_id = str(uuid_lib.uuid4())
    tokens: list[str] = []
    t_gen0 = time.perf_counter()
    try:
        async for token in generation_svc.generate_stream(
            query=state.query,
            retrieved_chunks=state.retrieved_chunks,
            session_turn_id=state.session_turn_id,
            abort_event=state.abort_event,
        ):
            tokens.append(token)
    except Exception as exc:
        logger.error(
            "generation_failed error=%s", f"{type(exc).__name__}: {str(exc)[:200]}"
        )
        state.error = f"Generation failed: {type(exc).__name__}: {str(exc)[:200]}"
        return state

    answer_text = "".join(tokens)
    state.answer_tokens = tokens
    state.citations = generation_svc.extract_citations(
        answer_text, state.retrieved_chunks
    )
    # Benchmark E2 — generation wall time (stream start → stream end).
    state.stage_timings["generation_ms"] = round(
        (time.perf_counter() - t_gen0) * 1000, 3
    )
    return state


# ── Node 4: eval ─────────────────────────────────────────────────────────────

async def node_eval(state: QueryState, eval_service) -> QueryState:
    """Score the completed answer through the V3 L12 quality gate; a
    scoring failure degrades to eval_scores=None (done event carries
    eval_result=null) rather than failing the whole query.

    The verdict gates DELIVERY: the buffered answer is replayed as SSE
    token frames only when the verdict is not ``block`` (pass/warn, or
    fail-open when scoring crashed) — a blocked answer produces zero
    token frames on the wire."""
    if state.error or state.blocked:
        return state
    result = GenerationResult(
        answer_text="".join(state.answer_tokens),
        retrieved_chunks=state.citations,
        query=state.query,
        session_turn_id=state.session_turn_id or "",
        user_id=state.user_id,
    )
    # Ground the judge in the FULL retrieved chunk content (not the
    # 200-char citation snippets) so faithful answers are not penalised.
    contexts = [
        getattr(c, "content", "") or ""
        for c in state.retrieved_chunks
        if getattr(c, "content", "")
    ]
    t_eval0 = time.perf_counter()
    try:
        state.eval_scores = await eval_service.score(result, contexts=contexts)
    except Exception as exc:
        logger.warning("eval_failed error=%s", str(exc)[:200])
        return state
    # Benchmark E2 — eval wall time; a failed score stays absent from
    # stage_timings (never fabricated).
    state.stage_timings["eval_ms"] = round((time.perf_counter() - t_eval0) * 1000, 3)

    verdict_blocked = (
        state.eval_scores is not None and state.eval_scores.result == "block"
    )
    if not verdict_blocked:
        # pass/warn → deliver the buffered answer; eval_scores None is the
        # fail-open path (terminal frame carries eval_result=null).
        await _replay_answer(state)
    return state


# ── Node 5: persist turn + eval log ──────────────────────────────────────────

async def node_persist(state: QueryState, repo: Repository) -> QueryState:
    """Write the session turn (query/answer/citations/eval JSONB) and, when
    scored, the eval_logs row. Persistence failures are logged and swallowed
    — the answer has already streamed to the client."""
    if state.error:
        return state
    try:
        turn_id = await repo.write_session_turn(
            SessionTurn(
                turn_id=state.session_turn_id or str(uuid_lib.uuid4()),
                session_id=state.session_id or "",
                user_id=state.user_id,
                query=state.query,
                answer="".join(state.answer_tokens),
                citations=state.citations,
                eval_scores=state.eval_scores,
                created_at="",  # DB default NOW() — ignored on insert
            )
        )
        state.session_turn_id = turn_id

        # Cache replays never re-run eval — writing a synthetic eval_logs row
        # would double-count the original scoring in /eval/trends.
        if state.eval_scores is not None and not state.cached:
            await repo.write_eval_log(
                {
                    "log_type": "query_eval",
                    "user_id": state.user_id,
                    "project": state.project,
                    "turn_id": turn_id,
                    "faithfulness": state.eval_scores.faithfulness,
                    "relevance": state.eval_scores.relevance,
                    "context_precision": state.eval_scores.context_precision,
                    "hallucination_blocked": state.eval_scores.hallucination_blocked,
                    "result": state.eval_scores.result,
                }
            )
    except Exception as exc:
        logger.error("persist_failed error=%s", str(exc)[:200])
    return state


# ── Orchestration ────────────────────────────────────────────────────────────

class QueryAgent:
    """Runs the 5-node graph for one query. Reuses the request-scoped
    repository, the shared embedding client and one generation client."""

    def __init__(
        self,
        repo: Repository,
        embedding_svc: EmbeddingService | None = None,
        generation_svc: GenerationService | None = None,
        eval_service=None,
        llm_router=None,
    ) -> None:
        self.repo = repo
        self.embedding = embedding_svc or EmbeddingService(router=llm_router)
        self.retrieval = RetrievalService(repo, self.embedding)
        self.generation = generation_svc or GenerationService(router=llm_router)
        if eval_service is None:
            # Lazy import: app.eval.service imports EvalScores from THIS
            # module — a top-level import here would be circular.
            from ..eval.service import EvalService

            eval_service = EvalService(router=llm_router)
        self.eval_service = eval_service

    async def run(
        self,
        query: str,
        user_id: str,
        project: str | None = None,
        session_id: str | None = None,
        sse_queue: asyncio.Queue | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> QueryState:
        """Execute the full pipeline and return the final state. The router
        consumes token events from ``sse_queue`` concurrently and emits the
        terminal event produced by :meth:`drain_done_event`."""
        state = QueryState(
            query=query,
            user_id=user_id,
            project=project,
            session_id=session_id,
            sse_queue=sse_queue,
            abort_event=abort_event,
        )
        try:
            # V3 L7 — the 5-node LangGraph workflow is the orchestrator.
            from app.agents.query.graph import run_query_graph

            state = await run_query_graph(
                state,
                self.repo,
                self.retrieval,
                self.generation,
                self.eval_service,
            )
        except ImportError:  # langgraph absent — legacy linear chain
            state = await node_resolve_session(state, self.repo)
            cached_entry = await query_cache.get(
                query=state.query, user_id=state.user_id, project=state.project
            )
            if cached_entry is not None:
                state = await node_replay_cached(state, cached_entry)
            else:
                state = await node_retrieve(state, self.repo, self.retrieval)
                state = await node_generate(state, self.generation)
                state = await node_eval(state, self.eval_service)
            state = await node_persist(state, self.repo)

        # Hot-question cache (Task 8): tenant-scoped, pass-only, TTL-bounded.
        # Fresh answers only — replays carry state.cached=True.
        if (
            not state.cached
            and not state.error
            and not state.blocked
            and state.eval_scores is not None
        ):
            await query_cache.set(
                query=state.query,
                user_id=state.user_id,
                project=state.project,
                answer="".join(state.answer_tokens),
                citations=[_dump(c) for c in state.citations],
                eval_scores=_dump(state.eval_scores),
            )
        return state

    @staticmethod
    def drain_done_event(state: QueryState) -> dict:
        """Contract-shaped terminal SSE event (Part F).

        * ``block``: citations suppressed — the client must not present
          sources for an answer that was held back.
        * error: structured error payload, ``done=True``.
        """
        if state.error:
            return {
                "error": state.error[:200],
                "token": None,
                "done": True,
                "citations": [],
                "eval_result": None,
                "session_turn_id": None,
                "stage_timings": dict(state.stage_timings),
            }

        eval_result = None
        if state.eval_scores is not None:
            eval_result = state.eval_scores.result

        blocked = state.blocked or eval_result == "block"
        return {
            "token": None,
            "done": True,
            "citations": [] if blocked else [_dump(c) for c in state.citations],
            "eval_result": eval_result,
            "session_turn_id": state.session_turn_id,
            "stage_timings": dict(state.stage_timings),
        }
