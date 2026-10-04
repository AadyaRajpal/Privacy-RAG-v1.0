"""Query agent unit tests — ACCT-05 (Task 7).

Exercises the five-node pipeline (resolve_session -> retrieve -> generate ->
eval -> persist) against in-memory doubles: buffered generation + gated
replay semantics, the pre-flight relevance gate, citation extraction,
degradation and the contract-shaped terminal SSE event.
"""

from __future__ import annotations

import asyncio

import pytest

from app.query.agent import (
    NO_INFO_ANSWER,
    PREFLIGHT_MIN_SCORE,
    SSE_QUEUE_MAXSIZE,
    EvalScores,
    GenerationService,
    MockEvalService,
    QueryAgent,
    QueryState,
    _push_token,
    _replay_answer,
    node_eval,
    node_generate,
    node_persist,
    node_retrieve,
    preflight_relevance_check,
)
from app.query.retriever import RetrievedChunk
from tests.fakes import (
    USER_A,
    FakeEmbeddingService,
    FakeGenerationService,
    FakeRepository,
    FakeStore,
)


class ScriptedEvalService:
    """Scripted gate verdict; records the contexts it was handed so tests
    can assert the judge hears the full retrieved chunk content."""

    def __init__(self, verdict: str = "pass") -> None:
        self.verdict = verdict
        self.contexts_seen = None

    async def score(self, result, contexts=None):
        self.contexts_seen = contexts
        blocked = self.verdict == "block"
        score = 0.4 if blocked else 0.9
        return EvalScores(
            faithfulness=score,
            relevance=score,
            context_precision=1.0 if blocked else 0.85,
            hallucination_blocked=blocked,
            result=self.verdict,
        )


def _drain_tokens(queue: asyncio.Queue) -> list[str]:
    """Collect every token frame currently buffered on the SSE queue."""
    tokens: list[str] = []
    while not queue.empty():
        event = queue.get_nowait()
        if event.get("token"):
            tokens.append(event["token"])
    return tokens


def make_chunk(chunk_id: str = "chunk-1", score: float = 0.9, vector_score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        content=f"content of {chunk_id}",
        project="corpus",
        relevance_score=score,
        vector_score=vector_score,
    )


@pytest.fixture
def store():
    return FakeStore()


@pytest.fixture
def repo(store):
    return FakeRepository(USER_A, store)


def agent(repo, generation=None) -> QueryAgent:
    # MockEvalService keeps these streaming/persistence tests hermetic;
    # the real quality gate (V3 L12) is covered in test_eval_service.py.
    return QueryAgent(
        repo=repo,
        embedding_svc=FakeEmbeddingService(),
        generation_svc=generation or FakeGenerationService(),
        eval_service=MockEvalService(),
    )


# ── Pre-flight gate ──────────────────────────────────────────────────────────

def test_preflight_blocks_empty_retrieval():
    assert preflight_relevance_check([]) is False


def test_preflight_blocks_low_relevance_top_chunk():
    assert preflight_relevance_check([make_chunk(score=PREFLIGHT_MIN_SCORE / 2)]) is False


def test_preflight_passes_relevant_top_chunk():
    assert preflight_relevance_check([make_chunk(score=PREFLIGHT_MIN_SCORE)]) is True


def test_preflight_blocks_low_similarity_despite_good_rrf():
    # ANN always returns *something* — rank-based score alone would pass;
    # the cosine floor is what rejects off-topic questions.
    from app.query.agent import PREFLIGHT_MIN_SIMILARITY

    chunk = make_chunk(score=0.9, vector_score=PREFLIGHT_MIN_SIMILARITY / 2)
    assert preflight_relevance_check([chunk]) is False


# ── SSE queue plumbing ───────────────────────────────────────────────────────

def test_sse_queue_is_bounded():
    assert SSE_QUEUE_MAXSIZE == 200


async def test_push_token_sets_abort_when_queue_full():
    state = QueryState(query="q", user_id=USER_A)
    state.sse_queue = asyncio.Queue(maxsize=1)
    state.abort_event = asyncio.Event()
    await _push_token(state, "first")
    await _push_token(state, "second")  # queue full → abort
    assert state.abort_event.is_set()


async def test_push_token_noop_without_queue():
    state = QueryState(query="q", user_id=USER_A)
    await _push_token(state, "token")  # must not raise


# ── Node behaviour ───────────────────────────────────────────────────────────

async def test_node_generate_blocked_state_yields_fixed_no_info_answer():
    state = QueryState(query="weather in tokyo?", user_id=USER_A, blocked=True)
    state = await node_generate(state, FakeGenerationService())
    assert state.answer_tokens == [NO_INFO_ANSWER]
    assert state.session_turn_id is None  # generation never called Ollama


async def test_node_retrieve_sets_error_on_embedding_failure(repo):
    class BrokenEmbedder:
        async def embed(self, text):
            raise ConnectionError("ollama down")

    broken_agent = QueryAgent(
        repo=repo,
        embedding_svc=BrokenEmbedder(),
        generation_svc=FakeGenerationService(),
    )
    state = QueryState(query="q", user_id=USER_A)
    state = await node_retrieve(state, repo, broken_agent.retrieval)
    assert state.error is not None
    assert "Retrieval failed" in state.error


async def test_node_persist_swallows_write_failures():
    class BrokenRepo:
        user_id = USER_A

        async def write_session_turn(self, turn):
            raise RuntimeError("db down")

        async def write_eval_log(self, data):
            raise AssertionError("eval log must not be attempted after turn failure")

    state = QueryState(query="q", user_id=USER_A)
    state.answer_tokens = ["answer"]
    state.session_id = "00000000-0000-0000-0000-000000000000"
    state.session_turn_id = "11111111-1111-1111-1111-111111111111"
    result = await node_persist(state, BrokenRepo())
    assert result is state  # degraded, not raised


async def test_mock_eval_service_returns_constant_pass():
    from app.query.agent import GenerationResult

    scores = await MockEvalService().score(
        GenerationResult(
            answer_text="a",
            retrieved_chunks=[],
            query="q",
            session_turn_id="t",
            user_id=USER_A,
        )
    )
    assert scores.result == "pass"
    assert scores.hallucination_blocked is False


# ── Citation extraction ──────────────────────────────────────────────────────

def test_extract_citations_uses_chunk_markers():
    svc = GenerationService()
    chunks = [make_chunk("aaaa"), make_chunk("bbbb")]
    citations = svc.extract_citations("see [CHUNK:aaaa] and more", chunks)
    assert len(citations) == 1
    assert citations[0].chunk_id == "aaaa"


def test_extract_citations_falls_back_to_top_three():
    svc = GenerationService()
    chunks = [make_chunk(f"c{i}") for i in range(5)]
    citations = svc.extract_citations("no markers at all", chunks)
    assert [c.chunk_id for c in citations] == ["c0", "c1", "c2"]


# ── Terminal SSE event ───────────────────────────────────────────────────────

def test_drain_done_event_error_shape():
    state = QueryState(query="q", user_id=USER_A)
    state.error = "Retrieval failed: db down"
    event = QueryAgent.drain_done_event(state)
    assert event["done"] is True
    assert event["error"].startswith("Retrieval failed")
    assert event["citations"] == []
    assert event["session_turn_id"] is None


def test_drain_done_event_suppresses_citations_when_blocked():
    state = QueryState(query="q", user_id=USER_A, blocked=True)
    state.citations = [RetrievalService_citation()]
    event = QueryAgent.drain_done_event(state)
    assert event["done"] is True
    assert event["citations"] == []
    assert event["eval_result"] is None


def RetrievalService_citation():
    from app.query.retriever import RetrievalService

    return RetrievalService.to_citation(make_chunk())


def test_drain_done_event_carries_citations_and_eval_on_pass():
    from app.query.agent import EvalScores
    from app.query.retriever import RetrievalService

    state = QueryState(query="q", user_id=USER_A)
    state.session_turn_id = "turn-1"
    state.citations = [RetrievalService.to_citation(make_chunk())]
    state.eval_scores = EvalScores(
        faithfulness=0.9,
        relevance=0.8,
        context_precision=0.7,
        hallucination_blocked=False,
        result="pass",
    )
    event = QueryAgent.drain_done_event(state)
    assert event["done"] is True
    assert event["eval_result"] == "pass"
    assert event["session_turn_id"] == "turn-1"
    assert event["citations"][0]["chunk_id"] == "chunk-1"


# ── Full agent run ───────────────────────────────────────────────────────────

async def test_full_run_streams_tokens_and_persists(repo, store):
    generation = FakeGenerationService()
    queue: asyncio.Queue = asyncio.Queue(maxsize=SSE_QUEUE_MAXSIZE)
    state = await agent(repo, generation).run(
        query="What is HNSW indexing?",
        user_id=USER_A,
        project="corpus",
        sse_queue=queue,
        abort_event=asyncio.Event(),
    )

    # buffered tokens replayed to the SSE queue after the gate passes
    token_events = []
    while not queue.empty():
        event = queue.get_nowait()
        if event.get("token"):
            token_events.append(event)
    assert len(token_events) == len(generation.tokens)
    # TTFT is recorded at the first delivered byte (post-gate).
    assert "ttft_ms" in state.stage_timings

    assert state.blocked is False
    assert state.error is None
    assert state.eval_scores is not None
    assert state.session_id is not None
    # turn + eval log persisted with the authenticated user id
    assert len(store.turns) == 1
    assert store.turns[0].user_id == USER_A
    assert store.eval_logs[-1]["log_type"] == "query_eval"
    assert store.eval_logs[-1]["result"] == "pass"


async def test_full_run_blocks_on_empty_retrieval(repo, store):
    store.search_rows = []
    generation = FakeGenerationService()
    state = await agent(repo, generation).run(
        query="weather in tokyo?", user_id=USER_A
    )
    assert state.blocked is True
    assert generation.generate_calls == []  # no Ollama call for gated queries
    assert state.answer_tokens == [NO_INFO_ANSWER]
    event = QueryAgent.drain_done_event(state)
    assert event["done"] is True
    assert event["citations"] == []


async def test_full_run_search_outage_blocks_without_error(repo, store):
    """All variant searches failing degrades to empty retrieval → the
    pre-flight gate blocks; the answer is held back without an error."""
    store.search_error = RuntimeError("db down")
    generation = FakeGenerationService()
    state = await agent(repo, generation).run(query="q", user_id=USER_A)
    assert state.blocked is True
    assert state.error is None
    assert generation.generate_calls == []
    event = QueryAgent.drain_done_event(state)
    assert event["done"] is True
    assert event["citations"] == []
    assert store.turns == [] or store.turns[0].answer == NO_INFO_ANSWER


async def test_full_run_generation_failure_degrades_to_error(repo):
    state = await agent(repo, FakeGenerationService(fail=True)).run(
        query="q", user_id=USER_A
    )
    assert state.error is not None
    assert "Generation failed" in state.error


# ── Gate-gated delivery (F/G — buffered generation, post-eval replay) ────────

async def test_full_run_block_emits_zero_token_frames(repo, store):
    """F — a BLOCK verdict from the quality gate must prevent delivery:
    the buffer is held back and ZERO token frames reach the SSE queue."""
    generation = FakeGenerationService()
    queue: asyncio.Queue = asyncio.Queue(maxsize=SSE_QUEUE_MAXSIZE)
    agent = QueryAgent(
        repo=repo,
        embedding_svc=FakeEmbeddingService(),
        generation_svc=generation,
        eval_service=ScriptedEvalService(verdict="block"),
    )
    state = await agent.run(
        query="What is HNSW indexing? (block replay)",  # unique: no cache pop
        user_id=USER_A,
        project="corpus",
        sse_queue=queue,
        abort_event=asyncio.Event(),
    )
    assert len(generation.generate_calls) == 1  # generation DID happen
    assert _drain_tokens(queue) == []
    assert state.eval_scores is not None
    assert state.eval_scores.result == "block"
    assert state.answer_tokens  # still accumulated internally for the record
    event = QueryAgent.drain_done_event(state)
    assert event["done"] is True
    assert event["eval_result"] == "block"
    assert event["citations"] == []  # sources suppressed for held-back answers


async def test_full_run_pass_replays_buffered_tokens(repo, store):
    """G — a passing verdict replays the buffered answer as token frames."""
    generation = FakeGenerationService(tokens=["alpha ", "beta ", "gamma "])
    queue: asyncio.Queue = asyncio.Queue(maxsize=SSE_QUEUE_MAXSIZE)
    state = await agent(repo, generation).run(
        query="What is HNSW indexing? (pass replay)",  # unique: no cache pop
        user_id=USER_A,
        project="corpus",
        sse_queue=queue,
        abort_event=asyncio.Event(),
    )
    assert _drain_tokens(queue) == ["alpha ", "beta ", "gamma "]
    assert state.eval_scores.result == "pass"
    assert "ttft_ms" in state.stage_timings


async def test_full_run_warn_replays_buffered_tokens(repo, store):
    """G — a warning verdict still delivers (borderline, not blocked)."""
    generation = FakeGenerationService(tokens=["x", "y"])
    queue: asyncio.Queue = asyncio.Queue(maxsize=SSE_QUEUE_MAXSIZE)
    agent = QueryAgent(
        repo=repo,
        embedding_svc=FakeEmbeddingService(),
        generation_svc=generation,
        eval_service=ScriptedEvalService(verdict="warn"),
    )
    state = await agent.run(
        query="What is HNSW indexing? (warn replay)",  # unique: no cache pop
        user_id=USER_A,
        project="corpus",
        sse_queue=queue,
        abort_event=asyncio.Event(),
    )
    assert _drain_tokens(queue) == ["x", "y"]
    assert state.eval_scores.result == "warn"


async def test_replay_answer_streams_all_tokens_with_draining_consumer():
    """Answers longer than SSE_QUEUE_MAXSIZE must not lose tail tokens — the
    replay awaits bounded queue space while the router drains concurrently."""
    state = QueryState(query="q", user_id=USER_A)
    state.answer_tokens = [f"tok{i} " for i in range(250)]  # > 200 queue slots
    state.sse_queue = asyncio.Queue(maxsize=SSE_QUEUE_MAXSIZE)
    state.abort_event = asyncio.Event()

    received: list[str] = []

    async def drain() -> None:
        while True:
            try:
                event = await asyncio.wait_for(state.sse_queue.get(), timeout=1.0)
            except TimeoutError:
                break
            if event.get("token"):
                received.append(event["token"])
            state.sse_queue.task_done()

    drainer = asyncio.create_task(drain())
    await _replay_answer(state)
    await asyncio.wait_for(drainer, timeout=5.0)
    assert received == state.answer_tokens
    assert "ttft_ms" in state.stage_timings


async def test_replay_answer_aborts_on_client_disconnect():
    state = QueryState(query="q", user_id=USER_A)
    state.answer_tokens = ["a", "b"]
    state.sse_queue = asyncio.Queue(maxsize=1)
    state.abort_event = asyncio.Event()
    state.abort_event.set()
    await _replay_answer(state)  # must return promptly, emit nothing
    assert state.sse_queue.empty()


async def test_node_eval_passes_full_chunk_content_to_judge(repo):
    """H — node_eval grounds the judge in the FULL retrieved chunk content,
    not the 200-char citation snippet."""
    state = QueryState(query="What is HNSW indexing?", user_id=USER_A)
    state.answer_tokens = ["HNSW builds a graph."]
    long_content = ("ab cdefgh " * 50) + "FULL_CHUNK_MARKER"
    state.retrieved_chunks = [
        RetrievedChunk(
            chunk_id="c-full",
            document_id="d1",
            content=long_content,
            project="corpus",
            relevance_score=0.9,
        )
    ]
    svc = ScriptedEvalService(verdict="pass")
    await node_eval(state, svc)
    assert svc.contexts_seen == [long_content]
    assert state.eval_scores is not None


# ── Benchmark instrumentation (Phase 3) ──────────────────────────────────────

def test_drain_done_event_carries_stage_timings():
    state = QueryState(query="q", user_id=USER_A)
    state.stage_timings["retrieval_ms"] = 1.5
    state.stage_timings["generation_ms"] = 42.0
    event = QueryAgent.drain_done_event(state)
    assert event["done"] is True
    assert event["stage_timings"] == {"retrieval_ms": 1.5, "generation_ms": 42.0}


def test_drain_done_event_stage_timings_empty_by_default():
    state = QueryState(query="q", user_id=USER_A)
    event = QueryAgent.drain_done_event(state)
    assert event["done"] is True
    assert event["stage_timings"] == {}
