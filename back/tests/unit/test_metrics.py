"""Unit tests for the V3 L14 Prometheus instrumentation (app.core.metrics).

Covers:
    * route label normalisation (cardinality guard)
    * MetricsMiddleware request counting + latency observation
    * TTFT observation at the first DELIVERED token (post-gate replay),
      once per run — generation itself is buffered and observes nothing
    * eval-score histograms + hallucination block counter
    * the /metrics exposition carrying the dashboard metric names
"""

from __future__ import annotations

import asyncio

from prometheus_client import REGISTRY

from app.core.metrics import (
    MetricsMiddleware,
    generate_latest,
    route_label,
)
from app.eval.service import EvalService
from app.query.agent import GenerationResult, QueryState, node_generate
from app.query.retriever import Citation
from tests.fakes import USER_A


def _sample(name: str, labels: dict | None = None) -> float:
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


# ── route_label ──────────────────────────────────────────────────────────────

def test_route_label_exact_for_known_routes():
    assert route_label("/api/v1/query") == "/api/v1/query"
    assert route_label("/api/v1/wiki/index") == "/api/v1/wiki/index"
    assert route_label("/healthz") == "/healthz"


def test_route_label_templates_uuid_paths():
    assert route_label("/api/v1/wiki/abc-123") == "/api/v1/wiki/{page_id}"
    assert (
        route_label("/api/v1/sessions/xyz")
        == "/api/v1/sessions/{session_id}"
    )


def test_route_label_other():
    assert route_label("/definitely/not/a/route") == "other"


# ── MetricsMiddleware ────────────────────────────────────────────────────────

async def _serve(path: str, status: int = 200):
    sent: list[dict] = []

    async def inner(scope, receive, send) -> None:
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def send(message) -> None:
        sent.append(message)

    await MetricsMiddleware(inner)(
        {"type": "http", "method": "GET", "path": path}, None, send
    )
    return sent


def test_middleware_counts_requests_and_latency():
    labels = {"method": "GET", "route": "/healthz", "status": "200"}
    before = _sample("app_http_requests_total", labels)
    dur_labels = {"method": "GET", "route": "/healthz"}
    dur_before = _sample("app_http_request_duration_seconds_count", dur_labels)

    sent = asyncio.run(_serve("/healthz"))
    assert [m["type"] for m in sent] == [
        "http.response.start",
        "http.response.body",
    ]
    assert _sample("app_http_requests_total", labels) == before + 1
    assert (
        _sample("app_http_request_duration_seconds_count", dur_labels)
        == dur_before + 1
    )


def test_middleware_records_status_and_template_route():
    asyncio.run(_serve("/api/v1/wiki/some-uuid", 404))
    labels = {
        "method": "GET",
        "route": "/api/v1/wiki/{page_id}",
        "status": "404",
    }
    assert _sample("app_http_requests_total", labels) >= 1


def test_middleware_skips_scrape_endpoint():
    labels = {"method": "GET", "route": "/metrics", "status": "200"}
    before = _sample("app_http_requests_total", labels)
    asyncio.run(_serve("/metrics"))
    assert _sample("app_http_requests_total", labels) == before  # not counted


# ── TTFT instrumentation ─────────────────────────────────────────────────────

class FakeGeneration:
    """Yields a handful of tokens like GenerationService.generate_stream."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens

    async def generate_stream(self, **kwargs):
        for token in self.tokens:
            yield token

    def extract_citations(self, answer, chunks):
        return []


def test_node_generate_buffers_without_ttft_observation():
    before = _sample("app_query_ttft_seconds_count")
    state = QueryState(query="q", user_id=USER_A)
    state.sse_queue = asyncio.Queue()
    state.abort_event = asyncio.Event()
    result = asyncio.run(
        node_generate(state, FakeGeneration(["Hello", " world"]))
    )
    assert result.answer_tokens == ["Hello", " world"]
    # Generation is buffered — tokens are NOT streamed and TTFT is NOT
    # observed until the gate verdict triggers the post-eval replay.
    assert _sample("app_query_ttft_seconds_count") == before
    assert state.sse_queue.empty()


def test_replay_answer_observes_ttft_once_per_run():
    from app.query.agent import _replay_answer

    before = _sample("app_query_ttft_seconds_count")
    state = QueryState(query="q", user_id=USER_A)
    state.answer_tokens = ["Hello", " world"]
    state.sse_queue = asyncio.Queue()
    state.abort_event = asyncio.Event()
    asyncio.run(_replay_answer(state))
    # Exactly one observation even though two tokens were replayed.
    assert _sample("app_query_ttft_seconds_count") == before + 1
    assert "ttft_ms" in state.stage_timings


# ── Eval gate instrumentation ────────────────────────────────────────────────

class FakeJudgeRouter:
    def __init__(self, text: str) -> None:
        self.text = text

    async def generate(self, prompt, system=None, options=None, **kwargs):
        class R:
            pass

        r = R()
        r.text = self.text
        return r


def _make_result(answer: str) -> GenerationResult:
    return GenerationResult(
        answer_text=answer,
        retrieved_chunks=[
            Citation(
                chunk_id="c1",
                wiki_page_id="",
                wiki_page_title="",
                text_snippet="HNSW builds a multi-layer proximity graph.",
                relevance_score=0.9,
            )
        ],
        query="How does HNSW indexing work?",
        session_turn_id="t1",
        user_id="u1",
    )


def test_eval_service_feeds_score_histograms():
    good = (
        '{"faithfulness": 0.9, "relevance": 0.85, '
        '"context_precision": 0.8, "hallucination": false}'
    )
    svc = EvalService(router=FakeJudgeRouter(good))
    faith_before = _sample("app_eval_score_count", {"metric": "faithfulness"})
    pass_before = _sample("app_query_results_total", {"result": "pass"})

    scores = asyncio.run(
        svc.score(_make_result("HNSW builds a multi-layer proximity graph."))
    )
    assert scores.result == "pass"
    assert _sample("app_eval_score_count", {"metric": "faithfulness"}) == faith_before + 1
    assert _sample("app_eval_score_count", {"metric": "relevance"}) >= 1
    assert _sample("app_query_results_total", {"result": "pass"}) == pass_before + 1


def test_eval_service_counts_hallucination_blocks():
    flagged = (
        '{"faithfulness": 0.9, "relevance": 0.9, '
        '"context_precision": 0.9, "hallucination": true}'
    )
    svc = EvalService(router=FakeJudgeRouter(flagged))
    before = _sample("app_hallucination_blocks_total")
    scores = asyncio.run(svc.score(_make_result("invented facts")))
    assert scores.result == "block"
    assert _sample("app_hallucination_blocks_total") == before + 1
    assert _sample("app_query_results_total", {"result": "block"}) >= 1


# ── Exposition ───────────────────────────────────────────────────────────────

def test_exposition_contains_dashboard_metrics():
    payload = generate_latest().decode("utf-8")
    # HELP lines exist even before the first labelled observation.
    for name in (
        "app_http_requests_total",
        "app_query_ttft_seconds",
        "app_eval_score",
        "app_hallucination_blocks_total",
        "app_ingest_chunks_total",
        "app_ollama_request_duration_seconds",
        "app_tokens_generated_total",
        "app_embedding_duration_seconds",
    ):
        assert f"# HELP {name} " in payload
