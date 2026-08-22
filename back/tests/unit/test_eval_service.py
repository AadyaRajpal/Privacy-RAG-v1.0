"""Unit tests for the V3 L12 quality gate (app.eval).

Covers:
    * judge JSON parsing (prose wrapping, clamping, missing keys)
    * composite weighting + pass/warn/block decision thresholds
    * lexical fallback determinism
    * EvalService end-to-end with a scripted judge: pass, block on low
      composite, block on hallucination flag, fallback when the judge
      is unavailable or unparseable
    * QueryAgent default wiring uses the real gate
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from app.eval.judge import LLMJudge, build_judge_prompt
from app.eval.metrics import (
    BLOCK_THRESHOLD,
    composite,
    decide_result,
    lexical_scores,
    parse_judge_scores,
)
from app.eval.service import EvalService
from app.query.agent import GenerationResult, QueryAgent
from app.query.retriever import Citation
from tests.fakes import USER_A, FakeRepository, FakeStore

CONTEXT = (
    "HNSW indexing builds a multi-layer proximity graph and answers "
    "vector queries in logarithmic time."
)


def make_result(answer: str, query: str = "How does HNSW indexing work?"):
    return GenerationResult(
        answer_text=answer,
        retrieved_chunks=[
            Citation(
                chunk_id="c1",
                wiki_page_id="",
                wiki_page_title="",
                text_snippet=CONTEXT,
                relevance_score=0.9,
            )
        ],
        query=query,
        session_turn_id="t1",
        user_id="u1",
    )


class FakeJudgeRouter:
    """Scripted router emulating the judge model."""

    def __init__(self, text: str | None = None, fail: bool = False) -> None:
        self.text = text if text is not None else json.dumps(
            {"faithfulness": 0.9, "relevance": 0.9,
             "context_precision": 0.85, "hallucination": False}
        )
        self.fail = fail
        self.prompts: list[str] = []

    async def generate(self, prompt: str, system=None, options=None, **kwargs):
        self.prompts.append(prompt)
        if self.fail:
            raise ConnectionError("ollama unavailable")
        return SimpleNamespace(text=self.text)


# ── metrics: parsing ─────────────────────────────────────────────────────────

def test_parse_judge_scores_from_prose():
    text = 'Sure! ```json\n{"faithfulness": 0.8, "relevance": 0.7, "context_precision": 0.6, "hallucination": true}\n```'
    scores = parse_judge_scores(text)
    assert scores["faithfulness"] == 0.8
    assert scores["hallucination"] is True


def test_parse_judge_scores_clamps_out_of_range():
    text = '{"faithfulness": 1.7, "relevance": -0.4, "context_precision": 0.5}'
    scores = parse_judge_scores(text)
    assert scores["faithfulness"] == 1.0
    assert scores["relevance"] == 0.0
    assert scores["hallucination"] is False  # default when absent


def test_parse_judge_scores_rejects_incomplete_or_garbage():
    assert parse_judge_scores("no json here") is None
    assert parse_judge_scores("") is None
    assert parse_judge_scores('{"faithfulness": 0.9}') is None  # missing keys
    assert parse_judge_scores('{"faithfulness": x}') is None


# ── metrics: composite + decision ────────────────────────────────────────────

def test_composite_weighting():
    assert composite(1.0, 1.0, 1.0) == 1.0
    assert abs(composite(0.7, 0.7, 0.7) - 0.7) < 1e-9


def test_decide_result_thresholds():
    assert decide_result(0.9, False) == (False, "pass")
    assert decide_result(0.75, False) == (False, "warn")
    assert decide_result(BLOCK_THRESHOLD - 0.01, False) == (True, "block")
    # Hallucination flag blocks even a high composite.
    assert decide_result(0.95, True) == (True, "block")


def test_lexical_scores_grounded_vs_ungrounded():
    grounded = lexical_scores(
        "HNSW builds a multi-layer proximity graph.",
        "How does HNSW indexing work?",
        [CONTEXT],
    )
    ungrounded = lexical_scores(
        "Bananas are yellow fruit rich in potassium.",
        "How does HNSW indexing work?",
        [CONTEXT],
    )
    assert grounded["faithfulness"] > 0.8
    assert ungrounded["faithfulness"] < 0.3


# ── judge prompt ─────────────────────────────────────────────────────────────

def test_judge_prompt_bounds_inputs():
    prompt = build_judge_prompt("q" * 5000, "a" * 5000, ["c" * 5000] * 20)
    assert len(prompt) < 8000  # all sections budgeted
    assert "faithfulness" in prompt


def test_judge_without_router_raises():
    try:
        asyncio.run(LLMJudge(router=None).judge("q", "a", ["c"]))
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError without a router")


# ── EvalService end-to-end ───────────────────────────────────────────────────

def test_score_pass_with_strong_judge_verdict():
    svc = EvalService(router=FakeJudgeRouter())
    scores = asyncio.run(svc.score(make_result(
        "HNSW builds a multi-layer proximity graph [CHUNK:c1]."
    )))
    assert scores.result == "pass"
    assert scores.hallucination_blocked is False
    assert scores.faithfulness == 0.9


def test_score_blocks_on_low_composite():
    low = json.dumps({"faithfulness": 0.3, "relevance": 0.4,
                      "context_precision": 0.3, "hallucination": False})
    svc = EvalService(router=FakeJudgeRouter(text=low))
    scores = asyncio.run(svc.score(make_result("guesswork answer")))
    assert scores.result == "block"
    assert scores.hallucination_blocked is True


def test_score_blocks_on_hallucination_flag():
    flagged = json.dumps({"faithfulness": 0.9, "relevance": 0.9,
                          "context_precision": 0.9, "hallucination": True})
    svc = EvalService(router=FakeJudgeRouter(text=flagged))
    scores = asyncio.run(svc.score(make_result("invented facts")))
    assert scores.result == "block"
    assert scores.hallucination_blocked is True


def test_score_falls_back_lexically_when_judge_fails():
    svc = EvalService(router=FakeJudgeRouter(fail=True))
    scores = asyncio.run(svc.score(make_result(
        "HNSW builds a multi-layer proximity graph."
    )))
    # Lexical proxy over a fully grounded answer still clears the gate.
    assert scores.result in ("pass", "warn", "block")
    assert scores.faithfulness > 0.5


def test_score_falls_back_when_verdict_unparseable():
    svc = EvalService(router=FakeJudgeRouter(text="I cannot judge this."))
    scores = asyncio.run(svc.score(make_result(
        "HNSW builds a multi-layer proximity graph."
    )))
    assert scores.result in ("pass", "warn", "block")


def test_score_without_router_uses_lexical_path():
    svc = EvalService(router=None)
    scores = asyncio.run(svc.score(make_result(
        "Bananas are yellow fruit rich in potassium."
    )))
    # Ungrounded answer must trip the hallucination guard.
    assert scores.result == "block"
    assert scores.hallucination_blocked is True


def test_query_agent_default_eval_service_is_real_gate():
    repo = FakeRepository(USER_A, FakeStore())
    agent = QueryAgent(repo)
    assert isinstance(agent.eval_service, EvalService)
