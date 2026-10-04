"""Unit tests for the V3 L12 quality gate (app.eval).

Covers:
    * judge JSON parsing (prose wrapping, string booleans, clamping,
      missing keys, trailing prose)
    * composite weighting + the initial pass/warn/block verdict policy
    * lexical fallback determinism (quality signals, never a block)
    * EvalService end-to-end with a scripted judge: pass, block on the
      explicit hallucination flag, warn on low scores, fallback when the
      judge is unavailable or unparseable
    * QueryAgent default wiring uses the real gate
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from app.eval.judge import LLMJudge, build_judge_prompt
from app.eval.metrics import (
    BLOCK_THRESHOLD,
    WARN_THRESHOLD,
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


def test_parse_judge_scores_trailing_prose_after_json():
    # The model kept writing after the object, braces included — the parser
    # must read exactly the first JSON object and ignore the rest.
    text = (
        '{"faithfulness": 0.8, "relevance": 0.7, "context_precision": 0.6, '
        '"hallucination": false} Here is my reasoning {with more braces}.'
    )
    scores = parse_judge_scores(text)
    assert scores["faithfulness"] == 0.8
    assert scores["hallucination"] is False


# D/E — string booleans from small local models must never leak through
# Python truthiness (bool("false") is True, which used to block everything).

def test_parse_judge_scores_hallucination_string_false_is_false():
    scores = parse_judge_scores(
        '{"faithfulness": 0.9, "relevance": 0.9, "context_precision": 0.85, '
        '"hallucination": "false"}'
    )
    assert scores is not None
    assert scores["hallucination"] is False


def test_parse_judge_scores_hallucination_string_true_is_true():
    scores = parse_judge_scores(
        '{"faithfulness": 0.9, "relevance": 0.9, "context_precision": 0.85, '
        '"hallucination": "true"}'
    )
    assert scores is not None
    assert scores["hallucination"] is True


def test_parse_judge_scores_hallucination_case_and_whitespace_insensitive():
    assert parse_judge_scores(
        '{"faithfulness": 0.9, "relevance": 0.9, "context_precision": 0.85, '
        '"hallucination": " False "}'
    )["hallucination"] is False
    assert parse_judge_scores(
        '{"faithfulness": 0.9, "relevance": 0.9, "context_precision": 0.85, '
        '"hallucination": "TRUE"}'
    )["hallucination"] is True


def test_parse_judge_scores_unknown_flag_defaults_false():
    # Garbage flag values must not manufacture a hallucination claim.
    assert parse_judge_scores(
        '{"faithfulness": 0.9, "relevance": 0.9, "context_precision": 0.85, '
        '"hallucination": "banana"}'
    )["hallucination"] is False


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


def test_decide_result_policy():
    # B — judge path: the explicit hallucination flag blocks at any score.
    assert decide_result(0.95, True) == (True, "block")
    assert decide_result(0.2, True) == (True, "block")
    # A — judge path: hallucination false → composite only separates
    # warn from pass; a low composite NEVER blocks in this policy.
    assert decide_result(0.9, False) == (False, "pass")
    assert decide_result(0.75, False) == (False, "warn")
    assert decide_result(BLOCK_THRESHOLD - 0.01, False) == (False, "warn")
    assert decide_result(WARN_THRESHOLD, False) == (False, "pass")
    # None flag (never produced on a parsed judge path) behaves like False.
    assert decide_result(0.95, None) == (False, "pass")
    # C — lexical path: quality signals only — warn/pass, NEVER block.
    assert decide_result(0.0, None, source="lexical") == (False, "warn")
    assert decide_result(0.95, None, source="lexical") == (False, "pass")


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


def test_lexical_scores_never_claims_hallucination():
    # The token-overlap proxy cannot assert intent — hallucination stays
    # None so a block can never originate from the lexical fallback.
    grounded = lexical_scores(
        "HNSW builds a multi-layer proximity graph.",
        "How does HNSW indexing work?",
        [CONTEXT],
    )
    rephrased = lexical_scores(
        "These vector-search structures answer queries in logarithmic time.",
        "How does HNSW indexing work?",
        [CONTEXT],
    )
    assert grounded["hallucination"] is None
    assert rephrased["hallucination"] is None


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


def test_score_judge_low_composite_warns_not_blocks():
    # I — weak judge scores alone must not block an answer in this policy.
    low = json.dumps({"faithfulness": 0.3, "relevance": 0.4,
                      "context_precision": 0.3, "hallucination": False})
    svc = EvalService(router=FakeJudgeRouter(text=low))
    scores = asyncio.run(svc.score(make_result("guesswork answer")))
    assert scores.result == "warn"
    assert scores.hallucination_blocked is False


def test_score_blocks_on_hallucination_flag():
    flagged = json.dumps({"faithfulness": 0.9, "relevance": 0.9,
                          "context_precision": 0.9, "hallucination": True})
    svc = EvalService(router=FakeJudgeRouter(text=flagged))
    scores = asyncio.run(svc.score(make_result("invented facts")))
    assert scores.result == "block"
    assert scores.hallucination_blocked is True


def test_score_judge_string_false_flag_does_not_block():
    # D at the service boundary: a judge emitting "false" as a JSON string
    # must NOT turn into a block.
    text = ('{"faithfulness": 0.9, "relevance": 0.9, '
            '"context_precision": 0.85, "hallucination": "false"}')
    svc = EvalService(router=FakeJudgeRouter(text=text))
    scores = asyncio.run(svc.score(make_result(
        "HNSW builds a multi-layer proximity graph."
    )))
    assert scores.hallucination_blocked is False
    assert scores.result in ("pass", "warn")


def test_score_judge_receives_provided_full_contexts():
    # H — full retrieved chunk content reaches the judge. The marker sits at
    # char ~450, far beyond the 200-char citation snippet, so this proves the
    # judge heard the whole chunk (judge CONTEXT_CHAR_LIMIT is 600).
    router = FakeJudgeRouter()
    svc = EvalService(router=router)
    full_context = ("ab cdefgh " * 50) + "FULL_CONTEXT_MARKER"
    asyncio.run(svc.score(
        make_result("HNSW builds a multi-layer proximity graph."),
        contexts=[full_context],
    ))
    assert router.prompts
    assert "FULL_CONTEXT_MARKER" in router.prompts[0]


def test_score_falls_back_lexically_when_judge_fails():
    svc = EvalService(router=FakeJudgeRouter(fail=True))
    scores = asyncio.run(svc.score(make_result(
        "HNSW builds a multi-layer proximity graph."
    )))
    # I — a judge outage must NOT block every answer: the lexical fallback
    # is a quality signal that can only produce warn/pass.
    assert scores.result in ("pass", "warn")
    assert scores.hallucination_blocked is False
    assert scores.faithfulness > 0.5


def test_score_falls_back_when_verdict_unparseable():
    svc = EvalService(router=FakeJudgeRouter(text="I cannot judge this."))
    scores = asyncio.run(svc.score(make_result(
        "HNSW builds a multi-layer proximity graph."
    )))
    assert scores.result in ("pass", "warn")
    assert scores.hallucination_blocked is False


def test_score_without_router_lexical_never_blocks():
    svc = EvalService(router=None)
    scores = asyncio.run(svc.score(make_result(
        "Bananas are yellow fruit rich in potassium."
    )))
    # C — ungrounded lexical fallback → warn (quality signal), never block.
    assert scores.result == "warn"
    assert scores.hallucination_blocked is False


def test_query_agent_default_eval_service_is_real_gate():
    repo = FakeRepository(USER_A, FakeStore())
    agent = QueryAgent(repo)
    assert isinstance(agent.eval_service, EvalService)
