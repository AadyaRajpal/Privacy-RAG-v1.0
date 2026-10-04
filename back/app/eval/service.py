"""Real EvalService — the V3 Layer 12 quality gate.

Replaces ``MockEvalService`` as the QueryAgent default. Same call
signature (``score(GenerationResult) -> EvalScores``) the agent already
programs against; the mock stays available for hermetic tests.

Scoring flow per answer:
    1. local LLM judge scores faithfulness / relevance / context
       precision + an explicit hallucination flag (one call);
    2. unparseable verdict or unavailable judge -> deterministic lexical
       fallback — answers are never shipped unscored;
    3. verdict policy: an explicit ``hallucination: true`` judge flag
       trips the guard (``hallucination_blocked=True``, ``result="block"``).
       The composite score only separates warn from pass; the lexical
       fallback can never block.

``contexts`` may be passed explicitly with the FULL retrieved chunk text
so the judge hears the same evidence the generator saw (the 200-char
citation snippets alone systematically under-score faithful answers).

Privacy: the judge goes through the L6 router's local-first chain; this
service itself makes no network calls and logs no content.
"""

from __future__ import annotations

import logging

from ..core.metrics import (
    EVAL_SCORE,
    HALLUCINATION_BLOCKS_TOTAL,
    QUERY_RESULTS_TOTAL,
)
from ..query.agent import EvalScores
from .judge import LLMJudge
from .metrics import (
    composite,
    decide_result,
    lexical_scores,
    parse_judge_scores,
)

logger = logging.getLogger("app.eval.service")


def _context_texts(result) -> list[str]:
    """Context passages backing the answer — citation snippets.

    ``GenerationResult.retrieved_chunks`` carries Citation objects whose
    contract field is ``text_snippet``; tolerate ``content`` for duck-typed
    doubles used in tests.
    """
    texts = []
    for chunk in result.retrieved_chunks or []:
        text = getattr(chunk, "text_snippet", None) or getattr(chunk, "content", "")
        if text:
            texts.append(text)
    return texts


class EvalService:
    """Quality gate over one generated answer (contract: score())."""

    def __init__(self, judge: LLMJudge | None = None, router=None) -> None:
        self.judge = judge if judge is not None else LLMJudge(router=router)

    async def score(
        self, result, contexts: list[str] | None = None
    ) -> EvalScores:
        if contexts is None:
            contexts = _context_texts(result)
        answer = result.answer_text or ""

        # The judge is the primary hallucination detector; the lexical path
        # is a quality-signal fallback that must never claim hallucination.
        source = "lexical"
        scores = None
        try:
            raw = await self.judge.judge(result.query, answer, contexts)
            scores = parse_judge_scores(raw)
            if scores is None:
                logger.warning("eval_judge_unparseable — lexical fallback")
            else:
                source = "judge"
        except Exception as exc:  # noqa: BLE001 — the gate must always score
            logger.warning(
                "eval_judge_unavailable error=%s — lexical fallback",
                str(exc)[:200],
            )
        if scores is None:
            scores = lexical_scores(answer, result.query, contexts)

        comp = composite(
            scores["faithfulness"], scores["relevance"], scores["context_precision"]
        )
        blocked, verdict = decide_result(comp, scores["hallucination"], source)

        # V3 L14 — score distributions + block rate feed the dashboard and
        # the hallucination-rate alert rule.
        EVAL_SCORE.labels(metric="faithfulness").observe(scores["faithfulness"])
        EVAL_SCORE.labels(metric="relevance").observe(scores["relevance"])
        EVAL_SCORE.labels(metric="context_precision").observe(
            scores["context_precision"]
        )
        QUERY_RESULTS_TOTAL.labels(result=verdict).inc()
        if blocked:
            HALLUCINATION_BLOCKS_TOTAL.inc()

        return EvalScores(
            faithfulness=round(scores["faithfulness"], 4),
            relevance=round(scores["relevance"], 4),
            context_precision=round(scores["context_precision"], 4),
            hallucination_blocked=blocked,
            result=verdict,
        )
