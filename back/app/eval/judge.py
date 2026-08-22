"""Local LLM-as-judge for the quality gate (V3 L12).

One judge call scores the whole triple (faithfulness, relevance,
context precision) plus an explicit hallucination flag — three separate
calls would triple local inference latency for marginal accuracy on a
3B model.

Privacy contract: the judge runs through the L6 LLMRouter, whose
non-admin chain is local-Ollama-only. This module never constructs an
HTTP client of its own and never names a cloud provider. Without a
router the judge raises and :class:`app.eval.service.EvalService`
degrades to lexical scoring — scoring never leaves the box, it just
gets cheaper.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("app.eval.judge")

#: Per-field prompt budgets — keep the judge prompt inside small-model
#: context windows while preserving the sentences under scrutiny.
ANSWER_CHAR_LIMIT = 1200
QUERY_CHAR_LIMIT = 400
CONTEXT_CHAR_LIMIT = 600
MAX_JUDGED_CONTEXTS = 5

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial answer-quality judge for a retrieval-augmented "
    "Q&A system. Score strictly against the provided context. Respond "
    "ONLY with a JSON object — no prose, no code fences."
)


def build_judge_prompt(query: str, answer: str, contexts: list[str]) -> str:
    """Render the bounded judge prompt (query + contexts + answer)."""
    ctx_block = "\n\n".join(
        f"[{i + 1}] {ctx[:CONTEXT_CHAR_LIMIT]}"
        for i, ctx in enumerate(contexts[:MAX_JUDGED_CONTEXTS])
    )
    return (
        "Judge this RAG answer on three dimensions, each scored 0.0-1.0:\n"
        "  faithfulness      - every claim in the answer is supported by the context\n"
        "  relevance         - the answer addresses the question asked\n"
        "  context_precision - the context passages actually contain the answer\n"
        "Also set \"hallucination\": true when the answer invents facts absent "
        "from the context.\n"
        "Respond ONLY with: {\"faithfulness\": 0.0, \"relevance\": 0.0, "
        "\"context_precision\": 0.0, \"hallucination\": false}\n\n"
        f"Context passages:\n{ctx_block}\n\n"
        f"Question: {query[:QUERY_CHAR_LIMIT]}\n\n"
        f"Answer under review: {answer[:ANSWER_CHAR_LIMIT]}"
    )


class LLMJudge:
    """One-shot quality judge over the L6 router (local-first chain)."""

    def __init__(self, router=None) -> None:
        self.router = router

    async def judge(self, query: str, answer: str, contexts: list[str]) -> str:
        """Ask the judge model and return its raw text answer.

        Raises RuntimeError when no router is configured and propagates
        provider errors — :class:`app.eval.service.EvalService` owns the
        degradation policy (lexical fallback), the judge stays honest.
        """
        if self.router is None:
            raise RuntimeError("no LLM router configured for the eval judge")
        result = await self.router.generate(
            prompt=build_judge_prompt(query, answer, contexts),
            system=JUDGE_SYSTEM_PROMPT,
            options={"temperature": 0.0},
        )
        return result.text
