"""Deterministic scoring helpers for the quality gate (V3 L12).

Two scoring paths feed :class:`app.eval.service.EvalService`:

1. **LLM judge** — a local model scores the triple in one call and the
   answer is parsed here (:func:`parse_judge_scores`).
2. **Lexical fallback** — when no judge is available the gate still runs
   on cheap token-overlap proxies (:func:`lexical_scores`) so answers are
   never shipped unscored.

Both paths converge on :func:`composite` + :func:`decide_result`, which
implement the hallucination guard. Initial production policy (calibrate
against real judge outputs before re-enabling composite-based blocking):

* ``source="judge"``: an explicit ``hallucination: true`` verdict BLOCKS
  the answer; the composite score only separates warn from pass.
* ``source="lexical"``: token-overlap proxies are quality signals ONLY —
  they can produce warn/pass but never block and never assert that they
  detected hallucination.
"""

from __future__ import annotations

import json
import re

#: Reserved for calibrated composite-based blocking (post golden-set
#: measurement). NOT used by :func:`decide_result` in the initial policy.
BLOCK_THRESHOLD = 0.7
#: Composite below this = result "warn".
WARN_THRESHOLD = 0.8

#: Composite weighting — groundedness matters most for a RAG system.
WEIGHTS = {"faithfulness": 0.4, "relevance": 0.35, "context_precision": 0.25}

_TOKEN_RE = re.compile(r"[a-z0-9]+")

#: Tiny stopword set for the lexical proxies (mirrors the retriever's).
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do",
        "does", "for", "from", "has", "have", "how", "i", "if", "in",
        "into", "is", "it", "its", "me", "my", "of", "on", "or", "our",
        "so", "than", "that", "the", "their", "them", "then", "there",
        "these", "they", "this", "to", "was", "we", "were", "what",
        "when", "where", "which", "who", "why", "will", "with", "would",
        "you", "your",
    }
)


def clamp01(value) -> float:
    """Clamp any judge output into the valid 0-1 score range."""
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def composite(faithfulness: float, relevance: float, context_precision: float) -> float:
    """Weighted single number the hallucination guard compares against."""
    return (
        WEIGHTS["faithfulness"] * faithfulness
        + WEIGHTS["relevance"] * relevance
        + WEIGHTS["context_precision"] * context_precision
    )


def decide_result(
    composite_score: float,
    hallucination: bool | None,
    source: str = "judge",
) -> tuple[bool, str]:
    """Map composite + judge flag onto (hallucination_blocked, result).

    Initial production policy: BLOCK only on the judge's explicit
    ``hallucination: true`` flag. The composite NEVER blocks — it only
    separates warn from pass — so a weak lexical/composite score can never
    take a normal answer away from the user. ``source="lexical"`` can never
    block at all (the fallback must not claim it detected hallucination).
    The blocked flag and the ``block`` verdict always travel together so
    downstream consumers cannot disagree.
    """
    if source == "judge" and hallucination is True:
        return True, "block"
    if composite_score < WARN_THRESHOLD:
        return False, "warn"
    return False, "pass"


def _first_json_object(text: str) -> dict | None:
    """Locate and decode the first JSON object in a judge's answer.

    Small models wrap the object in prose and often keep writing after it
    (even with more braces); ``raw_decode`` parses exactly one object and
    ignores everything after it instead of a greedy ``{.*}`` span.
    """
    start = text.find("{")
    if start == -1:
        return None
    try:
        parsed, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _as_bool(value, default: bool = False) -> bool:
    """Strict boolean coercion for the judge's hallucination field.

    Never trust Python truthiness: ``bool("false")`` is True but must be
    read as False. Unknown/garbage values fall back to ``default`` (False)
    so a weird model output can never manufacture a hallucination claim.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no", ""):
            return False
    return default


def parse_judge_scores(text: str) -> dict | None:
    """Defensively extract the judge's JSON verdict from its raw answer.

    Accept the first decodable JSON object (prose/code fences tolerated),
    require the three score keys, clamp everything and coerce the
    hallucination flag safely. Returns None when the answer is unparseable
    so the caller can fall back to lexical scoring.
    """
    if not text:
        return None
    parsed = _first_json_object(text)
    if parsed is None:
        return None
    required = ("faithfulness", "relevance", "context_precision")
    if not all(key in parsed for key in required):
        return None
    return {
        "faithfulness": clamp01(parsed["faithfulness"]),
        "relevance": clamp01(parsed["relevance"]),
        "context_precision": clamp01(parsed["context_precision"]),
        "hallucination": _as_bool(parsed.get("hallucination", False)),
    }


def _tokens(text: str) -> set[str]:
    """Content tokens of a text — lowercased, stopwords removed."""
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def lexical_scores(answer: str, query: str, contexts: list[str]) -> dict:
    """Deterministic token-overlap proxies — the judge-less fallback.

    Coarse by design: faithfulness = how much of the answer's vocabulary
    is grounded in the context, relevance = query/answer overlap,
    context_precision = how much of the context pool touches the query.
    These are quality signals ONLY: ``hallucination`` is always None
    because a token-overlap proxy cannot assert that it detected
    hallucination (an answer that rephrases the context would be a false
    positive). Low scores can at most produce ``warn``.
    """
    answer_toks = _tokens(answer)
    query_toks = _tokens(query)
    context_toks = set()
    for ctx in contexts:
        context_toks |= _tokens(ctx)

    def _overlap(numerator: set[str], denominator: set[str]) -> float:
        if not numerator or not denominator:
            return 0.0
        return len(numerator & denominator) / len(numerator)

    faithfulness = _overlap(answer_toks, context_toks)
    relevance = _overlap(query_toks, answer_toks) if query_toks else 0.0
    context_precision = _overlap(query_toks, context_toks) if query_toks else 0.0
    return {
        "faithfulness": round(faithfulness, 4),
        "relevance": round(relevance, 4),
        "context_precision": round(context_precision, 4),
        "hallucination": None,  # quality signal only — never a hallucination claim
    }
