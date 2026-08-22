"""Deterministic scoring helpers for the quality gate (V3 L12).

Two scoring paths feed :class:`app.eval.service.EvalService`:

1. **LLM judge** — a local model scores the triple in one call and the
   answer is parsed here (:func:`parse_judge_scores`).
2. **Lexical fallback** — when no judge is available the gate still runs
   on cheap token-overlap proxies (:func:`lexical_scores`) so answers are
   never shipped unscored.

Both paths converge on :func:`composite` + :func:`decide_result`, which
implement the hallucination guard: composite below :data:`BLOCK_THRESHOLD`
(or an explicit hallucination flag) blocks the answer.
"""

from __future__ import annotations

import json
import re

#: Composite below this = hallucination guard trips (result "block").
BLOCK_THRESHOLD = 0.7
#: Composite below this (but >= block) = result "warn".
WARN_THRESHOLD = 0.8

#: Composite weighting — groundedness matters most for a RAG system.
WEIGHTS = {"faithfulness": 0.4, "relevance": 0.35, "context_precision": 0.25}

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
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


def decide_result(composite_score: float, hallucination: bool) -> tuple[bool, str]:
    """Map composite + judge flag onto (hallucination_blocked, result).

    ``block`` when the guard trips; ``warn`` for borderline composites;
    ``pass`` otherwise. The blocked flag and the ``block`` verdict always
    travel together so downstream consumers cannot disagree.
    """
    blocked = hallucination or composite_score < BLOCK_THRESHOLD
    if blocked:
        return True, "block"
    if composite_score < WARN_THRESHOLD:
        return False, "warn"
    return False, "pass"


def parse_judge_scores(text: str) -> dict | None:
    """Defensively extract the judge's JSON verdict from its raw answer.

    Small local models wrap JSON in prose or code fences; accept the first
    object-looking span, require the three score keys, clamp everything.
    Returns None when the answer is unparseable so the caller can fall
    back to lexical scoring.
    """
    if not text:
        return None
    match = _JSON_OBJECT_RE.search(text)
    if match is None:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    required = ("faithfulness", "relevance", "context_precision")
    if not all(key in parsed for key in required):
        return None
    return {
        "faithfulness": clamp01(parsed["faithfulness"]),
        "relevance": clamp01(parsed["relevance"]),
        "context_precision": clamp01(parsed["context_precision"]),
        "hallucination": bool(parsed.get("hallucination", False)),
    }


def _tokens(text: str) -> set[str]:
    """Content tokens of a text — lowercased, stopwords removed."""
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def lexical_scores(answer: str, query: str, contexts: list[str]) -> dict:
    """Deterministic token-overlap proxies — the judge-less fallback.

    Coarse by design: faithfulness = how much of the answer's vocabulary
    is grounded in the context, relevance = query/answer overlap,
    context_precision = how much of the context pool touches the query.
    The guard thresholds were chosen so these proxies fail safe (an
    ungrounded answer cannot reach ``pass``).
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
        "hallucination": False,  # proxy cannot assert intent; composite guards
    }
