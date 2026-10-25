"""Silver-label relevance labels and ranking metrics for benchmark E7.

IMPORTANT - provenance of these metrics
---------------------------------------
The metrics exported here are AUTOMATED SILVER-LABEL retrieval metrics
derived from lexical overlap between authored reference answers and
retrieved chunk content. They are not human-annotated gold relevance
labels.

They exist because:

* the 150 manifest questions carry authored reference answers
  (``answer``) written against the papers, not tool-verified against the
  ingested chunks;
* persisted chunks carry NO PDF page/section metadata, so the authored
  ``evidence_section`` strings cannot be resolved to chunk-level gold
  labels.

Method (``answer_overlap_silver_label``)
----------------------------------------
A candidate-pool chunk is labelled relevant when its content shares
with the authored reference answer BOTH:

* at least ``min_overlap_tokens`` shared content tokens, AND
* at least ``min_answer_coverage`` of the reference answer's content
tokens.

Both thresholds are configurable and recorded in every result record.
When the pool contains NO positive label the metrics are UNDEFINED and
returned as ``None`` (recorded as ``labels_available: false``); they are
never converted to zero.

Metric semantics (computed only when a positive label exists)
-------------------------------------------------------------
* ``answer_overlap_hit_rate_at_k`` - 1.0 if any silver-relevant chunk
  appears in the top-k ranking, else 0.0.
* ``answer_overlap_recall_at_k`` - silver-relevant chunks in top-k /
  silver-relevant chunks in the labelled candidate pool (pool-relative,
  NOT corpus-relative recall).
* ``answer_overlap_mrr_at_k`` - reciprocal rank (1-based) of the first
  silver-relevant chunk within the top-k, else 0.0.
"""

from __future__ import annotations

import re

#: Label method identifier recorded in every result record.
LABEL_METHOD = "answer_overlap_silver_label"

#: Default labelling thresholds (overridable via config
#: retrieval.labeling.*). Recorded with every label stats dict.
DEFAULT_MIN_ANSWER_COVERAGE = 0.15
DEFAULT_MIN_OVERLAP_TOKENS = 5

_TOKEN_RE = re.compile(r"[a-z0-9]+")

#: Tiny stopword set mirroring the lexical fallback in app.eval.metrics.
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


def content_tokens(text: str | None) -> set[str]:
    """Lowercased content tokens (stopwords removed) of a text."""
    return {
        token
        for token in _TOKEN_RE.findall((text or "").lower())
        if token not in _STOPWORDS
    }


def derive_relevance_labels(
    reference_answer: str | None,
    chunk_contents: dict[str, str],
    *,
    min_answer_coverage: float = DEFAULT_MIN_ANSWER_COVERAGE,
    min_overlap_tokens: int = DEFAULT_MIN_OVERLAP_TOKENS,
) -> tuple[dict[str, bool], dict]:
    """Derive silver relevance labels from answer/chunk lexical overlap.

    Returns ``(labels, stats)`` where ``labels`` maps every candidate-pool
    chunk id to a bool and ``stats`` records the method, thresholds and
    per-chunk overlap so every label is auditable. ``stats["available"]``
    is True only when at least one chunk passed BOTH thresholds.

    This is an automatic proxy - never presented as human gold labels.
    """
    answer_tokens = content_tokens(reference_answer)
    stats: dict = {
        "method": LABEL_METHOD,
        "available": False,
        "min_answer_coverage": min_answer_coverage,
        "min_overlap_tokens": min_overlap_tokens,
        "reference_answer_tokens": len(answer_tokens),
        "pool_size": len(chunk_contents),
        "positive_count": 0,
        "per_chunk_overlap": {},
        "reason": None,
    }
    labels: dict[str, bool] = {}

    if not answer_tokens:
        reason = "no_reference_answer" if not reference_answer else "empty_reference_answer"
        stats["reason"] = reason
        return {chunk_id: False for chunk_id in chunk_contents}, stats

    positives = 0
    for chunk_id, content in chunk_contents.items():
        chunk_tokens = content_tokens(content)
        shared = answer_tokens & chunk_tokens
        coverage = len(shared) / len(answer_tokens)
        relevant = (
            len(shared) >= min_overlap_tokens and coverage >= min_answer_coverage
        )
        labels[chunk_id] = relevant
        stats["per_chunk_overlap"][chunk_id] = {
            "shared_tokens": len(shared),
            "coverage": round(coverage, 4),
        }
        if relevant:
            positives += 1

    stats["positive_count"] = positives
    if positives == 0:
        stats["reason"] = "no_positive_overlap"
    else:
        stats["available"] = True
    return labels, stats


def _positives(labels: dict[str, bool]) -> set[str]:
    return {chunk_id for chunk_id, flag in labels.items() if flag}


def answer_overlap_hit_rate_at_k(
    ranked_chunk_ids: list[str], labels: dict[str, bool], k: int
) -> float | None:
    """Silver-label Hit Rate@K; ``None`` when no positive label exists."""
    positives = _positives(labels)
    if not positives:
        return None
    return 1.0 if any(cid in positives for cid in ranked_chunk_ids[:k]) else 0.0


def answer_overlap_recall_at_k(
    ranked_chunk_ids: list[str], labels: dict[str, bool], k: int
) -> float | None:
    """Silver-label pool-relative Recall@K; ``None`` without positives.

    Denominator = silver-relevant chunks in the labelled candidate pool
    (not the corpus). Numerator = silver-relevant chunks in top-k.
    """
    positives = _positives(labels)
    if not positives:
        return None
    hits = sum(1 for cid in ranked_chunk_ids[:k] if cid in positives)
    return hits / len(positives)


def answer_overlap_mrr_at_k(
    ranked_chunk_ids: list[str], labels: dict[str, bool], k: int
) -> float | None:
    """Silver-label MRR@K; ``None`` when no positive label exists.

    0.0 here is a real measurement (labels exist, none ranked in top-k) -
    an UNAVAILABLE metric is always ``None``, never 0.0.
    """
    positives = _positives(labels)
    if not positives:
        return None
    for rank, chunk_id in enumerate(ranked_chunk_ids[:k], start=1):
        if chunk_id in positives:
            return 1.0 / rank
    return 0.0


def answer_overlap_metrics(
    ranked_chunk_ids: list[str], labels: dict[str, bool], k: int
) -> dict:
    """All three silver-label metrics for one ranking.

    ``labels_available`` mirrors whether the metrics are defined; when
    False every metric is ``None`` (never zero).
    """
    available = bool(_positives(labels))
    return {
        "k": k,
        "labels_available": available,
        "answer_overlap_hit_rate_at_k": answer_overlap_hit_rate_at_k(
            ranked_chunk_ids, labels, k
        ),
        "answer_overlap_recall_at_k": answer_overlap_recall_at_k(
            ranked_chunk_ids, labels, k
        ),
        "answer_overlap_mrr_at_k": answer_overlap_mrr_at_k(
            ranked_chunk_ids, labels, k
        ),
    }