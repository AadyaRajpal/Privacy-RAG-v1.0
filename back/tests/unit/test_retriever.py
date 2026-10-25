"""Retrieval service unit tests — ACCT-05 (Task 7).

Covers query expansion, hybrid-search fan-out, reciprocal rank fusion
(normalisation + ordering), degradation on partial search failure and the
Citation mapping.
"""

from __future__ import annotations

import pytest

from app.database.repository import ChunkSearchResult
from app.query.retriever import INF_RANK, MAX_EXPANSION_VARIANTS, RetrievalService
from tests.fakes import USER_A, FakeEmbeddingService


class SearchRecordingRepo:
    """Records search calls; returns scripted rows per variant."""

    def __init__(
        self,
        rows_by_variant: dict[str, list[ChunkSearchResult]] | None = None,
        default_rows: list[ChunkSearchResult] | None = None,
        failing_variants: set[str] | None = None,
    ):
        self.rows_by_variant = rows_by_variant or {}
        self.default_rows = default_rows or []
        self.failing_variants = failing_variants or set()
        self.calls: list[dict] = []

    async def search_hybrid(
        self, query_embedding, query_text, user_id, project, top_k=10
    ):
        self.calls.append(
            {
                "query_text": query_text,
                "user_id": user_id,
                "project": project,
                "top_k": top_k,
                "embedding_dim": len(query_embedding),
            }
        )
        if query_text in self.failing_variants:
            raise RuntimeError("db outage")
        return self.rows_by_variant.get(
            query_text, self.default_rows
        )[:top_k]

    async def search_vector(
        self, query_embedding, user_id, project, top_k=10
    ):
        self.calls.append(
            {
                "query_text": None,
                "user_id": user_id,
                "project": project,
                "top_k": top_k,
                "embedding_dim": len(query_embedding),
            }
        )
        return self.default_rows[:top_k]

    async def search_keyword(
        self, query_text, user_id, project, top_k=10
    ):
        self.calls.append(
            {
                "query_text": query_text,
                "user_id": user_id,
                "project": project,
                "top_k": top_k,
                "embedding_dim": 0,
            }
        )
        if query_text in self.failing_variants:
            raise RuntimeError("db outage")
        return self.rows_by_variant.get(
            query_text, self.default_rows
        )[:top_k]


def make_row(chunk_id: str, ann_rank=None, bm25_rank=None, content="content") -> ChunkSearchResult:
    return ChunkSearchResult(
        chunk_id=chunk_id,
        document_id="doc-1",
        content=content,
        project="corpus",
        ann_rank=ann_rank,
        bm25_rank=bm25_rank,
        rrf_score=0.0,
    )


def service(repo) -> RetrievalService:
    return RetrievalService(repo, FakeEmbeddingService())


# ── Query expansion ──────────────────────────────────────────────────────────

def test_expand_query_keeps_primary_first_and_adds_bigrams():
    variants = service(SearchRecordingRepo()).expand_query(
        "What is HNSW indexing speed?"
    )
    assert variants[0] == "What is HNSW indexing speed?"
    # stop words ("what", "is") are excluded from bigrams
    assert "hnsw indexing" in variants
    assert all(v.strip() for v in variants)
    assert len(set(variants)) == len(variants)


def test_expand_query_caps_variants():
    variants = service(SearchRecordingRepo()).expand_query(
        "alpha beta gamma delta epsilon zeta"
    )
    assert len(variants) <= MAX_EXPANSION_VARIANTS


def test_expand_query_drops_pure_stopword_queries_to_primary():
    variants = service(SearchRecordingRepo()).expand_query("what is the why")
    assert variants == ["what is the why"]


# ── Reciprocal rank fusion ───────────────────────────────────────────────────

def test_apply_rrf_ranks_double_listed_chunk_first_and_normalises_to_one():
    svc = service(SearchRecordingRepo())
    list_one = [make_row("A", ann_rank=1, bm25_rank=1), make_row("B", ann_rank=2)]
    list_two = [make_row("A", ann_rank=3, bm25_rank=5), make_row("C", bm25_rank=2)]
    merged = svc._apply_rrf([list_one, list_two])

    assert merged[0].chunk_id == "A"
    assert merged[0].relevance_score == 1.0  # 2/(60+1) normalised
    assert merged[0].ann_rank == 1  # best rank wins across variants
    assert merged[0].bm25_rank == 1
    ids = [r.chunk_id for r in merged]
    assert set(ids) == {"A", "B", "C"}
    scores = [r.relevance_score for r in merged]
    assert scores == sorted(scores, reverse=True)


def test_apply_rrf_penalises_single_list_chunks_with_inf_rank():
    svc = service(SearchRecordingRepo())
    merged = svc._apply_rrf([[make_row("solo", ann_rank=1)]])
    only = merged[0]
    expected = (1.0 / 61 + 1.0 / (60 + INF_RANK)) / (2.0 / 61)
    assert only.relevance_score == pytest.approx(round(expected, 4))
    assert only.bm25_rank is None


def test_apply_rrf_empty_input_returns_empty():
    assert service(SearchRecordingRepo())._apply_rrf([]) == []


# ── Full retrieve pipeline ───────────────────────────────────────────────────

async def test_retrieve_fans_out_variants_with_single_embedding():
    repo = SearchRecordingRepo(
        default_rows=[make_row("A", ann_rank=1, bm25_rank=1)]
    )
    svc = service(repo)
    results = await svc.retrieve("HNSW indexing speed", USER_A, project="corpus", top_k=5)
    assert results
    assert results[0].chunk_id == "A"
    # one search per expansion variant, all with the same 768-dim vector
    assert len(repo.calls) >= 2
    assert all(c["embedding_dim"] == 768 for c in repo.calls)
    assert all(c["user_id"] == USER_A for c in repo.calls)
    assert all(c["project"] == "corpus" for c in repo.calls)


async def test_retrieve_applies_top_k_limit():
    rows = [make_row(f"chunk-{i}", ann_rank=i + 1, bm25_rank=i + 1) for i in range(8)]
    repo = SearchRecordingRepo(default_rows=rows)
    results = await service(repo).retrieve("query", USER_A, top_k=3)
    assert len(results) == 3


async def test_retrieve_degrades_failed_variant_to_empty():
    rows = [make_row("A", ann_rank=1, bm25_rank=1)]
    repo = SearchRecordingRepo(
        rows_by_variant={"hnsw indexing": rows},
        default_rows=rows,
        failing_variants={"What is HNSW indexing?"},
    )
    results = await service(repo).retrieve("What is HNSW indexing?", USER_A)
    assert results, "partial outage must still return hits from healthy variants"
    assert results[0].chunk_id == "A"


async def test_retrieve_embedding_failure_propagates():
    class BrokenEmbedder:
        async def embed(self, text):
            raise ConnectionError("ollama down")

    svc = RetrievalService(SearchRecordingRepo(), BrokenEmbedder())
    with pytest.raises(ConnectionError):
        await svc.retrieve("query", USER_A)


# ── Citation mapping ─────────────────────────────────────────────────────────

def test_to_citation_truncates_snippet_to_200_chars():
    from app.query.retriever import RetrievedChunk

    chunk = RetrievedChunk(
        chunk_id="c1",
        document_id="d1",
        content="x" * 500,
        project="corpus",
        relevance_score=0.77,
    )
    citation = RetrievalService.to_citation(chunk)
    assert len(citation.text_snippet) == 200
    assert citation.chunk_id == "c1"
    assert citation.relevance_score == 0.77
    assert citation.wiki_page_id == ""


# ── Retrieval ablation (benchmark E7 — Phase 3) ──────────────────────────────

async def test_retrieve_vector_mode_orders_by_ann_and_drops_keyword_only():
    rows = [
        make_row("kw-only", bm25_rank=1),
        make_row("A", ann_rank=2, bm25_rank=3),
        make_row("B", ann_rank=1),
    ]
    repo = SearchRecordingRepo(default_rows=rows)
    results = await service(repo).retrieve("alpha", USER_A, top_k=3, mode="vector")

    assert [r.chunk_id for r in results] == ["B", "A"]  # ANN order; kw-only dropped
    assert results[0].relevance_score == 1.0  # rank-1 single-list normalised
    assert results[0].ann_rank == 1
    assert results[0].bm25_rank is None


async def test_retrieve_keyword_mode_orders_by_bm25_and_drops_vector_only():
    rows = [
        make_row("vec-only", ann_rank=1),
        make_row("A", ann_rank=3, bm25_rank=2),
        make_row("B", ann_rank=2, bm25_rank=1),
    ]
    repo = SearchRecordingRepo(default_rows=rows)
    results = await service(repo).retrieve("alpha", USER_A, top_k=3, mode="keyword")

    assert [r.chunk_id for r in results] == ["B", "A"]  # BM25 order; vec-only dropped
    assert results[0].relevance_score == 1.0
    assert results[0].bm25_rank == 1
    assert results[0].ann_rank is None


async def test_retrieve_default_mode_matches_hybrid():
    """Production behaviour is unchanged: no mode arg == mode='hybrid'."""
    rows = [make_row("A", ann_rank=1, bm25_rank=1), make_row("C", bm25_rank=2)]
    repo = SearchRecordingRepo(default_rows=rows)
    default = await service(repo).retrieve("alpha", USER_A, top_k=3)
    hybrid = await service(repo).retrieve("alpha", USER_A, top_k=3, mode="hybrid")
    assert [r.chunk_id for r in default] == [r.chunk_id for r in hybrid]
    assert [r.relevance_score for r in default] == [
        r.relevance_score for r in hybrid
    ]


async def test_retrieve_hybrid_rerank_mode_unavailable():
    with pytest.raises(ValueError, match="hybrid_rerank.*unavailable"):
        await service(SearchRecordingRepo()).retrieve(
            "alpha", USER_A, mode="hybrid_rerank"
        )


async def test_retrieve_unknown_mode_raises():
    with pytest.raises(ValueError, match="unknown retrieval mode"):
        await service(SearchRecordingRepo()).retrieve("alpha", USER_A, mode="bogus")


async def test_retrieve_populates_stage_timings():
    timings: dict[str, float] = {}
    repo = SearchRecordingRepo(default_rows=[make_row("A", ann_rank=1, bm25_rank=1)])
    await service(repo).retrieve("alpha", USER_A, top_k=3, timings=timings)
    for key in ("expand_ms", "embed_ms", "search_ms", "rank_ms"):
        assert key in timings
        assert timings[key] >= 0.0
