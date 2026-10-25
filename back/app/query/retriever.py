"""Hybrid retrieval with RRF re-ranking and query expansion — ACCT-05 (VS-3).

Query-time retrieval pipeline for the Privacy-Optimised RAG System:

1. **Query expansion** — deterministic keyword variants (content-word
   2-grams) are derived from the user's question to widen tsvector recall.
   No extra embedding call is issued: every variant reuses the primary
   query embedding, so expansion costs only concurrent DB round-trips
   (TTFT budget: p50 <= 800ms).

2. **Hybrid search** — every variant is executed through
   :meth:`app.database.repository.Repository.search_hybrid`, the single
   round-trip pgvector HNSW cosine ANN + tsvector keyword CTE owned by
   ACCT-01. This module issues no raw SQL and never modifies the
   repository (ACCT-01 ownership boundary).

3. **Reciprocal Rank Fusion** — the per-variant rank lists are merged
   client-side (best rank wins per chunk) and fused with the standard
   RRF formula ``1/(k + ann_rank) + 1/(k + bm25_rank)`` (k = 60). Chunks
   missing from one list are penalised with ``INF_RANK = 1000``. The
   fused score is normalised to 0-1 against the theoretical maximum
   ``2/(k + 1)`` so it can be exposed as ``Citation.relevance_score``.

Privacy (NFR): the only external dependency is the local Ollama
:class:`app.ingestion.pipeline.EmbeddingService` — zero external AI calls.

TODO(integration:ACCT-04): EmbeddingService is imported from the ingestion
    package (VS-2). Do not modify it; construct or inject an instance.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass

from pydantic import BaseModel

from ..database.repository import ChunkSearchResult, Repository
from ..ingestion.pipeline import EmbeddingService

logger = logging.getLogger("app.query.retriever")

try:  # Machine-readable contract (PM-owned) is the source of truth.
    from shared.contracts.shared_schemas import Citation  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover — fallback until shared package is on sys.path
    class Citation(BaseModel):  # type: ignore[no-redef]
        chunk_id: str
        wiki_page_id: str
        wiki_page_title: str
        text_snippet: str
        relevance_score: float


@dataclass
class RetrievedChunk:
    """One re-ranked hybrid-search hit — Citation-ready.

    ``wiki_page_id`` / ``wiki_page_title`` are empty until wiki linkage
    ships; the contract tolerates empty strings and the citation snippet
    still references the real chunk row.
    """

    chunk_id: str
    document_id: str
    content: str
    project: str
    wiki_page_id: str = ""
    wiki_page_title: str = ""
    relevance_score: float = 0.0  # normalised RRF, 0-1
    vector_score: float = 0.0     # cosine similarity of the query embedding
    ann_rank: int | None = None
    bm25_rank: int | None = None


#: Standard RRF constant (Cormack et al.) — must match the server-side
#: fusion in ``Repository.search_hybrid`` so orderings stay comparable.
RRF_K = 60
#: Rank substituted when a chunk is absent from one of the two lists.
INF_RANK = 1000
#: Retrieval modes (benchmark E7 ablation). The default "hybrid" is the
#: production behaviour. "hybrid_rerank" is intentionally NOT supported:
#: V1.0 ships no reranker component beyond RRF (requesting it raises).
RETRIEVAL_MODES = ("hybrid", "vector", "keyword")
#: Over-fetch per variant before client-side fusion (top-5 after re-rank).
CANDIDATE_K = 20
#: Cap on query-expansion variants (1 = primary only, no extra round-trips).
MAX_EXPANSION_VARIANTS = 3
#: Snippet length fixed by the Citation contract.
_SNIPPET_CHARS = 200

#: Minimal English stopword list for expansion tokenisation — deliberately
#: small; ``plainto_tsquery`` applies the real stemming/stopword config.
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "did",
        "do", "does", "for", "from", "had", "has", "have", "how", "i",
        "if", "in", "into", "is", "it", "its", "me", "my", "of", "on",
        "or", "our", "she", "so", "than", "that", "the", "their", "them",
        "then", "there", "these", "they", "this", "to", "was", "we",
        "were", "what", "when", "where", "which", "who", "why", "will",
        "with", "would", "you", "your",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-]+")


class RetrievalService:
    """Hybrid retrieval + query expansion + RRF re-ranking.

    Construct per request (cheap — the heavy resources are the injected
    ``Repository`` session and the shared ``EmbeddingService`` client).
    """

    def __init__(self, repo: Repository, embedding_svc: EmbeddingService) -> None:
        self.repo = repo
        self.embedding = embedding_svc

    async def retrieve(
        self,
        query: str,
        user_id: str,
        project: str | None = None,
        top_k: int = 5,
        mode: str = "hybrid",
        timings: dict[str, float] | None = None,
    ) -> list[RetrievedChunk]:
        """Full retrieval pipeline: expand -> embed -> hybrid search ->
        merge best ranks -> RRF -> top_k results.

        ``mode`` (benchmark E7 ablation) defaults to ``"hybrid"`` — the
        production behaviour. ``"vector"`` / ``"keyword"`` order chunks by
        a single signal (see :meth:`_apply_single_list`);
        ``"hybrid_rerank"`` raises because no reranker exists in V1.0.

        ``timings`` (optional dict, benchmark E2) is filled with per-stage
        milliseconds: ``expand_ms``, ``embed_ms``, ``search_ms``,
        ``rank_ms``.

        A failed embedding raises through to the caller (QueryAgent turns
        it into a structured SSE error); individual variant searches that
        fail degrade to empty result sets so a partial DB outage still
        returns keyword- or vector-only hits.
        """
        if mode not in RETRIEVAL_MODES:
            if mode == "hybrid_rerank":
                raise ValueError(
                    "retrieval mode 'hybrid_rerank' is unavailable: V1.0 "
                    "ships no reranker component beyond RRF"
                )
            raise ValueError(
                f"unknown retrieval mode {mode!r}; expected one of {RETRIEVAL_MODES}"
            )

        t0 = time.perf_counter()
        variants = self.expand_query(query)
        t1 = time.perf_counter()
        query_vec: list[float] = []

        if mode != "keyword":
            query_vec = await self.embedding.embed(query)
        
        t2 = time.perf_counter()

        per_variant = await self._search_variants(variants, query_vec, user_id, project, mode)
        t3 = time.perf_counter()
        if mode == "hybrid":
            merged = self._apply_rrf(per_variant)
        else:
            merged = self._apply_single_list(per_variant, mode=mode)
        t4 = time.perf_counter()

        if timings is not None:
            timings.update(
                {
                    "expand_ms": round((t1 - t0) * 1000, 3),
                    "embed_ms": round((t2 - t1) * 1000, 3),
                    "search_ms": round((t3 - t2) * 1000, 3),
                    "rank_ms": round((t4 - t3) * 1000, 3),
                }
            )
        return merged[:top_k]

    # ── Query expansion ──────────────────────────────────────────────────────

    def expand_query(self, query: str) -> list[str]:
        """Deterministic expansion: primary query first, then contiguous
        content-word 2-grams. Vector recall is anchored on the primary
        query (single embedding call); the variants only widen the
        keyword side. Duplicates and empty variants are dropped."""
        primary = query.strip()
        variants: list[str] = [primary]

        tokens = [
            t.lower()
            for t in _TOKEN_RE.findall(primary)
            if t.lower() not in _STOPWORDS
        ]
        for first, second in zip(tokens, tokens[1:], strict=False):
            phrase = f"{first} {second}"
            if phrase not in variants:
                variants.append(phrase)

        return variants[:MAX_EXPANSION_VARIANTS]

    # ── Hybrid search fan-out ────────────────────────────────────────────────

    async def _search_variants(
        self,
        variants: list[str],
        query_vec: list[float],
        user_id: str,
        project: str | None,
        mode: str,
    ) -> list[list[ChunkSearchResult]]:
        """Run the requested retrieval mode for every query variant."""

        results: list[list[ChunkSearchResult]] = []

        for variant in variants:
            try:
                if mode == "vector":
                    rows = await self.repo.search_vector(
                        query_embedding=query_vec,
                        user_id=user_id,
                        project=project,
                        top_k=20,
                    )

                elif mode == "keyword":
                    rows = await self.repo.search_keyword(
                        query_text=variant,
                        user_id=user_id,
                        project=project,
                        top_k=20,
                    )

                else:
                    rows = await self.repo.search_hybrid(
                        query_embedding=query_vec,
                        query_text=variant,
                        user_id=user_id,
                        project=project,
                        top_k=20,
                    )

                results.append(rows)

            except Exception:
                results.append([])

        return results
    

    # ── Reciprocal Rank Fusion ───────────────────────────────────────────────

    def _apply_rrf(
        self, rank_lists: list[list[ChunkSearchResult]]
    ) -> list[RetrievedChunk]:
        """Merge all variant rank lists (best rank wins per chunk) and fuse
        the two orderings with RRF. Chunks present in both the vector and
        keyword lists score highest; single-list chunks are penalised with
        ``INF_RANK``. Output is sorted by normalised RRF descending with a
        deterministic chunk_id tiebreak."""
        best_ann: dict[str, int] = {}
        best_bm25: dict[str, int] = {}
        best_sim: dict[str, float] = {}
        rows: dict[str, ChunkSearchResult] = {}

        for ranked in rank_lists:
            for row in ranked:
                rows.setdefault(row.chunk_id, row)
                if row.ann_rank is not None:
                    prev = best_ann.get(row.chunk_id)
                    if prev is None or row.ann_rank < prev:
                        best_ann[row.chunk_id] = row.ann_rank
                if row.bm25_rank is not None:
                    prev = best_bm25.get(row.chunk_id)
                    if prev is None or row.bm25_rank < prev:
                        best_bm25[row.chunk_id] = row.bm25_rank
                if row.vector_score > best_sim.get(row.chunk_id, 0.0):
                    best_sim[row.chunk_id] = row.vector_score

        # Max possible fused score: rank 1 in both lists -> 2 / (k + 1).
        max_rrf = 2.0 / (RRF_K + 1)

        results: list[RetrievedChunk] = []
        for chunk_id, row in rows.items():
            ann_r = best_ann.get(chunk_id)
            bm25_r = best_bm25.get(chunk_id)
            rrf = 1.0 / (RRF_K + (ann_r if ann_r is not None else INF_RANK))
            rrf += 1.0 / (RRF_K + (bm25_r if bm25_r is not None else INF_RANK))
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=row.document_id,
                    content=row.content,
                    project=row.project,
                    wiki_page_id="",
                    wiki_page_title="",
                    relevance_score=round(min(rrf / max_rrf, 1.0), 4),
                    vector_score=best_sim.get(chunk_id, 0.0),
                    ann_rank=ann_r,
                    bm25_rank=bm25_r,
                )
            )

        results.sort(key=lambda r: (-r.relevance_score, r.chunk_id))
        return results

    def _apply_single_list(
        self, rank_lists: list[list[ChunkSearchResult]], mode: str
    ) -> list[RetrievedChunk]:
        """Ablation ranking (benchmark E7): order chunks by ONE signal only.

        ``vector``  -> best ANN rank wins; chunks absent from the ANN list
                       (keyword-only hits) are dropped.
        ``keyword`` -> best BM25 rank wins; chunks absent from the BM25
                       list (vector-only hits) are dropped.

        Mirrors the best-rank-wins merge of :meth:`_apply_rrf` but fuses a
        single list, so ``relevance_score`` is the single-list RRF
        ``1/(k + rank)`` normalised against its own maximum ``1/(k + 1)``.

        Benchmark caveat: both server-side signals still execute in the
        same SQL round-trip — ablation changes *which ranking is used*,
        not what the database computes. Per-mode latency therefore reflects
        fusion/post-processing, not the cost of the skipped signal.
        """
        best_rank: dict[str, int] = {}
        best_sim: dict[str, float] = {}
        rows: dict[str, ChunkSearchResult] = {}

        for ranked in rank_lists:
            for row in ranked:
                rank = row.ann_rank if mode == "vector" else row.bm25_rank
                if rank is None:
                    continue  # did not rank on the ablated signal
                rows.setdefault(row.chunk_id, row)
                prev = best_rank.get(row.chunk_id)
                if prev is None or rank < prev:
                    best_rank[row.chunk_id] = rank
                if row.vector_score > best_sim.get(row.chunk_id, 0.0):
                    best_sim[row.chunk_id] = row.vector_score

        max_rrf = 1.0 / (RRF_K + 1)

        results: list[RetrievedChunk] = []
        for chunk_id, row in rows.items():
            rank = best_rank[chunk_id]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    document_id=row.document_id,
                    content=row.content,
                    project=row.project,
                    wiki_page_id="",
                    wiki_page_title="",
                    relevance_score=round(
                        min((1.0 / (RRF_K + rank)) / max_rrf, 1.0), 4
                    ),
                    vector_score=best_sim.get(chunk_id, 0.0),
                    ann_rank=rank if mode == "vector" else None,
                    bm25_rank=rank if mode == "keyword" else None,
                )
            )

        results.sort(key=lambda r: (-r.relevance_score, r.chunk_id))
        return results

    # ── Citation mapping ─────────────────────────────────────────────────────

    @staticmethod
    def to_citation(chunk: RetrievedChunk) -> Citation:
        """Map a retrieved chunk to the contract Citation (200-char snippet)."""
        return Citation(
            chunk_id=chunk.chunk_id,
            wiki_page_id=chunk.wiki_page_id,
            wiki_page_title=chunk.wiki_page_title,
            text_snippet=chunk.content[:_SNIPPET_CHARS],
            relevance_score=chunk.relevance_score,
        )
