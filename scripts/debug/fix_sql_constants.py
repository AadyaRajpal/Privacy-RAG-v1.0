from pathlib import Path

p = Path("back/app/database/repository.py")
text = p.read_text(encoding="utf-8")

marker = "#: Hybrid search: pgvector ANN cosine + tsvector keyword, fused with RRF.\n"

if "_VECTOR_SEARCH_SQL = text(" in text or "_KEYWORD_SEARCH_SQL = text(" in text:
    raise SystemExit("Vector/keyword SQL constants already exist; no change made.")

insert = '''#: Vector-only search: pgvector ANN cosine similarity.
_VECTOR_SEARCH_SQL = text(
    """
    SELECT
        chunk_id,
        document_id,
        content,
        project,
        1 - (embedding <=> CAST(:query_embedding AS vector)) AS vector_score,
        ROW_NUMBER() OVER (
            ORDER BY embedding <=> CAST(:query_embedding AS vector)
        ) AS ann_rank
    FROM chunks
    WHERE user_id = :user_id
      AND (CAST(:project AS text) IS NULL OR project = :project)
      AND embedding IS NOT NULL
    ORDER BY embedding <=> CAST(:query_embedding AS vector)
    LIMIT :top_k
    """
)

#: Keyword-only search: PostgreSQL tsvector ranking.
_KEYWORD_SEARCH_SQL = text(
    """
    SELECT
        chunk_id,
        document_id,
        content,
        project,
        ts_rank_cd(
            tsv,
            plainto_tsquery('english', :query_text)
        ) AS bm25_score,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(
                tsv,
                plainto_tsquery('english', :query_text)
            ) DESC
        ) AS bm25_rank
    FROM chunks
    WHERE user_id = :user_id
      AND (CAST(:project AS text) IS NULL OR project = :project)
      AND tsv @@ plainto_tsquery('english', :query_text)
    ORDER BY ts_rank_cd(
        tsv,
        plainto_tsquery('english', :query_text)
    ) DESC
    LIMIT :top_k
)

'''

if marker not in text:
    raise SystemExit("Hybrid SQL marker not found; no change made.")

text = text.replace(marker, insert + marker, 1)
p.write_text(text, encoding="utf-8")
print("Added module-level vector and keyword SQL constants.")
