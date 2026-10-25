SELECT count(*) FILTER (WHERE vector_norm(embedding) = 0) AS zero_norm,
       count(*) FILTER (WHERE embedding IS NULL) AS null_emb,
       count(*) FILTER (WHERE embedding = ('[' || repeat('0,', 767) || '0]')::vector) AS literal_zero,
       count(*) AS total
FROM chunks;

-- What do zero-vector chunks look like?
SELECT chunk_id, document_id, user_id, project, length(content) AS clen, embedding::text LIKE '[0,0,0%' AS looks_zero
FROM chunks WHERE vector_norm(embedding) = 0 LIMIT 5;

-- Does the join keep zero vectors?
SELECT count(*) FROM chunks c
JOIN documents d ON d.document_id = c.document_id AND d.user_id = c.user_id AND d.project = c.project
WHERE vector_norm(c.embedding) = 0;
