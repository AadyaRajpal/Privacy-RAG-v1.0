#!/usr/bin/env python3
"""Verify a document by path substring (UTF-8-safe), print full stats."""
import subprocess
import sys

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

USER_ID = "d26955fd-7ae0-5c15-b457-fa83a9bc7af2"
needle = sys.argv[1]


def psql(sql: str) -> str:
    r = subprocess.run(
        ["docker", "exec", "rag-db", "psql", "-U", "rag", "-d", "rag_db",
         "-t", "-A", "-F", "|", "-c", sql],
        capture_output=True, encoding="utf-8", errors="replace", timeout=60)
    return (r.stdout.strip() or "ERR:" + r.stderr.strip()[:200])


like = needle.replace("'", "''")
rows = psql(
    "SELECT d.document_id, d.content_hash, d.created_at, count(c.chunk_id),"
    " count(c.embedding),"
    " count(*) FILTER (WHERE c.embedding IS NOT NULL"
    "   AND l2_norm(c.embedding::halfvec) = 0), d.user_id, d.project,"
    " d.file_path"
    " FROM documents d LEFT JOIN chunks c ON c.document_id = d.document_id"
    f" WHERE d.file_path LIKE '%{like}%'"
    " GROUP BY d.document_id, d.content_hash, d.created_at, d.user_id,"
    " d.project, d.file_path;")
print("document_id | content_hash | created | chunks | nonnull | zero |"
      " user | project | path")
print(rows)
dup = psql(
    "SELECT count(*) FROM documents WHERE project='research'"
    f" AND user_id='{USER_ID}' AND content_hash IN"
    f" (SELECT content_hash FROM documents WHERE file_path LIKE '%{like}%');")
orph = psql(
    "SELECT count(*) FROM chunks c LEFT JOIN documents x"
    " ON c.document_id = x.document_id WHERE x.document_id IS NULL;")
print(f"docs_with_this_hash={dup} orphan_chunks={orph}")
