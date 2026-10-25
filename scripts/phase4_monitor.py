#!/usr/bin/env python3
"""Phase 4 progress monitor: batch log tail + DB/health snapshot."""
import subprocess
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

LOG = Path("phase4") / (sys.argv[1] if len(sys.argv) > 1 else "batch11.log")
print(f"=== {LOG} (last 500 chars) ===")
try:
    print(LOG.read_text(encoding="utf-8")[-500:])
except OSError as exc:
    print(f"cannot read log: {exc}")


def psql(sql: str) -> str:
    r = subprocess.run(
        ["docker", "exec", "rag-db", "psql", "-U", "rag", "-d", "rag_db",
         "-t", "-A", "-c", sql],
        capture_output=True, encoding="utf-8", errors="replace", timeout=60)
    return r.stdout.strip() or r.stderr.strip()[:200]


print("=== DB ===")
print("genetics doc rows:",
      psql("SELECT count(*) FROM documents WHERE file_path LIKE"
           " '/app/data/corpus/Bio/A Dictionary of Genetics%';"))
print("user doc total:",
      psql("SELECT count(*) FROM documents WHERE project='research'"
           " AND user_id='d26955fd-7ae0-5c15-b457-fa83a9bc7af2';"))
print("zero-vector chunks (user):",
      psql("SELECT count(*) FROM chunks WHERE user_id="
           "'d26955fd-7ae0-5c15-b457-fa83a9bc7af2' AND embedding IS NOT NULL"
           " AND l2_norm(embedding::halfvec) = 0;"))
out = subprocess.run(["docker", "logs", "rag-backend", "--since", "2m"],
                     capture_output=True, encoding="utf-8",
                     errors="replace").stdout
emb = [l for l in out.splitlines() if "api/embeddings" in l]
err = [l for l in out.splitlines() if "embed_failed" in l]
print(f"=== backend (last 2m): embed_calls={len(emb)} embed_failed={len(err)}")
