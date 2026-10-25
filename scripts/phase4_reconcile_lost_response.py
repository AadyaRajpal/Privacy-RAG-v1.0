#!/usr/bin/env python3
"""Reconcile a ledger entry whose ingest completed server-side but whose
API response was lost to a client timeout. Records the doc id from the DB,
verifies the content hash against the source file, and marks verified only
on full success.

Usage: python scripts/phase4_reconcile_lost_response.py "<needle>"
"""
import hashlib
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

sys.path.insert(0, str(Path(__file__).parent))
import phase4_ingest as p4  # noqa: E402


def main() -> int:
    needle = sys.argv[1]
    ledger = p4._load()
    keys = [k for k in ledger["files"] if needle in k]
    if len(keys) != 1:
        print(f"expected 1 match, found {len(keys)}")
        return 1
    e = ledger["files"][keys[0]]
    src = Path(e["source_path"])
    sha = hashlib.sha256(src.read_bytes()).hexdigest()

    detail_rows = p4._psql(
        "SELECT d.document_id, d.content_hash, count(c.chunk_id),"
        " count(c.embedding),"
        " count(*) FILTER (WHERE c.embedding IS NOT NULL"
        "   AND l2_norm(c.embedding::halfvec) = 0), d.user_id, d.project,"
        " d.file_path"
        " FROM documents d LEFT JOIN chunks c ON c.document_id = d.document_id"
        f" WHERE d.file_path = '{e['container_path'].replace(chr(39), chr(39)*2)}'"
        " GROUP BY d.document_id, d.content_hash, d.user_id, d.project,"
        " d.file_path;")
    if not detail_rows:
        print("no DB document row for this container path — not reconciling")
        return 1
    if len(detail_rows) > 1:
        print(f"{len(detail_rows)} document rows share this path — STOP")
        return 1
    (doc_id, dhash, chunks, nonnull, zero, uid, proj, fpath) = \
        detail_rows[0].split("|")
    problems = []
    if dhash != sha:
        problems.append("content_hash mismatch vs source")
    if int(chunks) <= 0:
        problems.append("zero chunk rows")
    if int(nonnull) != int(chunks):
        problems.append("null embeddings present")
    if int(zero):
        problems.append(f"{zero} zero-vectors")
    if uid != p4.USER_ID:
        problems.append("user mismatch")
    if proj != p4.PROJECT:
        problems.append("project mismatch")
    if fpath != e["container_path"]:
        problems.append("path mismatch")
    dup = p4._psql(
        "SELECT count(*) FROM documents WHERE project='research'"
        f" AND user_id='{p4.USER_ID}' AND content_hash='{sha}';")
    orph = p4._psql(
        "SELECT count(*) FROM chunks c LEFT JOIN documents x"
        " ON c.document_id = x.document_id WHERE x.document_id IS NULL;")
    if dup and dup[0] != "1":
        problems.append(f"docs with this hash: {dup[0]}")
    if orph and orph[0] != "0":
        problems.append(f"orphan chunks: {orph[0]}")

    print(f"doc={doc_id} chunks={chunks} nonnull={nonnull} zero={zero}")
    if problems:
        print("RECONCILE FAILED — ledger NOT updated:")
        for p in problems:
            print(f"  - {p}")
        return 1

    e["document_id"] = doc_id
    e["api_chunk_count"] = None  # response lost to client timeout
    e["db_chunk_count"] = int(chunks)
    e["embeddings_nonnull"] = int(nonnull)
    e["zero_vectors"] = int(zero)
    e["hash_match"] = True
    e["errors"] = []
    e["status"] = "verified"
    e["reason"] = ("db-verified after client timeout: server-side ingest"
                   f" completed (doc {doc_id}, {chunks} chunks, 0"
                   " zero-vectors); API response was lost to the client"
                   " timeout but DB proves success")
    p4._record(e, "reconcile-lost-response", True,
               f"doc {doc_id}, {chunks} chunks, 0 zero-vectors, all"
               " criteria pass vs DB", None)
    p4._save(ledger)
    print("ledger updated: failed -> verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
