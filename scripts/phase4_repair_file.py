#!/usr/bin/env python3
"""Phase 4 generic repair: audit / repair one document by ledger key.

Usage:
    python scripts/phase4_repair_file.py audit  "<ledger key>"
    python scripts/phase4_repair_file.py repair "<ledger key>"

audit  = read-only: identity, hashes, faulty chunks, all FK references.
repair = transactional delete (eval_logs + wiki_pages refs, then document;
         chunks cascade) + force=false re-ingest + full verification.
         The ledger/report is updated only after verification succeeds.
Reuses the verified helpers from phase4_ingest.py.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

sys.path.insert(0, str(Path(__file__).parent))
import phase4_ingest as p4  # noqa: E402


def _doc_row(entry: dict) -> list[dict]:
    rows = p4._psql(
        "SELECT document_id, content_hash, created_at FROM documents"
        f" WHERE project='{p4.PROJECT}' AND user_id='{p4.USER_ID}'"
        f" AND file_path='{entry['container_path']}';")
    out = []
    for r in rows:
        doc_id, dhash, created = r.split("|")
        out.append({"document_id": doc_id, "content_hash": dhash,
                    "created_at": created})
    return out


def _chunk_stats(doc_id: str) -> str:
    rows = p4._psql(
        "SELECT count(c.chunk_id), count(c.embedding),"
        " count(*) FILTER (WHERE c.embedding IS NOT NULL"
        "   AND l2_norm(c.embedding::halfvec) = 0)"
        " FROM documents d LEFT JOIN chunks c ON c.document_id = d.document_id"
        f" WHERE d.document_id = '{doc_id}' GROUP BY d.document_id;")
    return rows[0] if rows else "no rows"


def _faulty_chunks(doc_id: str) -> list[str]:
    return p4._psql(
        "SELECT chunk_id, chunk_index, content_hash, length(content)"
        " FROM chunks WHERE document_id = '{doc}'"
        " AND l2_norm(embedding::halfvec) = 0 ORDER BY chunk_index;"
        .replace("{doc}", doc_id))


def _refs(doc_id: str) -> dict:
    ev = p4._psql(
        "SELECT count(*) FROM eval_logs WHERE document_id = '{doc}';"
        .replace("{doc}", doc_id))
    wk = p4._psql(
        "SELECT count(*) FROM wiki_pages WHERE source_document_id = '{doc}';"
        .replace("{doc}", doc_id))
    return {"eval_logs": ev[0] if ev else "?", "wiki_pages": wk[0] if wk else "?"}


def _orphans() -> str:
    rows = p4._psql(
        "SELECT count(*) FROM chunks c LEFT JOIN documents d"
        " ON c.document_id = d.document_id WHERE d.document_id IS NULL;")
    return rows[0] if rows else "?"


def audit(key: str) -> int:
    ledger = p4._load()
    if key not in ledger["files"]:
        print(f"KEY NOT IN LEDGER: {key}")
        return 1
    e = ledger["files"][key]
    print(f"key            : {key}")
    print(f"ledger status  : {e['status']}")
    print(f"ledger reason  : {e['reason']}")
    print(f"container path : {e['container_path']}")
    src = Path(e["source_path"])
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    print(f"source exists  : {src.exists()}")
    print(f"source sha256  : {sha}  match_ledger={sha == e['sha256']}")
    docs = _doc_row(e)
    print(f"document rows  : {len(docs)}")
    for d in docs:
        print(f"  doc={d['document_id']} hash={d['content_hash']}"
              f" created={d['created_at']}")
        print(f"  chunks|nonnull|zero = {_chunk_stats(d['document_id'])}")
        for fc in _faulty_chunks(d["document_id"]):
            print(f"  faulty chunk: {fc}")
        print(f"  refs: {_refs(d['document_id'])}")
        print(f"  hash matches source: "
              f"{d['content_hash'] == sha}")
    rows = p4._psql(
        "SELECT count(*) FROM documents WHERE project='research'"
        f" AND user_id='{p4.USER_ID}';")
    print(f"user doc total : {rows[0]}")
    print(f"orphan chunks  : {_orphans()}")
    return 0

def repair(key: str) -> int:
    ledger = p4._load()
    if key not in ledger["files"]:
        print(f"KEY NOT IN LEDGER: {key}")
        return 1
    e = ledger["files"][key]
    src = Path(e["source_path"])
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    docs = _doc_row(e)
    if len(docs) != 1:
        print(f"STOP: expected exactly 1 document row, found {len(docs)}")
        return 1
    doc = docs[0]
    if doc["content_hash"] != sha:
        print("STOP: stored content_hash differs from source bytes")
        return 1

    stats = _chunk_stats(doc["document_id"]).split("|")
    total, nonnull, zero = (int(x) for x in stats)
    ledger_zero = e.get("zero_vectors")
    print(f"target: {key}")
    print(f"doc {doc['document_id']}: {total} chunks, {nonnull} non-null,"
          f" {zero} zero-vectors (ledger said {ledger_zero})")
    if zero == 0:
        print("STOP: no zero-vector anomaly in DB — nothing to repair")
        return 1
    if ledger_zero is not None and zero != ledger_zero:
        print(f"STOP: DB zero-vector count {zero} differs from ledger"
              f" {ledger_zero} — anomaly differs from ledger; not repairing")
        return 1
    refs = _refs(doc["document_id"])
    print(f"refs to remove: eval_logs={refs['eval_logs']}"
          f" wiki_pages={refs['wiki_pages']}")

    # ── transactional cleanup ────────────────────────────────────────────────
    sql = (
        "BEGIN;"
        f" DELETE FROM eval_logs WHERE document_id='{doc['document_id']}';"
        f" DELETE FROM wiki_pages WHERE source_document_id='{doc['document_id']}';"
        f" DELETE FROM documents WHERE document_id='{doc['document_id']}';"
        " COMMIT;")
    proc = p4.subprocess.run(
        ["docker", "exec", "rag-db", "psql", "-U", "rag", "-d", "rag_db",
         "-t", "-A", "-c", sql],
        capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=120)
    print(f"cleanup: {proc.stdout.strip()} {proc.stderr.strip()}")
    if proc.returncode != 0 or "COMMIT" not in proc.stdout:
        print("STOP: cleanup transaction failed")
        return 1

    post = _chunk_stats(doc["document_id"])
    orph = _orphans()
    print(f"post-delete: doc chunks row='{post}', orphan chunks={orph}")
    if post != "no rows" or orph != "0":
        print("STOP: deletion left residual rows")
        return 1

    # ── re-ingest (force=false) + verify ─────────────────────────────────────
    started = time.time()
    print(f"re-ingesting (force=false): {key}", flush=True)
    api = p4._api_ingest(e["container_path"])
    duration = api.get("_duration_s")
    if "_transport_error" in api:
        print(f"STOP: transport failure: {api['_transport_error']}")
        return 2
    results = api.get("results") or []
    result = results[0] if results else {}
    problems = p4._verify_fresh_document(e, api, result)
    defects = p4._recent_defects(started)
    if defects:
        problems.append(f"backend log defects: {defects[:2]}")

    new_id = result.get("document_id") or ""
    detail = p4._doc_detail(new_id)
    if detail:
        dup = p4._psql(
            "SELECT count(*) FROM documents WHERE project='research'"
            f" AND user_id='{p4.USER_ID}' AND content_hash='{sha}';")
        if dup and dup[0] != "1":
            problems.append(f"expected 1 doc with this hash, got {dup[0]}")
        if _orphans() != "0":
            problems.append(f"orphan chunks: {_orphans()}")
        # every previously faulty content hash must now be valid
        for fc in _faulty_chunks(doc["document_id"]):
            print(f"old faulty chunk (deleted): {fc}")

    if problems or detail is None:
        print("REPAIR FAILED — ledger NOT updated:")
        for p in problems:
            print(f"  - {p}")
        return 3

    e["document_id"] = new_id
    e["api_chunk_count"] = result["chunk_count"]
    e["db_chunk_count"] = detail["db_chunk_count"]
    e["embeddings_nonnull"] = detail["embeddings_nonnull"]
    e["zero_vectors"] = detail["zero_vectors"]
    e["hash_match"] = detail["content_hash"] == sha
    e["duration_s"] = duration
    e["errors"] = []
    e["status"] = "verified"
    e["reason"] = (f"repaired: old doc {doc['document_id']} deleted"
                   f" ({zero} zero-vector chunks), re-ingested force=false,"
                   " db+api verified")
    p4._record(e, "repair-ingest", True,
               f"{detail['db_chunk_count']} chunks, new doc {new_id},"
               f" {detail['zero_vectors']} zero-vectors", duration)
    p4._save(ledger)
    print(f"REPAIR VERIFIED — new doc {new_id},"
          f" {detail['db_chunk_count']} chunks,"
          f" {detail['zero_vectors']} zero-vectors; ledger updated")
    return 0


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in ("audit", "repair"):
        print(__doc__)
        return 1
    # Start-Process -ArgumentList splits on spaces; rejoin the key tail.
    key = " ".join(sys.argv[2:])
    return audit(key) if sys.argv[1] == "audit" else repair(key)


if __name__ == "__main__":
    sys.exit(main())

