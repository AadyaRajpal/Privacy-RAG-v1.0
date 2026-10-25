#!/usr/bin/env python3
"""One-off repair runner: re-ingest the single file whose document
a6799ab4 was deleted (zero-vector chunk), force=false, verify, and update
the ledger only on full success. No other ingestion runs concurrently.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import phase4_ingest as p4  # noqa: E402

KEY = ("AI/A comprehensive survey of federated transfer learning "
       "challenges, methods and applicationspdf.pdf")
OLD_CHUNK_HASH = "ea06d7acc7d4d2e781b08118e9f62b3f1d75d7c8fa59a15b2f32333922594ac2"


def main() -> int:
    started = time.time()
    ledger = p4._load()
    entry = ledger["files"][KEY]
    assert entry["status"] == "failed", f"unexpected status {entry['status']}"

    print(f"re-ingesting (force=false): {KEY}", flush=True)
    api = p4._api_ingest(entry["container_path"])
    duration = api.get("_duration_s")
    print(f"API: {json.dumps(api)[:800]}", flush=True)

    if "_transport_error" in api:
        print(f"TRANSPORT FAILURE: {api['_transport_error']}")
        return 2

    results = api.get("results") or []
    result = results[0] if results else {}
    problems = p4._verify_fresh_document(entry, api, result)
    defects = p4._recent_defects(started)
    if defects:
        problems.append(f"backend log defects: {defects[:2]}")

    detail = p4._doc_detail(result.get("document_id") or "")
    if detail:
        print(f"DB: {json.dumps(detail)}", flush=True)
        # the previously faulty content must now carry a valid embedding
        rows = p4._psql(
            "SELECT chunk_index, l2_norm(embedding::halfvec) FROM chunks"
            f" WHERE document_id='{result['document_id']}'"
            f" AND content_hash='{OLD_CHUNK_HASH}';")
        print(f"previously-faulty chunk rows (index,norm): {rows}", flush=True)
        if not rows or any(float(r.split('|')[1]) <= 0 for r in rows):
            problems.append("previously faulty chunk still zero-vector")

    # global integrity: no duplicates, no orphans
    dup = p4._psql(
        "SELECT count(*) FROM documents WHERE project='research'"
        f" AND user_id='{p4.USER_ID}' AND content_hash='{entry['sha256']}';")
    orph = p4._psql(
        "SELECT count(*) FROM chunks c LEFT JOIN documents d"
        " ON c.document_id=d.document_id WHERE d.document_id IS NULL;")
    print(f"docs-with-same-hash={dup[0]} orphan-chunks={orph[0]}", flush=True)
    if dup[0] != "1":
        problems.append(f"expected exactly 1 doc with this hash, got {dup[0]}")
    if orph[0] != "0":
        problems.append(f"orphan chunks present: {orph[0]}")

    if problems:
        print("REPAIR FAILED — ledger NOT updated:")
        for p in problems:
            print(f"  - {p}")
        return 3

    # success — update ledger + history
    entry["document_id"] = result["document_id"]
    entry["api_chunk_count"] = result["chunk_count"]
    entry["db_chunk_count"] = detail["db_chunk_count"]
    entry["embeddings_nonnull"] = detail["embeddings_nonnull"]
    entry["zero_vectors"] = detail["zero_vectors"]
    entry["hash_match"] = detail["content_hash"] == entry["sha256"]
    entry["duration_s"] = duration
    entry["errors"] = []
    entry["status"] = "verified"
    entry["reason"] = ("repaired: old doc a6799ab4 deleted (1 zero-vector "
                       "chunk), re-ingested force=false, db+api verified")
    p4._record(entry, "repair-ingest", True,
               f"{detail['db_chunk_count']} chunks, new doc "
               f"{result['document_id']}, 0 zero-vectors", duration)
    p4._save(ledger)
    print("REPAIR VERIFIED — ledger updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
