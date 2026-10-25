"""Single-file, explicit-path strict retry for one ledger entry.

Reuses phase4_ingest helpers verbatim (no duplicated ingest/verify logic).
Submits exactly ONE container path with project=research, force=False,
strict_embeddings=True. Does NOT read the general pending queue, does NOT
delete any database rows, does NOT run a batch. Ledger is updated only
after the normal integrity verification passes; on transport timeout the
entry stays unverified (server may still commit) and is NOT auto-retried.
"""

import sys
import time
from pathlib import Path

SCRIPTS_DIR = r"c:\Users\AADYA\Desktop\Privacy RAG v1.0\scripts"
sys.path.insert(0, SCRIPTS_DIR)

import phase4_ingest as p4  # noqa: E402

KEY = "Bio/Biological Psychiatry [2 Vols] - H. D_haenen, et al., (Wiley, 2002) WW.pdf"


def main() -> int:
    ledger = p4._load()
    if KEY not in ledger["files"]:
        print(f"FATAL: ledger key not found: {KEY!r}")
        return 1
    entry = ledger["files"][KEY]

    # 1) Verify source bytes match the ledger hash BEFORE touching the API.
    src_sha = p4._sha256(Path(entry["source_path"]))
    if src_sha != entry["sha256"]:
        print(f"FATAL: source sha {src_sha} != ledger {entry['sha256']} — aborting")
        return 1

    # 2) Single-file strict ingest (force=False), identical to cmd_batch.
    api = p4._api_ingest(entry["container_path"])
    duration = api.get("_duration_s")
    batch_start = time.time()

    if "_transport_error" in api:  # timeout/reset — DO NOT auto-retry
        entry["retries"] += 1
        entry["status"] = "failed"
        entry["reason"] = f"transport error: {api['_transport_error']}"
        entry["errors"] = [api["_transport_error"]]
        p4._record(entry, "ingest", False, api["_transport_error"], duration)
        p4._save(ledger)
        print(f"STOP: transport failure: {api['_transport_error']}")
        return 2

    results = api.get("results") or []
    result = results[0] if results else {}
    entry["duration_s"] = duration
    entry["api_chunk_count"] = result.get("chunk_count")
    entry["document_id"] = result.get("document_id") or entry["document_id"]
    entry["errors"] = api.get("errors") or []

    problems = p4._verify_fresh_document(entry, api, result)
    defects = p4._recent_defects(batch_start)
    if defects:
        problems.append(f"backend log defects: {defects[:2]}")

    if problems:  # verification failed — keep unverified
        entry["retries"] += 1
        entry["status"] = "failed"
        entry["reason"] = "; ".join(problems)
        p4._record(entry, "ingest", False, entry["reason"], duration)
        p4._save(ledger)
        print(f"STOP: {'; '.join(problems)}")
        return 3

    detail = p4._doc_detail(entry["document_id"])  # verified only after checks pass
    entry["status"] = "verified"
    entry["reason"] = "db+api verified"
    entry["db_chunk_count"] = detail["db_chunk_count"]
    entry["embeddings_nonnull"] = detail["embeddings_nonnull"]
    entry["zero_vectors"] = detail["zero_vectors"]
    entry["hash_match"] = detail["content_hash"] == entry["sha256"]
    p4._record(
        entry, "ingest", True,
        f"{detail['db_chunk_count']} chunks, doc {entry['document_id']}, "
        f"0 zero-vectors", duration)
    p4._save(ledger)
    print(f"  OK doc={entry['document_id']} "
          f"chunks={detail['db_chunk_count']} ({duration}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
