#!/usr/bin/env python3
"""Phase 4 - controlled bulk ingestion ledger + batch runner.

Persistent, resumable per-file ledger for the 285 corpus PDFs
(AI/Bio/planetary x 95) under project ``research`` / user
``research@privacy-rag.local``.

Commands:
  reconcile          refresh ledger from source files + PostgreSQL
  batch <N>          ingest next N pending files sequentially, verify each,
                     persist after each file; halt on any stop condition
  status             print ledger summary
  report <csv-path>  write a per-file CSV report
  reject-oversized   mark pending source PDFs larger than 15 MB as
                     rejected (exceeds_configured_source_size_limit)

A file is marked ``verified`` only when DB evidence passes: document row
exists (exact container path, correct user/project), content_hash matches
SHA-256 of the source bytes, chunk rows > 0, all embeddings non-null with
positive L2 norm, and (when known) the API chunk count agrees.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# Windows consoles default to cp1252, which cannot encode some corpus
# filenames (e.g. the U+1F916 robot emoji). Make all output UTF-8-safe.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(r"c:\Users\AADYA\Desktop\Privacy RAG v1.0")
LEDGER_DIR = ROOT / "phase4"
LEDGER_PATH = LEDGER_DIR / "ledger.json"

COLLECTIONS = ("AI", "Bio", "planetary")
CORPUS_HOST = ROOT / "data" / "corpus"
CONTAINER_BASE = "/app/data/corpus"

BASE_URL = "http://localhost:8000"
USER_EMAIL = "research@privacy-rag.local"
USER_ID = "d26955fd-7ae0-5c15-b457-fa83a9bc7af2"
PROJECT = "research"

# API-confirmed chunk counts from the Phase 3 smoke tests and the
# Phase 4 baseline benchmark (evidence).
KNOWN_API_COUNTS = {
    "AI/Survey on Detection of LLMs-Generated Content.pdf": 78,
    "Bio/Adamson - Food in Medieval Times (Greenwood, 2004).pdf": 675,
    "planetary/110-Application of Space-Based Orientation Observation in "
    "Orbit Determination of BeiDou Satellites.pdf": 49,
    # Phase 4 baseline benchmark (bench_baseline_c2_2026-10-15);
    # API chunk_count=765 recorded in integrity_gate.txt.
    "planetary/Ralph Pudritz et al (eds.) - Planetary Systems and "
    "Origins Life.pdf": 765,
}

MAX_RETRIES = 2
# Oversize policy: source PDFs above this actual byte size are marked
# ``rejected`` with reason ``exceeds_configured_source_size_limit`` and
# are excluded from normal ingestion batches; files at or below the
# limit remain eligible subject to all other checks.
MAX_SOURCE_PDF_BYTES = 15 * 1024 * 1024
RATE_LIMIT_GAP_S = 15  # stay well under 5 ingest requests/minute/user
INGEST_TIMEOUT_S = 7200  # huge books (10MB+ dictionaries) can embed >30min;
# urllib's timeout bounds each blocking socket op, and the response only
# arrives after the full embed — so this must cover the worst-case book.


# ── helpers ──────────────────────────────────────────────────────────────────


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _psql(sql: str) -> list[str]:
    proc = subprocess.run(
        ["docker", "exec", "rag-db", "psql", "-U", "rag", "-d", "rag_db",
         "-t", "-A", "-F", "|", "-c", sql],
        capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"psql failed: {proc.stderr.strip()[:300]}")
    return [ln for ln in proc.stdout.splitlines() if ln.strip()]


def _db_snapshot() -> dict[str, list[dict]]:
    """All documents for our user+project, keyed by container file_path."""
    rows = _psql(
        "SELECT d.file_path, d.document_id, d.content_hash, count(c.chunk_id),"
        " count(c.embedding),"
        " count(*) FILTER (WHERE c.embedding IS NOT NULL"
        "   AND l2_norm(c.embedding::halfvec) = 0)"
        " FROM documents d LEFT JOIN chunks c ON c.document_id = d.document_id"
        f" WHERE d.project = '{PROJECT}' AND d.user_id = '{USER_ID}'"
        " GROUP BY d.file_path, d.document_id, d.content_hash;"
    )
    snap: dict[str, list[dict]] = {}
    for row in rows:
        parts = row.split("|")
        if len(parts) != 6:
            continue
        path, doc_id, dhash, chunks, nonnull, zero = parts
        snap.setdefault(path, []).append({
            "document_id": doc_id,
            "content_hash": dhash,
            "db_chunk_count": int(chunks),
            "embeddings_nonnull": int(nonnull),
            "zero_vectors": int(zero),
        })
    return snap


def _doc_detail(document_id: str) -> dict | None:
    rows = _psql(
        "SELECT d.file_path, d.user_id, d.project, d.content_hash,"
        " count(c.chunk_id), count(c.embedding),"
        " count(*) FILTER (WHERE c.embedding IS NOT NULL"
        "   AND l2_norm(c.embedding::halfvec) = 0)"
        " FROM documents d LEFT JOIN chunks c ON c.document_id = d.document_id"
        f" WHERE d.document_id = '{document_id}'"
        " GROUP BY d.file_path, d.user_id, d.project, d.content_hash;"
    )
    if not rows:
        return None
    parts = rows[0].split("|")
    if len(parts) != 7:
        return None
    return {
        "file_path": parts[0], "user_id": parts[1], "project": parts[2],
        "content_hash": parts[3], "db_chunk_count": int(parts[4]),
        "embeddings_nonnull": int(parts[5]), "zero_vectors": int(parts[6]),
    }


def _recent_defects(since_epoch: float) -> list[str]:
    """Scan backend logs since ``since_epoch`` for stop-condition signals."""
    secs = max(1, int(time.time() - since_epoch))
    proc = subprocess.run(
        ["docker", "logs", "rag-backend", "--since", f"{secs}s"],
        capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=60,
    )
    text = (proc.stdout or "") + (proc.stderr or "")
    hits = []
    for marker in ("embed_failed", "CharacterNotInRepertoire",
                   "ForeignKeyViolation", "zero-vector"):
        for line in text.splitlines():
            if marker in line:
                hits.append(line.strip()[:300])
                break
    return hits


# ── ledger ───────────────────────────────────────────────────────────────────


def _load() -> dict:
    if LEDGER_PATH.exists():
        return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    return {
        "created": _now(), "updated": None,
        "user_email": USER_EMAIL, "user_id": USER_ID, "project": PROJECT,
        "files": {},
    }


def _save(ledger: dict) -> None:
    LEDGER_DIR.mkdir(exist_ok=True)
    ledger["updated"] = _now()
    tmp = LEDGER_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ledger, indent=1, sort_keys=True),
                   encoding="utf-8")
    tmp.replace(LEDGER_PATH)


def _entry(ledger: dict, key: str, source: Path) -> dict:
    files = ledger["files"]
    if key not in files:
        files[key] = {
            "collection": source.parent.name,
            "filename": source.name,
            "source_path": str(source),
            "container_path": f"{CONTAINER_BASE}/{source.parent.name}/{source.name}",
            "sha256": None, "size": None, "mtime": None,
            "status": "pending", "reason": "",
            "document_id": "", "api_chunk_count": None,
            "db_chunk_count": None, "embeddings_nonnull": None,
            "zero_vectors": None, "hash_match": None,
            "duration_s": None, "errors": [],
            "retries": 0, "history": [],
        }
    return files[key]


def _print_summary(ledger: dict, orphans: list[str] | None = None) -> int:
    counts: dict[str, int] = {}
    for e in ledger["files"].values():
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    print(f"ledger files: {len(ledger['files'])}")
    for status in ("verified", "pending", "failed", "unresolved",
                   "skipped_pending_retry", "rejected"):
        print(f"  {status:11s}: {counts.get(status, 0)}")
    if orphans:
        print(f"  DB rows without a matching source file: {len(orphans)}")
        for p in orphans:
            print(f"    {p}")
    for k, e in sorted(ledger["files"].items()):
        if e["status"] == "unresolved":
            print(f"  UNRESOLVED {k}: {e['reason']}")
    return 0


# ── reconcile ────────────────────────────────────────────────────────────────


def cmd_reconcile(_args) -> int:
    ledger = _load()
    snap = _db_snapshot()
    matched: set[str] = set()

    for coll in COLLECTIONS:
        for source in sorted((CORPUS_HOST / coll).glob("*.pdf")):
            key = f"{coll}/{source.name}"
            entry = _entry(ledger, key, source)
            stat = source.stat()

            # (re)hash only when the file changed since the last reconcile
            if (entry["sha256"] is None or entry["size"] != stat.st_size
                    or entry["mtime"] != int(stat.st_mtime)):
                entry["sha256"] = _sha256(source)
                entry["size"] = stat.st_size
                entry["mtime"] = int(stat.st_mtime)

            rows = snap.get(entry["container_path"], [])
            if not rows:
                if entry["status"] in ("skipped_pending_retry", "rejected"):
                    continue  # authorized skip: preserve status/history/reason
                if entry["status"] != "failed":
                    entry["status"] = "pending"
                    entry["reason"] = "no database document row"
                continue

            matched.add(entry["container_path"])
            if len(rows) > 1:
                entry["status"] = "unresolved"
                entry["reason"] = f"{len(rows)} document rows share this path"
                continue

            row = rows[0]
            entry["document_id"] = row["document_id"]
            entry["db_chunk_count"] = row["db_chunk_count"]
            entry["embeddings_nonnull"] = row["embeddings_nonnull"]
            entry["zero_vectors"] = row["zero_vectors"]
            entry["hash_match"] = row["content_hash"] == entry["sha256"]
            entry["api_chunk_count"] = KNOWN_API_COUNTS.get(key)

            problems = []
            if not entry["hash_match"]:
                problems.append("content_hash mismatch vs source bytes")
            if row["db_chunk_count"] <= 0:
                problems.append("zero chunk rows")
            if row["embeddings_nonnull"] != row["db_chunk_count"]:
                problems.append(
                    f"{row['db_chunk_count'] - row['embeddings_nonnull']}"
                    " null embeddings")
            if row["zero_vectors"]:
                problems.append(f"{row['zero_vectors']} zero-vector embeddings")
            if (entry["api_chunk_count"] is not None
                    and entry["api_chunk_count"] != row["db_chunk_count"]):
                problems.append(
                    f"API chunks {entry['api_chunk_count']} != "
                    f"DB chunks {row['db_chunk_count']}")

            if problems:
                entry["status"] = "unresolved"
                entry["reason"] = "; ".join(problems)
            else:
                evidence = ("db+api verified"
                            if entry["api_chunk_count"] is not None
                            else "db-verified (no API record this session)")
                if entry["status"] != "verified":
                    entry["history"].append({
                        "ts": _now(), "action": "reconcile", "ok": True,
                        "detail": evidence, "duration_s": None,
                    })
                entry["status"] = "verified"
                entry["reason"] = evidence

    orphans = [p for p in snap if p not in matched]
    _save(ledger)
    return _print_summary(ledger, orphans)


# ── batch ────────────────────────────────────────────────────────────────────


def _api_ingest(container_path: str) -> dict:
    body = json.dumps({
        "project": PROJECT, "paths": [container_path], "force": False,
        "strict_embeddings": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/api/v1/ingest", data=body, method="POST",
        headers={"Content-Type": "application/json", "X-Dev-User": USER_EMAIL},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=INGEST_TIMEOUT_S) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return {"_transport_error": f"HTTP {exc.code}: "
                f"{exc.read().decode('utf-8', 'replace')[:500]}",
                "_duration_s": round(time.time() - t0, 1)}
    except Exception as exc:  # timeout / connection reset
        return {"_transport_error": f"{type(exc).__name__}: {exc}",
                "_duration_s": round(time.time() - t0, 1)}
    payload["_duration_s"] = round(time.time() - t0, 1)
    return payload


def _verify_fresh_document(entry: dict, api: dict, result: dict) -> list[str]:
    """Post-ingest checks for one file; returns problem strings (empty = ok)."""
    problems: list[str] = []
    if api.get("errors"):
        problems.append(f"per-file API errors: {api['errors']}")
    if result.get("deduplicated"):
        problems.append("unexpected deduplicated=true for a pending file")
    doc_id = result.get("document_id") or ""
    chunks = int(result.get("chunk_count") or 0)
    if not doc_id:
        problems.append("empty document_id")
    if chunks <= 0:
        problems.append(f"non-positive chunk_count: {chunks}")
    if problems:
        return problems

    detail = _doc_detail(doc_id)
    if detail is None:
        problems.append("document row not found after ingest")
        return problems
    if detail["file_path"] != entry["container_path"]:
        problems.append(f"path mismatch: {detail['file_path']}")
    if detail["user_id"] != USER_ID:
        problems.append(f"user mismatch: {detail['user_id']}")
    if detail["project"] != PROJECT:
        problems.append(f"project mismatch: {detail['project']}")
    if detail["content_hash"] != entry["sha256"]:
        problems.append("content_hash mismatch vs source bytes")
    if detail["db_chunk_count"] != chunks:
        problems.append(
            f"API chunks {chunks} != DB chunks {detail['db_chunk_count']}")
    if detail["embeddings_nonnull"] != detail["db_chunk_count"]:
        problems.append(
            f"{detail['db_chunk_count'] - detail['embeddings_nonnull']}"
            " null embeddings")
    if detail["zero_vectors"]:
        problems.append(f"{detail['zero_vectors']} zero-vector embeddings")
    return problems


def _record(entry: dict, action: str, ok: bool, detail: str,
            duration_s: float | None) -> None:
    entry["history"].append({
        "ts": _now(), "action": action, "ok": ok,
        "detail": str(detail)[:500], "duration_s": duration_s,
    })


def cmd_batch(args) -> int:
    ledger = _load()
    oversized = _reject_oversized(ledger)
    if oversized:
        _save(ledger)
        print(f"policy: rejected {len(oversized)} oversized pending file(s)")
    wanted = args.size
    candidates = [
        (k, e) for k, e in sorted(ledger["files"].items())
        if e["status"] == "pending"
        or (args.include_failed and e["status"] == "failed"
            and e["retries"] < MAX_RETRIES)
    ]
    if not candidates:
        print("no pending files — run reconcile first or check the ledger")
        return 0
    batch = candidates[:wanted]
    print(f"batch of {len(batch)} file(s):")
    for k, _ in batch:
        print(f"  {k}")

    batch_start = time.time()
    for idx, (key, entry) in enumerate(batch, 1):
        print(f"\n[{idx}/{len(batch)}] {key} ...", flush=True)
        api = _api_ingest(entry["container_path"])
        duration = api.get("_duration_s")

        if "_transport_error" in api:
            entry["retries"] += 1
            entry["status"] = "failed"
            entry["reason"] = f"transport error: {api['_transport_error']}"
            entry["errors"] = [api["_transport_error"]]
            _record(entry, "ingest", False, api["_transport_error"], duration)
            _save(ledger)
            print(f"STOP: transport failure: {api['_transport_error']}")
            return 2

        results = api.get("results") or []
        result = results[0] if results else {}
        entry["duration_s"] = duration
        entry["api_chunk_count"] = result.get("chunk_count")
        entry["document_id"] = result.get("document_id") or entry["document_id"]
        entry["errors"] = api.get("errors") or []

        problems = _verify_fresh_document(entry, api, result)
        defects = _recent_defects(batch_start)
        if defects:
            problems.append(f"backend log defects: {defects[:2]}")

        if problems:
            entry["retries"] += 1
            entry["status"] = "failed"
            entry["reason"] = "; ".join(problems)
            _record(entry, "ingest", False, entry["reason"], duration)
            _save(ledger)
            print(f"STOP: {'; '.join(problems)}")
            return 3

        detail = _doc_detail(entry["document_id"])
        entry["status"] = "verified"
        entry["reason"] = "db+api verified"
        entry["db_chunk_count"] = detail["db_chunk_count"]
        entry["embeddings_nonnull"] = detail["embeddings_nonnull"]
        entry["zero_vectors"] = detail["zero_vectors"]
        entry["hash_match"] = detail["content_hash"] == entry["sha256"]
        _record(entry, "ingest", True,
                f"{detail['db_chunk_count']} chunks, "
                f"doc {entry['document_id']}, 0 zero-vectors", duration)
        _save(ledger)
        print(f"  OK doc={entry['document_id']} "
              f"chunks={detail['db_chunk_count']} ({duration}s)")

        if idx < len(batch):
            time.sleep(RATE_LIMIT_GAP_S)

    print("\nbatch complete — running full reconcile ...")
    return cmd_reconcile(args)


# ── status / report ──────────────────────────────────────────────────────────


def _reject_oversized(ledger: dict) -> list[str]:
    """Mark pending source PDFs above the size limit as ``rejected``.

    Only entries currently ``pending`` are touched: verified, unresolved,
    skipped and already-rejected files keep their status, reason and
    history. Rejected files stay in the source corpus and retain their
    path, SHA-256 hash, size and history in the ledger.
    """
    rejected: list[str] = []
    for key, entry in sorted(ledger["files"].items()):
        if entry["status"] != "pending":
            continue
        source = Path(entry["source_path"])
        size = source.stat().st_size if source.exists() else entry["size"]
        if size is None or size <= MAX_SOURCE_PDF_BYTES:
            continue
        entry["status"] = "rejected"
        entry["reason"] = "exceeds_configured_source_size_limit"
        _record(entry, "reject-oversized", True,
                f"{size} bytes exceeds {MAX_SOURCE_PDF_BYTES} byte limit",
                None)
        rejected.append(key)
    return rejected


def cmd_reject_oversized(_args) -> int:
    ledger = _load()
    rejected = _reject_oversized(ledger)
    if rejected:
        _save(ledger)
    print(f"newly rejected (>{MAX_SOURCE_PDF_BYTES} bytes): "
          f"{len(rejected)}")
    for key in rejected:
        print(f"  {key}")
    counts: dict[str, int] = {}
    for entry in ledger["files"].values():
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    print(f"rejected total: {counts.get('rejected', 0)} "
          f"of {len(ledger['files'])} files")
    return 0


def cmd_status(_args) -> int:
    return _print_summary(_load())


def cmd_report(args) -> int:
    ledger = _load()
    out = Path(args.path)
    with out.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow([
            "collection", "filename", "status", "document_id",
            "api_chunk_count", "db_chunk_count", "embeddings_nonnull",
            "zero_vectors", "hash_match", "duration_s", "retries",
            "errors", "reason", "history",
        ])
        for key in sorted(ledger["files"]):
            e = ledger["files"][key]
            w.writerow([
                e["collection"], e["filename"], e["status"], e["document_id"],
                e["api_chunk_count"], e["db_chunk_count"],
                e["embeddings_nonnull"], e["zero_vectors"], e["hash_match"],
                e["duration_s"], e["retries"],
                " | ".join(e["errors"]), e["reason"],
                " || ".join(
                    f"{h['ts']} {h['action']} "
                    f"{'ok' if h['ok'] else 'FAIL'} {h['detail']}"
                    for h in e["history"]),
            ])
    print(f"wrote {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("reconcile")
    b = sub.add_parser("batch")
    b.add_argument("size", type=int)
    b.add_argument("--include-failed", action="store_true")
    sub.add_parser("status")
    sub.add_parser("reject-oversized")
    r = sub.add_parser("report")
    r.add_argument("path")
    args = ap.parse_args()
    if args.cmd == "reconcile":
        return cmd_reconcile(args)
    if args.cmd == "batch":
        return cmd_batch(args)
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "reject-oversized":
        return cmd_reject_oversized(args)
    return cmd_report(args)


if __name__ == "__main__":
    sys.exit(main())
