#!/usr/bin/env python3
"""Phase 4 - append-only skip/rejection/deferral log.

Every skip, rejection, deferral or gate-block is recorded in
``phase4/skipped_files.csv`` so nothing falls through the cracks
overnight. The CSV is append-only with (run_id, ledger_key, event_type)
deduplication.

Columns:
  ts_utc, run_id, ledger_key, source_path, container_path, size_bytes,
  sha256_prefix, event_type, detail

Event types:
  rejected_oversized | skipped_pending_retry | unresolved_present |
  ram_gate_block | transport_failure | verification_failure |
  deadline_stop | health_stop | no_pending_noop

Usage:
  python scripts/phase4_skipped_log.py log --run-id R --key K --event-type E --detail D
  python scripts/phase4_skipped_log.py backfill --run-id backfill-ledger-2026-10-15 [--dry-run]
  python scripts/phase4_skipped_log.py sync-rejected --run-id R   (ledger rejected/skipped/unresolved -> csv)
  python scripts/phase4_skipped_log.py --dry-run log ...          (print only, no write)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(r"c:\Users\AADYA\Desktop\Privacy RAG v1.0")
LEDGER_PATH = ROOT / "phase4" / "ledger.json"
CSV_PATH = ROOT / "phase4" / "skipped_files.csv"

HEADER = ["ts_utc", "run_id", "ledger_key", "source_path", "container_path",
          "size_bytes", "sha256_prefix", "event_type", "detail"]


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _load_csv_keys(path: Path) -> set[tuple[str, str, str]]:
    seen: set[tuple[str, str, str]] = set()
    if not path.exists():
        return seen
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            try:
                seen.add((row["run_id"], row["ledger_key"], row["event_type"]))
            except KeyError:
                continue
    return seen


def append_row(run_id: str, ledger_key: str, source_path: str,
               container_path: str, size, sha_prefix: str,
               event_type: str, detail: str, dry_run: bool = False) -> str:
    """Append one row unless (run_id, ledger_key, event_type) already exists.
    Returns 'written' | 'duplicate' | 'dry-run'."""
    CSV_PATH.parent.mkdir(exist_ok=True)
    if not CSV_PATH.exists():
        with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as fh:
            csv.writer(fh).writerow(HEADER)
    seen = _load_csv_keys(CSV_PATH)
    key = (run_id, ledger_key, event_type)
    if key in seen:
        return "duplicate"
    row = [_now(), run_id, ledger_key, source_path, container_path,
           size if size is not None else "", sha_prefix or "",
           event_type, detail or ""]
    if dry_run:
        print("DRY-RUN would append:", row)
        return "dry-run"
    with CSV_PATH.open("a", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow(row)
    return "written"


def _ledger() -> dict:
    return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))


def cmd_log(a) -> int:
    files = {}
    if LEDGER_PATH.exists():
        try:
            files = _ledger().get("files", {})
        except Exception:
            files = {}
    e = files.get(a.key, {})
    src = a.source_path or e.get("source_path", "")
    cont = a.container_path or e.get("container_path", "")
    size = a.size if a.size is not None else e.get("size", "")
    sha = (e.get("sha256") or "")[:12]
    print(append_row(a.run_id, a.key, src, cont, size, sha,
                     a.event_type, a.detail or "", dry_run=a.dry_run))
    return 0


def cmd_backfill(a) -> int:
    """Historical backfill: 9 rejected + 2 skipped_pending_retry + 1 unresolved."""
    ledger = _ledger()
    files = ledger.get("files", {})
    n_written = n_dup = 0
    for key in sorted(files):
        e = files[key]
        st = e.get("status")
        if st == "rejected":
            ev = "rejected_oversized"
        elif st == "skipped_pending_retry":
            ev = "skipped_pending_retry"
        elif st == "unresolved":
            ev = "unresolved_present"
        else:
            continue
        r = append_row(a.run_id, key, e.get("source_path", ""),
                       e.get("container_path", ""), e.get("size", ""),
                       (e.get("sha256") or "")[:12], ev,
                       e.get("reason", ""), dry_run=a.dry_run)
        if r == "written":
            n_written += 1
        elif r == "duplicate":
            n_dup += 1
        if a.dry_run:
            print(f"  {r}: {key} -> {ev}")
    print(f"backfill run_id={a.run_id} written={n_written} duplicates={n_dup}"
          f" csv={CSV_PATH}")
    return 0


def cmd_sync_rejected(a) -> int:
    """After each batch-1 file: pick up any newly rejected entries."""
    return cmd_backfill(a)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    dest="global_dry_run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("log")
    p.add_argument("--run-id", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--event-type", required=True)
    p.add_argument("--detail", default="")
    p.add_argument("--source-path", default="")
    p.add_argument("--container-path", default="")
    p.add_argument("--size", default=None)
    p.add_argument("--dry-run", action="store_true", default=False)
    p.set_defaults(fn=cmd_log)
    b = sub.add_parser("backfill")
    b.add_argument("--run-id", default="backfill-ledger-2026-10-15")
    b.add_argument("--dry-run", action="store_true", default=False)
    b.set_defaults(fn=cmd_backfill)
    s = sub.add_parser("sync-rejected")
    s.add_argument("--run-id", required=True)
    s.add_argument("--dry-run", action="store_true", default=False)
    s.set_defaults(fn=cmd_sync_rejected)
    a = ap.parse_args()
    # merge global --dry-run into subcommand namespace
    if getattr(a, "global_dry_run", False):
        a.dry_run = True
    if not hasattr(a, "dry_run"):
        a.dry_run = False
    # propagate global --dry-run into subcommand namespace
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
