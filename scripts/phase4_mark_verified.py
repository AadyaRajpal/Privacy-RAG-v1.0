#!/usr/bin/env python3
"""Mark one ledger entry verified by filename substring.

Usage: python scripts/phase4_mark_verified.py "<needle>" "<reason>"
Only flips status failed/unresolved -> verified; records history.
"""
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

sys.path.insert(0, str(Path(__file__).parent))
import phase4_ingest as p4  # noqa: E402


def main() -> int:
    needle, reason = sys.argv[1], sys.argv[2]
    ledger = p4._load()
    keys = [k for k in ledger["files"] if needle in k]
    if len(keys) != 1:
        print(f"expected 1 match for {needle!r}, found {len(keys)}")
        return 1
    e = ledger["files"][keys[0]]
    old = e["status"]
    if old == "verified":
        print("already verified")
        return 0
    if old not in ("failed", "unresolved"):
        print(f"refusing to change status '{old}'")
        return 1
    e["status"] = "verified"
    e["reason"] = reason
    p4._record(e, "mark-verified", True, f"{old} -> verified: {reason}", None)
    p4._save(ledger)
    print(f"ledger updated: {old} -> verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
