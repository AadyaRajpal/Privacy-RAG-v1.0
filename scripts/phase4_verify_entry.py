#!/usr/bin/env python3
"""Verify one ledger entry by filename substring, with UTF-8-safe DB reads.

Usage: python scripts/phase4_verify_entry.py "<substring of filename>"
Prints the entry's DB state and per-criterion check results.
"""
import json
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
    needle = " ".join(sys.argv[1:])
    ledger = p4._load()
    keys = [k for k in ledger["files"] if needle in k]
    if len(keys) != 1:
        print(f"expected 1 match for {needle!r}, found {len(keys)}")
        return 1
    e = ledger["files"][keys[0]]
    doc = e["document_id"]
    print(f"key          : {keys[0]!r}")
    print(f"key has NBSP : {'\\xa0' in keys[0]}")
    print(f"ledger status: {e['status']} retries={e['retries']}")
    print(f"document_id  : {doc}")
    print(f"api chunks   : {e['api_chunk_count']}")
    if not doc:
        print("no document_id recorded")
        return 1
    d = p4._doc_detail(doc)
    if d is None:
        print("document row NOT FOUND")
        return 1
    print(f"file_path    : {d['file_path']!r}")
    print(f"user_id      : {d['user_id']} ok={d['user_id'] == p4.USER_ID}")
    print(f"project      : {d['project']} ok={d['project'] == p4.PROJECT}")
    print(f"content_hash : ok={d['content_hash'] == e['sha256']}")
    print(f"chunks       : db={d['db_chunk_count']}"
          f" api={e['api_chunk_count']}"
          f" ok={d['db_chunk_count'] == e['api_chunk_count']}")
    print(f"embeddings   : nonnull={d['embeddings_nonnull']}"
          f" all-nonnull={d['embeddings_nonnull'] == d['db_chunk_count']}")
    print(f"zero_vectors : {d['zero_vectors']} ok={d['zero_vectors'] == 0}")
    print(f"path match   : {d['file_path'] == e['container_path']}")
    dup = p4._psql(
        "SELECT count(*) FROM documents WHERE project='research'"
        f" AND user_id='{p4.USER_ID}' AND content_hash='{e['sha256']}';")
    orph = p4._psql(
        "SELECT count(*) FROM chunks c LEFT JOIN documents x"
        " ON c.document_id = x.document_id WHERE x.document_id IS NULL;")
    print(f"docs w/ hash : {dup[0] if dup else '?'} ok={dup and dup[0] == '1'}")
    print(f"orphans      : {orph[0] if orph else '?'} ok={orph and orph[0] == '0'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
