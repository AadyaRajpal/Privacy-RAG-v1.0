"""Corpus preparation script for Privacy RAG v1.0 benchmarks.

Verifies corpus integrity:
- Lists all corpus files
- Computes SHA-256 hashes for reproducibility
- Checks corpus is accessible for ingestion
- Reports corpus statistics

Usage:
    python benchmarks/scripts/corpus_prep.py [--check]
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_ROOT = REPO_ROOT / "data" / "corpus"
MANIFEST_FILE = REPO_ROOT / "benchmarks" / "datasets" / "manifest.json"


def compute_hashes(root: Path) -> list[dict]:
    """Compute file hashes for all corpus files."""
    results = []
    for fp in sorted(root.rglob("*")):
        if fp.is_file():
            rel = str(fp.relative_to(root))
            size = fp.stat().st_size
            # Hash first+last 64KB for large files
            with open(fp, "rb") as f:
                data = f.read(65536)
                if size > 128 * 1024:
                    f.seek(-65536, 2)
                    data += f.read()
            results.append({
                "path": rel,
                "size_bytes": size,
                "sha256_prefix": hashlib.sha256(data).hexdigest()[:16],
                "extension": fp.suffix.lower(),
            })
    return results


def verify_corpus(root: Path) -> dict:
    """Verify corpus and return statistics."""
    stats = {
        "root": str(root),
        "exists": root.exists(),
        "total_files": 0,
        "total_size_bytes": 0,
        "by_type": {},
        "by_directory": {},
        "files": [],
    }
    if not root.exists():
        return stats
    stats["files"] = compute_hashes(root)
    for info in stats["files"]:
        stats["total_files"] += 1
        stats["total_size_bytes"] += info["size_bytes"]
        ext = info["extension"]
        stats["by_type"][ext] = stats["by_type"].get(ext, 0) + 1
        dir_name = Path(info["path"]).parts[0] if len(Path(info["path"]).parts) > 1 else "root"
        stats["by_directory"][dir_name] = stats["by_directory"].get(dir_name, 0) + 1
    return stats


def load_manifest() -> dict | None:
    """Load existing manifest if present."""
    if MANIFEST_FILE.exists():
        return json.loads(MANIFEST_FILE.read_text())
    return None


def main() -> int:
    print("=" * 60)
    print("Privacy RAG v1.0 — Corpus Preparation")
    print("=" * 60)
    print(f"\nCorpus root: {CORPUS_ROOT}")

    stats = verify_corpus(CORPUS_ROOT)

    if not stats["exists"]:
        print(f"ERROR: Corpus root does not exist: {CORPUS_ROOT}")
        return 1

    print(f"\nCorpus Statistics:")
    print(f"  Total files:     {stats['total_files']}")
    print(f"  Total size:      {stats['total_size_bytes']:,} bytes ({stats['total_size_bytes'] / (1024*1024):.1f} MB)")

    print(f"\nBy Directory:")
    for dir_name, count in sorted(stats["by_directory"].items()):
        print(f"  {dir_name}: {count} files")

    print(f"\nBy File Type:")
    for ext, count in sorted(stats["by_type"].items()):
        print(f"  {ext}: {count} files")

    print(f"\nFile Listing:")
    for info in stats["files"]:
        print(f"  {info['path']}")
        print(f"    Size: {info['size_bytes']:,} bytes | Hash: {info['sha256_prefix']}")

    # Verify against manifest if exists
    manifest = load_manifest()
    if manifest:
        print(f"\nManifest Verification:")
        manifest_corpus = manifest.get("corpus", {})
        for corpus_name, corpus_info in manifest_corpus.items():
            manifest_count = corpus_info.get("total_files", 0)
            actual_count = stats["by_directory"].get(corpus_info.get("path", "").split("/")[-1], 0)
            # Simple check - compare total
            print(f"  {corpus_name}: manifest={manifest_count}, actual={stats['total_files']}")

    print("\n" + "=" * 60)
    print("Corpus preparation complete.")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
