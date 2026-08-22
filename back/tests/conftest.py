"""Root test configuration — Task 7 (Integration & End-to-End Testing).

Ordering matters: environment variables required by ``app.core.config`` are
seeded BEFORE any ``app`` import so the Settings singleton never touches a
real ``.env`` file, and ``back/`` plus the workspace root are placed on
``sys.path`` so ``app`` and ``shared.contracts`` resolve exactly as in
production.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = BACKEND_DIR.parent

# ── Deterministic test configuration (no real secrets, no live DB) ──────────
os.environ.setdefault(
    "DATABASE_URL", "postgresql+asyncpg://test:test@127.0.0.1:5432/privacy_rag_test"
)
os.environ.setdefault("ENVIRONMENT", "development")
os.environ.setdefault("CF_ACCESS_TEAM_DOMAIN", "test-team.cloudflareaccess.com")
os.environ.setdefault("CF_ACCESS_AUD", "test-audience-tag")
os.environ.setdefault("OLLAMA_BASE_URL", "http://localhost:11434")
os.environ.setdefault("LOG_LEVEL", "WARNING")

for entry in (str(BACKEND_DIR), str(WORKSPACE_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import pytest  # noqa: E402  (env/path must be set before app imports)

TESTS_DIR = Path(__file__).resolve().parent
CORPUS_DIR = TESTS_DIR / "fixtures" / "corpus"
SAMPLE_MD = CORPUS_DIR / "sample.md"


@pytest.fixture
def sample_md_path() -> str:
    """Absolute path to the shared markdown corpus fixture."""
    return str(SAMPLE_MD)
