"""Query response cache (hot questions) — Task 8 (Performance & Security).

In-memory TTL + LRU cache for repeated identical RAG queries. Rules:

* **Tenant-scoped keys** — the cache key includes the authenticated
  ``user_id``; a hit can never serve one tenant another tenant's answer
  (answers carry private corpus content, so this is a privacy rule, not
  just a cache-correctness one).
* **Pass-only** — only ``eval_result == "pass"`` responses are stored.
  Blocked or warned answers are never cached (they reflect the eval
  policy at generation time and must always be re-scored).
* **TTL 5 minutes** — the corpus changes on ingestion; stale answers
  expire quickly rather than being actively invalidated.
* **LRU eviction at 500 entries** — bounded memory on a busy instance.

Hits skip retrieval, generation and eval entirely; the agent still
persists a session turn so conversation history stays complete.
"""

from __future__ import annotations

import asyncio
import hashlib
import time

from ..core.config import settings
from ..core.logging import get_structured_logger

logger = get_structured_logger("app.query.cache")


class QueryCache:
    """Async-safe in-memory response cache. Process-local: entries are lost
    on restart and not shared between Fly instances (acceptable — a miss
    simply re-runs the pipeline)."""

    def __init__(
        self,
        ttl_seconds: int | None = None,
        max_entries: int | None = None,
    ) -> None:
        self.ttl_seconds = ttl_seconds or settings.QUERY_CACHE_TTL_SECONDS
        self.max_entries = max_entries or settings.QUERY_CACHE_MAX_ENTRIES
        # key -> (entry, stored_at, last_access) — LRU order from last_access.
        self._entries: dict[str, tuple[dict, float, float]] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _key(user_id: str, query: str, project: str | None) -> str:
        """SHA-256 over tenant + namespace + normalised query. Normalisation
        (strip + casefold) widens hit rate; the digest keeps the dict keys
        fixed-size and non-reversible."""
        normalised = f"{user_id}|{project or ''}|{query.strip().casefold()}"
        return hashlib.sha256(normalised.encode("utf-8")).hexdigest()

    async def get(
        self, query: str, user_id: str, project: str | None
    ) -> dict | None:
        """Return the cached entry or None on miss/expiry."""
        key = self._key(user_id, query, project)
        now = time.monotonic()
        async with self._lock:
            hit = self._entries.get(key)
            if hit is None:
                return None
            entry, stored_at, _ = hit
            if now - stored_at > self.ttl_seconds:
                del self._entries[key]
                return None
            self._entries[key] = (entry, stored_at, now)  # refresh LRU
            logger.info("query_cache_hit", user_id=user_id)
            return entry

    async def set(
        self,
        query: str,
        user_id: str,
        project: str | None,
        answer: str,
        citations: list[dict],
        eval_scores: dict,
    ) -> None:
        """Store a passing response. Anything but ``result == "pass"`` is
        dropped unconditionally."""
        if eval_scores.get("result") != "pass":
            return
        if not answer.strip():
            return
        key = self._key(user_id, query, project)
        entry = {
            "answer": answer,
            "citations": citations,
            "eval_scores": eval_scores,
        }
        now = time.monotonic()
        async with self._lock:
            while len(self._entries) >= self.max_entries:
                # Evict the least-recently-used entry (smallest last_access).
                oldest = min(self._entries, key=lambda k: self._entries[k][2])
                del self._entries[oldest]
            self._entries[key] = (entry, now, now)

    async def clear(self) -> None:
        """Drop every entry (used after bulk ingestion could stale the cache)."""
        async with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


#: Process-wide singleton — the agent imports this instance.
query_cache = QueryCache()
