"""Per-user rate limiting — Task 8 (Performance & Security).

In-process sliding-window limiter keyed by authenticated ``user_id``.
Not distributed — counters reset on process restart; swap in a
Redis-backed implementation if the service scales beyond one Fly
instance. The limiter is checked inside the route handler (after auth
has resolved the principal) so anonymous traffic is already rejected by
the RBAC middleware before any counter is touched.

429 responses carry a ``Retry-After`` header and the generic
"Rate limit exceeded" detail — no internal state is exposed.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict

from fastapi import HTTPException

from .config import settings
from .logging import get_structured_logger

logger = get_structured_logger("app.core.rate_limit")

#: Prune pass runs at most once per N checks — keeps the amortised cost
#: of expiry near zero without a background task.
_PRUNE_EVERY = 64
#: Hard cap on tracked identities; beyond it the oldest empty buckets go.
_MAX_TRACKED_USERS = 10_000


class SimpleRateLimiter:
    """Sliding-window counter: at most ``max_requests`` per ``window_seconds``
    per user_id. Raises HTTP 429 (with ``Retry-After``) when exceeded."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: int,
        endpoint: str = "api",
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.endpoint = endpoint
        self._timestamps: dict[str, list[float]] = defaultdict(list)
        self._checks_since_prune = 0

    def _prune_expired(self, now: float) -> None:
        """Drop timestamps outside the window; forget users with none left."""
        for user_id in list(self._timestamps):
            fresh = [
                t
                for t in self._timestamps[user_id]
                if now - t < self.window_seconds
            ]
            if fresh:
                self._timestamps[user_id] = fresh
            else:
                del self._timestamps[user_id]
        # Belt-and-braces memory cap on a hostile flood of identities.
        if len(self._timestamps) > _MAX_TRACKED_USERS:
            for user_id in list(self._timestamps)[: len(self._timestamps) - _MAX_TRACKED_USERS]:
                if not self._timestamps[user_id]:
                    del self._timestamps[user_id]

    async def check(self, user_id: str) -> None:
        """Record one request for ``user_id`` or raise HTTP 429."""
        now = time.monotonic()
        self._checks_since_prune += 1
        if self._checks_since_prune >= _PRUNE_EVERY:
            self._prune_expired(now)
            self._checks_since_prune = 0

        window = [
            t
            for t in self._timestamps[user_id]
            if now - t < self.window_seconds
        ]
        if len(window) >= self.max_requests:
            # Oldest hit expires first — tell the client exactly when to retry.
            retry_after = max(1, math.ceil(self.window_seconds - (now - window[0])))
            logger.warning(
                "rate_limited",
                user_id=user_id,
                endpoint=self.endpoint,
                retry_after=retry_after,
            )
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Rate limit exceeded. Max {self.max_requests} requests "
                    f"per {self.window_seconds} seconds."
                ),
                headers={"Retry-After": str(retry_after)},
            )
        window.append(now)
        self._timestamps[user_id] = window


# ── Module-level limiters (one per protected endpoint class) ─────────────────

#: RAG queries are the expensive path (embed + ANN + generation + eval).
query_limiter = SimpleRateLimiter(
    max_requests=settings.QUERY_RATE_LIMIT_PER_MINUTE,
    window_seconds=60,
    endpoint="query",
)

#: Ingestion batches are heavy (parse + embed + write) and service-callable.
ingest_limiter = SimpleRateLimiter(
    max_requests=settings.INGEST_RATE_LIMIT_PER_MINUTE,
    window_seconds=60,
    endpoint="ingest",
)
