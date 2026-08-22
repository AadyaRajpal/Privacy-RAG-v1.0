"""Activity tracking middleware — V3 Layer 13 (chargeback & audit).

Intercepts the two billable routes (``POST /api/v1/query`` and
``POST /api/v1/ingest``) and, AFTER the response has fully completed,
writes one ``activity_logs`` row in a fire-and-forget background task:

* request latency is measured by the middleware end-to-end (including
  the full SSE stream for /query — pure ASGI awaits the whole body);
* user_id / action / project / model / tokens come from
  ``request.state.activity_meta``, which the route handlers populate on
  the SUCCESS path only — failed or rejected requests log nothing;
* the write runs on its own short-lived session (the request session is
  already closed by the time the response completes) and can never fail
  the request: DB errors degrade to a warning log.

Privacy contract (NFR-2.7): only the user UUID, the action name, token /
latency counters and the model id are recorded — NEVER query text or
answer content. Overhead in the request path is a perf_counter read plus
one ``create_task`` (< 2ms target, NFR L13).
"""

from __future__ import annotations

import asyncio
import time

from starlette.types import ASGIApp, Receive, Scope, Send

from ..core.db import get_session_factory
from ..core.logging import get_structured_logger
from ..database.repository import Repository

logger = get_structured_logger("app.middleware.activity")

#: (method, exact path) routes whose completions are billed/audited.
TRACKED_ROUTES = frozenset({
    ("POST", "/api/v1/query"),
    ("POST", "/api/v1/ingest"),
})

#: Strong references to in-flight write tasks — asyncio only keeps weak
#: references, so an unreferenced task could be garbage-collected mid-write.
_pending_writes: set[asyncio.Task] = set()


async def _write_activity(meta: dict) -> None:
    """Persist one activity_logs row on a dedicated session.

    Never raises: a chargeback row lost is logged, never surfaced.
    """
    factory = get_session_factory()
    try:
        async with factory() as session:
            try:
                await Repository(session).write_activity_log(meta)
                await session.commit()
            except Exception:
                await session.rollback()
                raise
    except Exception as exc:  # noqa: BLE001 — tracking must never break serving
        logger.warning(
            "activity_log_write_failed",
            action=meta.get("action"),
            error_type=type(exc).__name__,
        )


def schedule_activity_write(meta: dict) -> None:
    """Fire-and-forget: queue the insert without blocking the response."""
    task = asyncio.create_task(_write_activity(meta))
    _pending_writes.add(task)
    task.add_done_callback(_pending_writes.discard)


class ActivityTrackingMiddleware:
    """Pure ASGI (streaming-safe) tracker for the billable routes.

    Handlers publish their billing facts on ``scope["state"]["activity_meta"]``
    (i.e. ``request.state``) on the success path; this layer adds the
    end-to-end latency and schedules the background insert. Requests that
    never publish meta (auth failures, validation errors, pipeline crashes)
    are not logged at all.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or (
            scope.get("method", ""), scope.get("path", "")
        ) not in TRACKED_ROUTES:
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        await self.app(scope, receive, send)
        # Pure ASGI: the inner app returns only after the full response
        # body (including the SSE stream) has been sent.
        latency_ms = int((time.perf_counter() - started) * 1000)

        meta = scope.get("state", {}).get("activity_meta")
        if not meta:
            return
        record = dict(meta)  # never mutate the handler's dict
        record["latency_ms"] = latency_ms
        if record.get("user_id") and record.get("action"):
            schedule_activity_write(record)
