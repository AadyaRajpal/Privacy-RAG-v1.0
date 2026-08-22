"""Unit tests for activity tracking + admin chargeback gate (V3 L13).

Covers:
    * middleware only tracks the billable routes
    * meta published by the handler becomes an activity_logs row
      (latency added, handler dict never mutated)
    * no meta / non-tracked route → no write
    * DB failure on the background write never propagates
    * require_admin allowlist semantics (fail closed)
"""

from __future__ import annotations

import asyncio
import uuid as uuid_lib

import pytest
from fastapi import HTTPException

from app.api.router import require_admin
from app.core.config import settings
from app.middleware import activity
from app.middleware.activity import (
    ActivityTrackingMiddleware,
    _write_activity,
)

USER_ID = str(uuid_lib.uuid4())


# ── Fake session factory ─────────────────────────────────────────────────────

class FakeSession:
    def __init__(self, rows: list, fail_flush: bool = False) -> None:
        self.rows = rows
        self.fail_flush = fail_flush
        self.committed = False

    def add(self, row) -> None:
        self.rows.append(row)

    async def flush(self) -> None:
        if self.fail_flush:
            raise RuntimeError("db down")

    async def commit(self) -> None:
        self.committed = True

    async def rollback(self) -> None:
        pass


class _SessionCtx:
    def __init__(self, session: FakeSession) -> None:
        self.session = session

    async def __aenter__(self) -> FakeSession:
        return self.session

    async def __aexit__(self, *exc) -> bool:
        return False


class FakeFactory:
    def __init__(self, rows: list, fail_flush: bool = False) -> None:
        self.rows = rows
        self.fail_flush = fail_flush

    def __call__(self) -> _SessionCtx:
        return _SessionCtx(FakeSession(self.rows, fail_flush=self.fail_flush))


async def _drain_pending() -> None:
    """Wait for every fire-and-forget write task to settle."""
    while activity._pending_writes:
        await asyncio.gather(*list(activity._pending_writes))


def _scope(method: str, path: str) -> dict:
    return {"type": "http", "method": method, "path": path}


async def _noop_receive():
    return {"type": "http.request"}


async def _noop_send(message):
    pass


# ── Middleware behaviour ─────────────────────────────────────────────────────

def test_tracked_route_with_meta_writes_row(monkeypatch):
    rows: list = []
    monkeypatch.setattr(activity, "get_session_factory", lambda: FakeFactory(rows))
    handler_meta = {
        "user_id": USER_ID,
        "action": "query",
        "project": "demo",
        "model_used": "llama3.2:3b",
        "tokens_used": 42,
    }

    async def inner(scope, receive, send):
        scope.setdefault("state", {})["activity_meta"] = handler_meta

    mw = ActivityTrackingMiddleware(inner)

    async def run():
        await mw(_scope("POST", "/api/v1/query"), _noop_receive, _noop_send)
        await _drain_pending()

    asyncio.run(run())
    assert len(rows) == 1
    row = rows[0]
    assert str(row.user_id) == USER_ID
    assert row.action == "query"
    assert row.project == "demo"
    assert row.tokens_used == 42
    assert row.latency_ms >= 0
    # The handler's dict must not gain the latency key (copy semantics).
    assert "latency_ms" not in handler_meta


def test_ingest_route_tracked_too(monkeypatch):
    rows: list = []
    monkeypatch.setattr(activity, "get_session_factory", lambda: FakeFactory(rows))

    async def inner(scope, receive, send):
        scope.setdefault("state", {})["activity_meta"] = {
            "user_id": USER_ID, "action": "ingest", "tokens_used": 0,
        }

    mw = ActivityTrackingMiddleware(inner)

    async def run():
        await mw(_scope("POST", "/api/v1/ingest"), _noop_receive, _noop_send)
        await _drain_pending()

    asyncio.run(run())
    assert [r.action for r in rows] == ["ingest"]


def test_untracked_route_never_writes(monkeypatch):
    rows: list = []
    monkeypatch.setattr(activity, "get_session_factory", lambda: FakeFactory(rows))

    async def inner(scope, receive, send):
        scope.setdefault("state", {})["activity_meta"] = {
            "user_id": USER_ID, "action": "query",
        }

    mw = ActivityTrackingMiddleware(inner)

    async def run():
        await mw(_scope("GET", "/api/v1/wiki"), _noop_receive, _noop_send)
        await _drain_pending()

    asyncio.run(run())
    assert rows == []


def test_tracked_route_without_meta_writes_nothing(monkeypatch):
    rows: list = []
    monkeypatch.setattr(activity, "get_session_factory", lambda: FakeFactory(rows))

    async def inner(scope, receive, send):
        pass  # handler failed / was rejected — no billing facts published

    mw = ActivityTrackingMiddleware(inner)

    async def run():
        await mw(_scope("POST", "/api/v1/query"), _noop_receive, _noop_send)
        await _drain_pending()

    asyncio.run(run())
    assert rows == []


def test_write_failure_is_swallowed(monkeypatch):
    """A dead DB must degrade tracking to a warning — never break serving."""
    factory = FakeFactory([], fail_flush=True)
    monkeypatch.setattr(activity, "get_session_factory", lambda: factory)

    meta = {"user_id": USER_ID, "action": "query", "latency_ms": 5}
    asyncio.run(_write_activity(meta))  # must not raise


def test_websocket_scope_passes_through(monkeypatch):
    called = []

    async def inner(scope, receive, send):
        called.append(scope["type"])

    mw = ActivityTrackingMiddleware(inner)
    asyncio.run(mw({"type": "websocket"}, _noop_receive, _noop_send))
    assert called == ["websocket"]


# ── Admin allowlist gate ─────────────────────────────────────────────────────

class _FakeUser:
    def __init__(self, email: str, is_service_account: bool = False) -> None:
        self.user_id = USER_ID
        self.email = email
        self.is_service_account = is_service_account


def test_admin_allowed_when_on_allowlist(monkeypatch):
    monkeypatch.setattr(settings, "ADMIN_EMAILS", ["Admin@Example.com"])

    async def run():
        return await require_admin(user=_FakeUser("admin@example.com"))

    user = asyncio.run(run())
    assert user.email == "admin@example.com"


def test_admin_denied_when_not_on_allowlist(monkeypatch):
    monkeypatch.setattr(settings, "ADMIN_EMAILS", ["someone@example.com"])
    with pytest.raises(HTTPException) as exc:
        asyncio.run(require_admin(user=_FakeUser("other@example.com")))
    assert exc.value.status_code == 403


def test_admin_denied_with_empty_allowlist(monkeypatch):
    monkeypatch.setattr(settings, "ADMIN_EMAILS", [])
    with pytest.raises(HTTPException) as exc:
        asyncio.run(require_admin(user=_FakeUser("admin@example.com")))
    assert exc.value.status_code == 403


def test_service_account_never_admin(monkeypatch):
    monkeypatch.setattr(settings, "ADMIN_EMAILS", ["bot@example.com"])
    with pytest.raises(HTTPException) as exc:
        asyncio.run(
            require_admin(
                user=_FakeUser("bot@example.com", is_service_account=True)
            )
        )
    assert exc.value.status_code == 403
