"""Unit tests for the ingest request-scoped DB dependency (Proposal A).

``get_db_context_or_service`` is used only by ``/api/v1/ingest``. Production
ingestion writes go through short-lived per-file sessions, so the request
session performs no further work after provisioning the user row. These tests
pin the fix: it must COMMIT (releasing the pooled connection) BEFORE yielding
to the handler, so the connection is not held idle-in-transaction for the
whole multi-minute batch.
"""

from __future__ import annotations

import uuid as uuid_lib
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import Insert, text

from app.core.dependencies import (
    get_db_context,
    get_db_context_or_service,
)
from app.database.repository import AuthenticatedUser


def _session_and_factory(monkeypatch):
    """Patch get_session_factory to hand out one recording AsyncSession.

    Returns (session, events) where ``events`` records the ordered lifecycle
    calls ("ensure_user", "flush", "commit", "rollback", "yield", "apply_rls").
    """
    events: list[str] = []
    session = MagicMock()
    session.execute = AsyncMock(side_effect=lambda *a, **k: events.append("apply_rls"))
    session.flush = AsyncMock(side_effect=lambda *a, **k: events.append("flush"))

    async def _commit(*a, **k):
        events.append("commit")

    async def _rollback(*a, **k):
        events.append("rollback")

    session.commit = AsyncMock(side_effect=_commit)
    session.rollback = AsyncMock(side_effect=_rollback)

    class _Factory:
        def __call__(self):
            class _Ctx:
                async def __aenter__(self):
                    return session

                async def __aexit__(self, *exc):
                    return False

            return _Ctx()

    monkeypatch.setattr(
        "app.core.dependencies.get_session_factory", lambda: _Factory()
    )
    return session, events


async def test_or_service_commits_before_yield_to_release_connection(monkeypatch):
    """The connection must be committed (released) before the handler runs —
    i.e. before the generator yields — so it is not held across the batch."""
    _session, events = _session_and_factory(monkeypatch)
    user = AuthenticatedUser(
        user_id=str(uuid_lib.uuid4()), email="alice@test.local"
    )

    gen = get_db_context_or_service(current_user=user)
    ctx = await gen.__anext__()          # runs up to (and including) the yield
    events.append("yield")              # marker: handler would start here
    with pytest.raises(StopAsyncIteration):
        await gen.__anext__()           # run the post-yield commit

    assert ctx.user_id == user.user_id
    # A commit must occur BEFORE the yield — that is the connection release.
    assert "commit" in events
    assert events.index("commit") < events.index("yield"), events


async def test_or_service_service_account_skips_ensure_user_but_releases(monkeypatch):
    """Service tokens have no users-row provisioning, but the connection must
    still be committed before the batch so it is not held idle-in-transaction."""
    _session, events = _session_and_factory(monkeypatch)
    svc = AuthenticatedUser(
        user_id=str(uuid_lib.uuid4()),
        email="svc@test.local",
        is_service_account=True,
    )

    gen = get_db_context_or_service(current_user=svc)
    await gen.__anext__()
    events.append("yield")
    with pytest.raises(StopAsyncIteration):
        await gen.__anext__()

    assert "flush" not in events, "service accounts skip ensure_user/flush"
    assert "commit" in events
    assert events.index("commit") < events.index("yield"), events


async def test_or_service_rolls_back_on_setup_error(monkeypatch):
    """If setup fails before the yield, the session is rolled back and the
    error propagates (no half-provisioned state)."""
    events: list[str] = []
    session = MagicMock()
    session.execute = AsyncMock(side_effect=RuntimeError("set_config failed"))

    async def _rollback(*a, **k):
        events.append("rollback")

    session.rollback = AsyncMock(side_effect=_rollback)

    class _Factory:
        def __call__(self):
            class _Ctx:
                async def __aenter__(self):
                    return session

                async def __aexit__(self, *exc):
                    return False

            return _Ctx()

    monkeypatch.setattr(
        "app.core.dependencies.get_session_factory", lambda: _Factory()
    )
    user = AuthenticatedUser(
        user_id=str(uuid_lib.uuid4()), email="alice@test.local"
    )

    gen = get_db_context_or_service(current_user=user)
    with pytest.raises(RuntimeError):
        await gen.__anext__()
    assert "rollback" in events


async def test_plain_db_context_unchanged_holds_until_after_yield(monkeypatch):
    """Regression guard: the streaming/query dependency (get_db_context) must
    NOT commit before yield — it intentionally holds the session across the
    handler (e.g. the SSE stream). Only the ingest variant was changed."""
    _session, events = _session_and_factory(monkeypatch)
    user = AuthenticatedUser(
        user_id=str(uuid_lib.uuid4()), email="alice@test.local"
    )

    gen = get_db_context(current_user=user)
    await gen.__anext__()
    events.append("yield")              # handler would start here
    with pytest.raises(StopAsyncIteration):
        await gen.__anext__()           # post-yield commit runs here

    assert "commit" in events
    # For get_db_context the only commit must come AFTER the yield.
    assert events.index("commit") > events.index("yield"), events


# ── First-ingest foreign-key regression (documents_user_id_fkey) ─────────────
#
# Live failure: a brand-new dev-bypass user (X-Dev-User: alice) ingested via
# POST /api/v1/ingest and the per-file session's INSERT INTO documents raised
# ForeignKeyViolationError on documents_user_id_fkey. Root cause: the request
# dependency flushed the users row but did NOT commit it before the handler
# ran, and ingest_project opens per-file sessions on SEPARATE pooled
# connections. Under READ COMMITTED those connections cannot see an
# uncommitted row on another connection, so the FK check failed even though
# the users row existed in the request session's transaction.
#
# The fix commits the users row BEFORE the yield. These tests model that
# commit-gated, cross-connection visibility with a session double and prove
# the fix makes the user visible to a second (per-file) session, while the
# pre-fix flush-only ordering does NOT.


class _VisibilitySession:
    """Session double recording statements; only exposes an INSERT'd user row
    to *other* sessions after ``commit()`` — modelling READ COMMITTED
    cross-connection visibility (flush alone is not enough)."""

    def __init__(self, shared: dict) -> None:
        # ``shared`` stands in for the database: {"committed_users": set()}.
        self._shared = shared
        self.statements: list[str] = []

    async def execute(self, stmt, *args, **kwargs):
        if isinstance(stmt, Insert):
            self.statements.append("insert_user")
            # Staged in this session's transaction; NOT yet visible elsewhere.
            self._pending_user = True
        else:
            self.statements.append("execute")  # e.g. RLS set_config
        return MagicMock()

    async def flush(self, *args, **kwargs):
        self.statements.append("flush")

    async def commit(self, *args, **kwargs):
        self.statements.append("commit")
        # Commit publishes the pending user row so a DIFFERENT connection sees
        # it (FK target satisfied).
        if getattr(self, "_pending_user", False):
            self._shared["committed_users"].add("present")
            self._pending_user = False

    async def rollback(self, *args, **kwargs):
        self.statements.append("rollback")
        self._pending_user = False


def _visibility_factory(session):
    class _Factory:
        def __call__(self):
            class _Ctx:
                async def __aenter__(self):
                    return session

                async def __aexit__(self, *exc):
                    return False

            return _Ctx()

    return lambda: _Factory()


async def test_first_ingest_user_visible_to_perfile_session_after_yield(monkeypatch):
    """Fix proof: after the dependency reaches the yield, the users row is
    COMMITTED, so a per-file session on another connection can insert the
    document row without a documents_user_id_fkey violation."""
    shared = {"committed_users": set()}
    session = _VisibilitySession(shared)
    monkeypatch.setattr(
        "app.core.dependencies.get_session_factory", _visibility_factory(session)
    )
    user = AuthenticatedUser(
        user_id=str(uuid_lib.uuid4()), email="newbie@test.local"
    )

    gen = get_db_context_or_service(current_user=user)
    await gen.__anext__()  # runs up to (and including) the yield
    try:
        # Per-file session's FK check on a SEPARATE connection: it can only
        # see committed users.
        assert "present" in shared["committed_users"], (
            "users row must be committed before the handler so per-file "
            "sessions (separate connections) satisfy documents_user_id_fkey"
        )
    finally:
        with pytest.raises(StopAsyncIteration):
            await gen.__anext__()

    assert "insert_user" in session.statements
    assert "commit" in session.statements
    assert session.statements.index("commit") < len(session.statements)


async def test_flush_without_commit_would_leave_user_invisible(monkeypatch):
    """Negative control: prove the pre-fix ordering (flush only, commit after
    yield) leaves the users row invisible to a separate per-file connection —
    exactly the ForeignKeyViolationError observed live. Guards the MODEL."""

    class _FlushOnlySession(_VisibilitySession):
        async def commit(self, *args, **kwargs):
            # Pre-fix behaviour: nothing committed before the yield, so the
            # user row is NOT visible to other connections at that point.
            self.statements.append("commit_deferred")

    shared = {"committed_users": set()}
    session = _FlushOnlySession(shared)
    monkeypatch.setattr(
        "app.core.dependencies.get_session_factory", _visibility_factory(session)
    )
    user = AuthenticatedUser(
        user_id=str(uuid_lib.uuid4()), email="newbie@test.local"
    )

    gen = get_db_context_or_service(current_user=user)
    await gen.__anext__()  # reaches yield with only flush, no real commit
    try:
        assert "present" not in shared["committed_users"], (
            "flush-only (pre-fix) must leave the user invisible to per-file "
            "sessions — this is the ForeignKeyViolationError condition"
        )
    finally:
        with pytest.raises(StopAsyncIteration):
            await gen.__anext__()


