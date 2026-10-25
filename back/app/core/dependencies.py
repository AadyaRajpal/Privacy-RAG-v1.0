"""Request dependencies — ACCT-03 (VS-1); auth body completed by ACCT-06 (VS-4).

ADR-01 is enforced here: the authenticated ``user_id`` is NEVER carried in a
ContextVar — it flows explicitly auth dependency -> ``DBContext`` -> every
repository call, so scoping is visible at each call site.

``get_repo`` opens the request transaction, applies the RLS context
(``set_config('app.current_user_id', ..., is_local=true)``) BEFORE any data
statement, yields a :class:`Repository` bound to the authenticated user and
commits after the handler (for streaming routes this happens after the SSE
stream has fully drained — the connection stays out of the pool either way).

ACCT-06 (VS-4): :func:`get_current_user` delegates to
``app.auth.jwt.authenticate_request`` — CF Access JWT validation with a
6-hour JWKS cache, service-token checks and a development-only bypass
gated on ENVIRONMENT=development (unreachable in production).
"""

from __future__ import annotations

from collections.abc import AsyncGenerator

from fastapi import Depends, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth.jwt import authenticate_request
from ..database.repository import Repository
from .db import get_session_factory

try:  # Machine-readable contract (PM-owned) is the source of truth.
    from shared.contracts.shared_schemas import AuthenticatedUser  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover — fallback until shared package is on sys.path
    class AuthenticatedUser(BaseModel):  # type: ignore[no-redef]
        user_id: str
        email: str
        is_service_account: bool = False


class DBContext:
    """Request-scoped DB session + authenticated user_id (ADR-01: explicit,
    never ContextVar)."""

    __slots__ = ("session", "user_id")

    def __init__(self, session: AsyncSession, user_id: str) -> None:
        self.session = session
        self.user_id = user_id


# ── Auth ─────────────────────────────────────────────────────────────────────

async def get_current_user(request: Request) -> AuthenticatedUser:
    """Authenticated principal for CF-JWT-protected routes.

    Production body implemented by ACCT-06 (VS-4) in
    ``app.auth.jwt.authenticate_request``: service-token path, CF Access
    JWT path (JWKS-cached validation) and the development-only
    ``X-Dev-User`` bypass. Any failure is a 401 before route logic runs.
    """
    return await authenticate_request(request)


async def get_current_user_or_service(request: Request) -> AuthenticatedUser:
    """Principal for routes accepting a CF service token OR a CF JWT
    (contract: POST /api/v1/ingest). Service-token pairs are verified
    against the service_accounts table; the secret is hashed before
    comparison and never logged.
    """
    return await authenticate_request(request)


# ── DB context ───────────────────────────────────────────────────────────────

async def get_db_context(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> AsyncGenerator[DBContext, None]:
    """Session + RLS context for CF-JWT routes. Commits on handler success,
    rolls back on any error."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            repo = Repository(session, current_user.user_id)
            await repo.apply_rls_context()  # SET LOCAL before any data query
            if not current_user.is_service_account:
                # Dev-bypass identities never touched the users table during
                # auth (no DB round-trip) — provision the FK target now.
                await repo.ensure_user(current_user.user_id, current_user.email)
                await session.flush()  # Make user visible for FK checks
            yield DBContext(session=session, user_id=current_user.user_id)
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def get_db_context_or_service(
    current_user: AuthenticatedUser = Depends(get_current_user_or_service),
) -> AsyncGenerator[DBContext, None]:
    """Same transaction semantics for service-token-accepting routes.

    Unlike :func:`get_db_context`, this dependency is used only by the
    ``/api/v1/ingest`` batch route, whose handler delegates all writes to
    short-lived per-file sessions (see ``ingest_project``). The request
    session therefore performs no further work after provisioning the user
    row, so it is committed here — BEFORE the potentially minutes-long batch —
    to release the pooled connection instead of holding it idle-in-transaction
    for the whole request.
    """
    factory = get_session_factory()
    async with factory() as session:
        try:
            repo = Repository(session, current_user.user_id)
            await repo.apply_rls_context()
            if not current_user.is_service_account:
                await repo.ensure_user(current_user.user_id, current_user.email)
                await session.flush()  # Make user visible for FK checks
            # Release the pooled connection before the ingest batch runs. The
            # handler uses per-file sessions for writes, so nothing further
            # touches this session; committing now avoids holding a connection
            # idle-in-transaction across multi-minute embedding. A later commit
            # (below) is a harmless no-op if the handler wrote nothing here.
            await session.commit()
            yield DBContext(session=session, user_id=current_user.user_id)
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def get_repo(
    ctx: DBContext = Depends(get_db_context),
) -> AsyncGenerator[Repository, None]:
    """Repository bound to the request session and authenticated user."""
    yield Repository(ctx.session, ctx.user_id)


async def get_repo_or_service(
    ctx: DBContext = Depends(get_db_context_or_service),
) -> AsyncGenerator[Repository, None]:
    """Repository for service-token-accepting routes."""
    yield Repository(ctx.session, ctx.user_id)
