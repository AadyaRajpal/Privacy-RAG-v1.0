"""RBAC middleware, security headers and tenant isolation — ACCT-06 (VS-4).

Three responsibilities live here:

1. **RBAC middleware** — a pure-ASGI gate in front of every route.
   Requests without any credential never reach a route handler (401
   immediately); service-token credentials are only admitted on routes
   the contract marks "Service token OR CF JWT" (Part A), everything
   else is rejected with 403 before the dependency chain runs. The full
   cryptographic validation stays in ``app.auth.jwt`` and runs in the
   auth dependencies — the middleware is the coarse, fail-closed first
   layer.

2. **Security headers** — every response (including auth rejections)
   carries the hardening header set; server-technology headers are
   stripped so the stack is never advertised.

3. **Tenant row-level security** — helpers that make RLS the path of
   least resistance: :func:`rls_transaction` opens a transaction with
   ``set_config('app.current_user_id', ..., is_local=true)`` applied
   before any data statement, and :func:`assert_tenant` gives route
   code a uniform "cross-user access looks like 404" check. ADR-01 is
   honoured throughout: the user_id flows explicitly, never via a
   ContextVar.
"""

from __future__ import annotations

import uuid as uuid_lib
from contextlib import asynccontextmanager
from enum import Enum

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from ..core.config import settings
from ..core.db import get_session_factory
from ..core.logging import get_structured_logger
from ..database.repository import Repository

logger = get_structured_logger("app.auth.security")

try:  # Machine-readable contract (PM-owned) is the source of truth.
    from shared.contracts.shared_schemas import AuthenticatedUser  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover — fallback until shared package is on sys.path
    class AuthenticatedUser(BaseModel):  # type: ignore[no-redef]
        user_id: str
        email: str
        is_service_account: bool = False


# ── Credentials & roles ──────────────────────────────────────────────────────

#: Header names (kept here so jwt.py and the middleware share one source).
CF_JWT_HEADER = "CF-Access-JWT-Assertion"
CF_CLIENT_ID_HEADER = "CF-Access-Client-Id"
CF_CLIENT_SECRET_HEADER = "CF-Access-Client-Secret"
DEV_USER_HEADER = "X-Dev-User"


class AuthKind(str, Enum):  # noqa: UP042 — str-mixin enum keeps JSON/DB serialisation semantics
    """Which credential shape a request arrived with (coarse, pre-validation)."""

    JWT = "jwt"
    SERVICE = "service"
    DEV = "dev"
    NONE = "none"


class Role(str, Enum):  # noqa: UP042 — str-mixin enum keeps JSON/DB serialisation semantics
    """RBAC roles. Service accounts are a restricted machine identity."""

    USER = "user"
    SERVICE_ACCOUNT = "service_account"


def dev_identity_from_header(headers: Headers) -> str | None:
    """Raw ``X-Dev-User`` value. Callers must gate on ENVIRONMENT themselves."""
    value = headers.get(DEV_USER_HEADER)
    return value.strip() if value and value.strip() else None


def detect_auth_kind(headers: Headers) -> AuthKind:
    """Classify the credential shape on a request WITHOUT validating it.

    A user JWT wins over service headers when both are present (the JWT
    path validates strictly and yields the broader identity). The dev
    header is only classified in the development environment so the
    production middleware never treats it as a credential.
    """
    if headers.get(CF_JWT_HEADER):
        return AuthKind.JWT
    if headers.get(CF_CLIENT_ID_HEADER) and headers.get(CF_CLIENT_SECRET_HEADER):
        return AuthKind.SERVICE
    if settings.ENVIRONMENT == "development" and dev_identity_from_header(headers):
        return AuthKind.DEV
    return AuthKind.NONE


def role_of(user: AuthenticatedUser) -> Role:
    """Map the contract principal onto an RBAC role."""
    return Role.SERVICE_ACCOUNT if user.is_service_account else Role.USER


def ensure_role(user: AuthenticatedUser, *roles: Role) -> AuthenticatedUser:
    """Raise HTTP 403 unless the principal holds one of ``roles``.

    Returns the principal unchanged so it composes in route bodies:
    ``user = ensure_role(user, Role.USER)``.
    """
    if role_of(user) not in roles:
        logger.warning(
            "rbac_denied", user_id=user.user_id, role=role_of(user).value
        )
        raise HTTPException(status_code=403, detail="Access denied")
    return user


def require_role(*roles: Role, user_dependency):
    """Dependency factory: ``Depends(require_role(Role.USER,
    user_dependency=get_current_user))``.

    The auth dependency is passed in explicitly so this module never
    imports ``core.dependencies`` (no import cycle).
    """

    async def checker(
        user: AuthenticatedUser = Depends(user_dependency),
    ) -> AuthenticatedUser:
        return ensure_role(user, *roles)

    return checker


# ── Tenant row-level security ────────────────────────────────────────────────

def _same_uuid(left: str, right: str) -> bool:
    """Constant-ish UUID comparison that tolerates casing/format noise."""
    try:
        return uuid_lib.UUID(str(left)) == uuid_lib.UUID(str(right))
    except (ValueError, AttributeError, TypeError):
        return False


def assert_tenant(resource_user_id: str | None, current_user_id: str) -> None:
    """Guard for any route that resolves a resource before checking
    ownership. Cross-user access raises HTTP 404 — deliberately
    indistinguishable from a missing row, so an attacker cannot enumerate
    other tenants' ids. ``None`` ownership (no owner on record) is a
    denial as well.
    """
    if resource_user_id is None or not _same_uuid(resource_user_id, current_user_id):
        raise HTTPException(status_code=404, detail="Resource not found")


@asynccontextmanager
async def rls_transaction(user_id: str):
    """Open a session with the tenant RLS context applied BEFORE any data
    statement — the transactional equivalent of the dependency in
    ``core.dependencies.get_db_context`` for code paths that need their
    own short-lived transaction (background tasks, auth-time upserts).

    ``apply_rls_context`` executes ``set_config('app.current_user_id',
    :uid, true)`` (the parameterised ``SET LOCAL``); the setting dies
    with the transaction, so pooled connections can never bleed one
    tenant's context into the next request. Commits on success, rolls
    back on any error.
    """
    factory = get_session_factory()
    async with factory() as session:
        try:
            repo = Repository(session, user_id)
            await repo.apply_rls_context()  # SET LOCAL before any data query
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def assert_rls_applied(session_user_id: str | None, current_user_id: str) -> None:
    """Defence-in-depth assertion for repository/session wiring: the RLS
    context and the explicit user_id must agree. A mismatch means the
    request was scoped to the wrong tenant — fail closed with 500 rather
    than run cross-user queries."""
    if session_user_id is None or not _same_uuid(session_user_id, current_user_id):
        logger.error("rls_context_mismatch")
        raise HTTPException(status_code=500, detail="Internal server error")


# ── RBAC middleware (pure ASGI — streaming-safe) ─────────────────────────────

API_PREFIX = "/api/v1"

#: Routes that never require credentials (contract Part A).
PUBLIC_PATHS = frozenset({
    "/healthz",
    "/readyz",
    "/docs",
    "/redoc",
    "/openapi.json",
})
#: (method, exact path) routes where a service token is sufficient.
#: Everything else under /api/v1 requires a human CF Access identity.
SERVICE_ALLOWED_ROUTES = frozenset({("POST", f"{API_PREFIX}/ingest")})


def allowed_roles_for(method: str, path: str) -> frozenset[Role]:
    """RBAC decision table for API routes (evaluated pre-validation)."""
    if (method.upper(), path) in SERVICE_ALLOWED_ROUTES:
        return frozenset({Role.USER, Role.SERVICE_ACCOUNT})
    return frozenset({Role.USER})


class RBACMiddleware:
    """Fail-closed credential gate for every ``/api/v1`` route.

    * No credential headers at all → 401 before any route handler runs.
    * Service-token-only requests on user-only routes → 403.
    * The credential kind is recorded on ``scope["state"]["auth_kind"]``
      for downstream dependencies/diagnostics.

    Pure ASGI (no BaseHTTPMiddleware) so SSE streaming responses keep
    their disconnect semantics. Full signature/audience/issuer validation
    still happens in the auth dependencies — a forged token gets past
    this layer only to be rejected with 401 there.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "GET")

        # CORS preflight is answered by CORSMiddleware without credentials.
        # No development bypass: the gate stays fail-closed in every
        # environment; development identities still pass because
        # detect_auth_kind classifies the X-Dev-User header (development
        # only) as a credential and the auth dependency resolves it.
        if method == "OPTIONS" or path in PUBLIC_PATHS or not path.startswith(API_PREFIX):
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        kind = detect_auth_kind(headers)
        if kind is AuthKind.NONE:
            logger.warning("rbac_no_credentials", method=method, path=path)
            response = JSONResponse(
                status_code=401,
                content={"detail": "Authentication required"},
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        if kind is AuthKind.SERVICE and Role.SERVICE_ACCOUNT not in allowed_roles_for(method, path):
            logger.warning("rbac_service_token_denied", method=method, path=path)
            response = JSONResponse(
                status_code=403, content={"detail": "Access denied"}
            )
            await response(scope, receive, send)
            return

        scope.setdefault("state", {})["auth_kind"] = kind.value
        await self.app(scope, receive, send)


def auth_kind_of(request: Request) -> AuthKind:
    """Credential kind recorded by :class:`RBACMiddleware` (NONE if the
    middleware was bypassed, e.g. public routes)."""
    raw = getattr(request.state, "auth_kind", None)
    try:
        return AuthKind(raw) if raw else AuthKind.NONE
    except ValueError:
        return AuthKind.NONE


# ── Security headers ─────────────────────────────────────────────────────────

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "X-XSS-Protection": "1; mode=block",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "Content-Security-Policy": "default-src 'self'",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "geolocation=(), microphone=()",
    "Cache-Control": "no-store",  # answers and eval data are tenant-private
}

#: Headers that advertise the stack — stripped from every response.
_STRIP_HEADERS = ("server", "x-powered-by")


class SecurityHeadersMiddleware:
    """Attach the hardening header set to every response — including auth
    rejections produced by :class:`RBACMiddleware` when mounted outside
    it. Pure ASGI so SSE frames pass through unbuffered."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.update(SECURITY_HEADERS)
                for name in _STRIP_HEADERS:
                    if name in headers:  # case-insensitive containment
                        del headers[name]
            await send(message)

        await self.app(scope, receive, send_with_headers)
