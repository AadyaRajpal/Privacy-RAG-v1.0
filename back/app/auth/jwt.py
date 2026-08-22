"""Cloudflare Access JWT validation — ACCT-06 (VS-4).

Implements the production body of the authentication dependency:

* JWKS fetch + 6-hour cache (never re-fetched per request; a single
  mid-TTL refresh is permitted when an unknown ``kid`` arrives so CF key
  rotation does not require a restart).
* Full JWT validation: signature against the CF public key, ``exp``,
  ``aud == settings.CF_ACCESS_AUD``, ``iss == https://<team domain>`` and
  the mandatory ``email`` claim. Any failure raises :class:`AuthError`.
* Service-token validation (CLI / automated ingestion) against the
  ``service_accounts`` table provisioned by migration
  ``002_service_accounts``. Secrets are compared in constant time; the
  secret value itself is never logged.
* :func:`authenticate_request` — the dependency body wired into
  ``core.dependencies.get_current_user(_or_service)``.

Privacy (NFR-2.7): only failure reasons and user_id UUIDs are logged —
never the token value, never the email (masked by the JSON formatter).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import time
import uuid as uuid_lib

import httpx
from fastapi import HTTPException, Request
from jose import jwt as jose_jwt
from jose.exceptions import ExpiredSignatureError, JWTClaimsError, JWTError
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from ..core.config import settings
from ..core.db import get_session_factory
from ..core.logging import get_structured_logger
from ..database.repository import Repository
from .security import (
    AuthKind,
    CF_CLIENT_ID_HEADER,
    CF_CLIENT_SECRET_HEADER,
    CF_JWT_HEADER,
    detect_auth_kind,
    dev_identity_from_header,
)

logger = get_structured_logger("app.auth.jwt")

try:  # Machine-readable contract (PM-owned) is the source of truth.
    from shared.contracts.shared_schemas import AuthenticatedUser  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover — fallback until shared package is on sys.path
    class AuthenticatedUser(BaseModel):  # type: ignore[no-redef]
        user_id: str
        email: str
        is_service_account: bool = False


#: JWKS cache lifetime — CF public keys are re-fetched at most every 6h.
JWKS_TTL_SECONDS = 6 * 3600
#: Unknown-kid grace period: one opportunistic refresh is allowed after this
#: many seconds so key rotation takes effect without a process restart.
JWKS_ROTATION_GRACE_SECONDS = 300
#: Only RS256 is accepted — never "none", never HMAC algorithms.
ALLOWED_JWT_ALGORITHMS = ["RS256"]

_jwks_cache: dict[str, dict] = {}
_jwks_fetched_at: float = 0.0
_jwks_lock = asyncio.Lock()


class AuthError(Exception):
    """Internal authentication failure — mapped to HTTP 401 at the boundary.

    The message describes the failure class only; it must never contain the
    token value or any claim carrying user content.
    """


def invalidate_jwks_cache() -> None:
    """Drop the cached CF public keys (tests, forced rotation)."""
    global _jwks_cache, _jwks_fetched_at
    _jwks_cache = {}
    _jwks_fetched_at = 0.0


def _cf_jwks_url() -> str:
    return f"https://{settings.CF_ACCESS_TEAM_DOMAIN}/cdn-cgi/access/certs"


async def _fetch_cf_public_keys(force: bool = False) -> dict[str, dict]:
    """Fetch and cache the Cloudflare Access public keys (JWKS).

    Cached for :data:`JWKS_TTL_SECONDS`; concurrent callers share a single
    fetch via the module lock. Returns a dict keyed by ``kid`` for O(1)
    lookup during validation. Raises :class:`AuthError` when the endpoint
    is unreachable or returns no usable keys.
    """
    global _jwks_cache, _jwks_fetched_at
    now = time.time()
    if not force and _jwks_cache and (now - _jwks_fetched_at) < JWKS_TTL_SECONDS:
        return _jwks_cache

    async with _jwks_lock:
        now = time.time()
        if not force and _jwks_cache and (now - _jwks_fetched_at) < JWKS_TTL_SECONDS:
            return _jwks_cache
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(_cf_jwks_url())
                response.raise_for_status()
                jwks = response.json()
            keys = {
                key["kid"]: key
                for key in jwks.get("keys", [])
                if key.get("kid")
            }
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            logger.warning(
                "cf_jwks_fetch_failed", error_type=type(exc).__name__
            )
            if _jwks_cache:
                # Stale keys beat no keys — keep validating while CF is down.
                return _jwks_cache
            raise AuthError("Identity provider keys unavailable") from None
        if not keys:
            if _jwks_cache:
                return _jwks_cache
            raise AuthError("Identity provider returned no keys")
        _jwks_cache = keys
        _jwks_fetched_at = now
        logger.info("cf_jwks_refreshed", key_count=len(keys))
        return _jwks_cache


def _require_cf_config() -> None:
    if not settings.CF_ACCESS_TEAM_DOMAIN or not settings.CF_ACCESS_AUD:
        raise AuthError("JWT validation is not configured")


async def validate_cf_jwt(token: str) -> dict:
    """Validate a Cloudflare Access JWT and return its claims.

    Checks performed (ALL must pass):
        1. JWT structure parseable
        2. ``kid`` in the header matches a known CF public key
        3. Signature valid against that key (RS256 only)
        4. ``exp`` not elapsed
        5. ``aud == settings.CF_ACCESS_AUD``
        6. ``iss == https://<CF_ACCESS_TEAM_DOMAIN>``
        7. ``email`` claim present and non-empty

    Raises :class:`AuthError` for any failure. On an unknown ``kid`` the
    JWKS cache gets one refresh attempt (key rotation) before failing.
    """
    _require_cf_config()
    try:
        header = jose_jwt.get_unverified_header(token)
    except JWTError:
        raise AuthError("Malformed token") from None
    kid = header.get("kid")

    public_keys = await _fetch_cf_public_keys()
    if kid not in public_keys:
        # CF may have rotated keys — one opportunistic refresh (rate-limited
        # by the grace window) before declaring the token forged.
        if time.time() - _jwks_fetched_at > JWKS_ROTATION_GRACE_SECONDS:
            public_keys = await _fetch_cf_public_keys(force=True)
        if kid not in public_keys:
            raise AuthError("Unknown key ID")

    expected_issuer = f"https://{settings.CF_ACCESS_TEAM_DOMAIN}"
    try:
        payload = jose_jwt.decode(
            token,
            key=public_keys[kid],
            algorithms=ALLOWED_JWT_ALGORITHMS,
            audience=settings.CF_ACCESS_AUD,
            issuer=expected_issuer,
            options={
                "verify_signature": True,
                "verify_exp": True,
                "verify_aud": True,
                "verify_iss": True,
                "require_exp": True,
            },
        )
    except ExpiredSignatureError:
        raise AuthError("Token expired") from None
    except JWTClaimsError:
        raise AuthError("Invalid token claims") from None
    except JWTError:
        raise AuthError("Token validation failed") from None

    # Belt-and-braces re-checks — decode options must never silently degrade.
    aud = payload.get("aud")
    auds = aud if isinstance(aud, list) else [aud]
    if settings.CF_ACCESS_AUD not in auds:
        raise AuthError("Invalid token audience")
    if payload.get("iss") != expected_issuer:
        raise AuthError("Invalid token issuer")
    email = payload.get("email")
    if not email or not isinstance(email, str):
        raise AuthError("Token missing email claim")
    return payload


# ── Service tokens (CLI / automated ingestion) ───────────────────────────────

def hash_service_secret(client_secret: str) -> str:
    """SHA-256 hex digest of a service-token secret.

    CF service secrets are high-entropy random strings, so a fast hash is
    appropriate storage protection; the comparison at validation time is
    constant-time regardless.
    """
    return hashlib.sha256(client_secret.encode("utf-8")).hexdigest()


async def validate_service_token(
    client_id: str, client_secret: str
) -> AuthenticatedUser:
    """Validate a CF Access service token pair against the
    ``service_accounts`` table (migration 002_service_accounts).

    This is the one pre-auth data access that lives outside
    ``Repository``: the request ``DBContext`` does not exist yet (the
    service account's user_id is precisely what is being resolved). The
    query is fully parameterised; the secret is hashed before comparison
    and never logged.
    """
    factory = get_session_factory()
    try:
        async with factory() as session:
            row = (
                await session.execute(
                    text(
                        """
                        SELECT user_id, email, client_secret_hash
                        FROM service_accounts
                        WHERE client_id = :client_id
                        """
                    ),
                    {"client_id": client_id},
                )
            ).mappings().first()
            if row is None:
                raise AuthError("Unknown service account")
            if not hmac.compare_digest(
                hash_service_secret(client_secret),
                str(row["client_secret_hash"]),
            ):
                raise AuthError("Invalid service token")
            return AuthenticatedUser(
                user_id=str(row["user_id"]),
                email=str(row["email"]),
                is_service_account=True,
            )
    except AuthError:
        raise
    except SQLAlchemyError as exc:
        # Table missing (migration not applied) or DB down — never leak SQL.
        logger.warning(
            "service_token_lookup_failed", error_type=type(exc).__name__
        )
        raise AuthError("Service token validation unavailable") from None


# ── User resolution ──────────────────────────────────────────────────────────

async def _get_or_create_user(email: str) -> AuthenticatedUser:
    """UPSERT the users row for a verified email on its own short-lived
    session — the auth dependency resolves before the request DBContext is
    opened (chicken/egg: the DBContext needs the user_id for RLS)."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            user = await Repository(session).get_or_create_user(email)
            await session.commit()
            return user
        except Exception:
            await session.rollback()
            raise


def _dev_bypass_user(dev_user: str) -> AuthenticatedUser:
    """Development-only identity from the ``X-Dev-User`` header value.

    Accepts an existing user UUID (used as-is) or an email-shaped value
    (mapped to a deterministic namespace UUID). Callers must gate this on
    ``ENVIRONMENT=development`` — it is unreachable in production.
    """
    try:
        user_id = str(uuid_lib.UUID(dev_user))
        email = f"{user_id[:8]}@dev.local"
    except ValueError:
        user_id = str(uuid_lib.uuid5(uuid_lib.NAMESPACE_URL, f"dev-user:{dev_user}"))
        email = dev_user
    return AuthenticatedUser(user_id=user_id, email=email, is_service_account=False)


def _unauthenticated(detail: str = "Authentication required") -> HTTPException:
    return HTTPException(
        status_code=401,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def authenticate_request(request: Request) -> AuthenticatedUser:
    """Production authentication flow (the body of ``get_current_user``):

    1. CF Access service token headers → :func:`validate_service_token`
    2. ``CF-Access-JWT-Assertion`` header → :func:`validate_cf_jwt` +
       ``get_or_create_user`` (users upserted on first login, NFR-5.5)
    3. ``X-Dev-User`` header — development environment only
    4. otherwise → HTTP 401

    Missing or invalid credentials fail before any route handler runs.
    """
    kind = detect_auth_kind(request.headers)

    # ── Path A: CF Access service token (CLI / automated ingestion) ────────
    # detect_auth_kind only classifies SERVICE when BOTH headers exist.
    if kind is AuthKind.SERVICE:
        try:
            user = await validate_service_token(
                request.headers.get(CF_CLIENT_ID_HEADER, ""),
                request.headers.get(CF_CLIENT_SECRET_HEADER, ""),
            )
            logger.info("auth_service_ok", user_id=user.user_id)
            return user
        except AuthError as exc:
            logger.warning("auth_failed", reason=str(exc), kind="service")
            raise _unauthenticated("Authentication failed") from None

    # ── Path B: CF Access user JWT ─────────────────────────────────────────
    jwt_token = request.headers.get(CF_JWT_HEADER)
    if jwt_token:
        try:
            payload = await validate_cf_jwt(jwt_token)
            email = str(payload["email"]).strip().lower()
            try:
                user = await _get_or_create_user(email)
            except SQLAlchemyError as exc:
                logger.warning(
                    "user_upsert_failed", error_type=type(exc).__name__
                )
                raise HTTPException(
                    status_code=503,
                    detail="Service temporarily unavailable",
                ) from None
            logger.info("auth_jwt_ok", user_id=user.user_id)
            return user
        except AuthError as exc:
            # Reason only — the token value must never reach the log stream.
            logger.warning("auth_failed", reason=str(exc), kind="jwt")
            raise _unauthenticated("Authentication failed") from None

    # ── Path C: dev bypass (DEVELOPMENT ONLY — environment-gated) ──────────
    if settings.ENVIRONMENT == "development":
        dev_user = dev_identity_from_header(request.headers)
        if dev_user:
            user = _dev_bypass_user(dev_user)
            logger.info("auth_dev_bypass", user_id=user.user_id)
            return user

    # ── Default: 401 ───────────────────────────────────────────────────────
    logger.warning("auth_missing_credentials", path=request.url.path)
    raise _unauthenticated()
