"""RBAC middleware, security headers and tenant-guard unit tests — ACCT-06 (Task 7).

The middleware is exercised as pure ASGI: a probe inner app records whether
the request reached the route layer, so fail-closed behaviour is asserted
without any HTTP server.
"""

from __future__ import annotations

import json

import pytest
from fastapi import HTTPException
from starlette.responses import JSONResponse

from app.auth.security import (
    CF_CLIENT_ID_HEADER,
    CF_CLIENT_SECRET_HEADER,
    CF_JWT_HEADER,
    DEV_USER_HEADER,
    SECURITY_HEADERS,
    AuthKind,
    RBACMiddleware,
    Role,
    SecurityHeadersMiddleware,
    allowed_roles_for,
    assert_rls_applied,
    assert_tenant,
    detect_auth_kind,
    ensure_role,
)
from app.database.repository import AuthenticatedUser
from tests.fakes import USER_A, USER_B

AUTHENTICATED_USER = AuthenticatedUser


SERVICE_HEADERS = {CF_CLIENT_ID_HEADER: "id", CF_CLIENT_SECRET_HEADER: "secret"}
JWT_HEADERS = {CF_JWT_HEADER: "header.payload.signature"}


async def _drive(middleware_cls, path, method="POST", headers=None, inner_headers=None):
    """Run one request through the middleware against a recording inner app."""
    reached = {"value": False, "state": None}

    async def inner_app(scope, receive, send):
        reached["value"] = True
        reached["state"] = scope.get("state")
        response = JSONResponse({"ok": True}, headers=inner_headers or {})
        await response(scope, receive, send)

    middleware = middleware_cls(inner_app)
    raw_headers = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    scope = {"type": "http", "method": method, "path": path, "headers": raw_headers}
    messages: list[dict] = []

    async def send(message):
        messages.append(message)

    async def receive():
        return {"type": "http.request", "body": b""}

    await middleware(scope, receive, send)

    start = next(m for m in messages if m["type"] == "http.response.start")
    body = b"".join(
        m.get("body", b"") for m in messages if m["type"] == "http.response.body"
    )
    header_map = {k.decode().lower(): v.decode() for k, v in start["headers"]}
    return {
        "status": start["status"],
        "headers": header_map,
        "body": json.loads(body) if body else {},
        "reached": reached["value"],
        "state": reached["state"],
    }


# ── RBAC gate ────────────────────────────────────────────────────────────────

async def test_no_credentials_rejected_before_route_handler():
    result = await _drive(RBACMiddleware, "/api/v1/query")
    assert result["status"] == 401
    assert result["reached"] is False
    assert result["headers"]["www-authenticate"] == "Bearer"
    assert result["body"]["detail"] == "Authentication required"


async def test_public_paths_bypass_auth():
    for path in ("/healthz", "/readyz"):
        result = await _drive(RBACMiddleware, path, method="GET")
        assert result["status"] == 200
        assert result["reached"] is True


async def test_non_api_paths_bypass_auth():
    result = await _drive(RBACMiddleware, "/docs", method="GET")
    assert result["reached"] is True


async def test_options_preflight_bypasses_auth():
    result = await _drive(RBACMiddleware, "/api/v1/query", method="OPTIONS")
    assert result["reached"] is True


async def test_service_token_denied_on_user_only_route():
    result = await _drive(RBACMiddleware, "/api/v1/query", headers=SERVICE_HEADERS)
    assert result["status"] == 403
    assert result["reached"] is False
    assert result["body"]["detail"] == "Access denied"


async def test_service_token_allowed_on_ingest_route():
    result = await _drive(RBACMiddleware, "/api/v1/ingest", headers=SERVICE_HEADERS)
    assert result["status"] == 200
    assert result["reached"] is True
    assert result["state"]["auth_kind"] == AuthKind.SERVICE.value


async def test_jwt_header_admitted_and_kind_recorded():
    result = await _drive(RBACMiddleware, "/api/v1/query", headers=JWT_HEADERS)
    assert result["reached"] is True
    assert result["state"]["auth_kind"] == AuthKind.JWT.value


async def test_dev_header_admitted_only_in_development():
    result = await _drive(
        RBACMiddleware, "/api/v1/query", headers={DEV_USER_HEADER: "dev@test.local"}
    )
    # tests run with ENVIRONMENT=development (tests/conftest.py)
    assert result["reached"] is True
    assert result["state"]["auth_kind"] == AuthKind.DEV.value


# ── RBAC decision table & roles ──────────────────────────────────────────────

def test_allowed_roles_table():
    assert Role.SERVICE_ACCOUNT in allowed_roles_for("POST", "/api/v1/ingest")
    assert allowed_roles_for("POST", "/api/v1/query") == frozenset({Role.USER})
    assert allowed_roles_for("GET", "/api/v1/wiki/x") == frozenset({Role.USER})


def test_detect_auth_kind_priority_jwt_over_service():
    from starlette.datastructures import Headers

    merged = Headers(raw=[(k.lower().encode(), v.encode()) for k, v in {**SERVICE_HEADERS, **JWT_HEADERS}.items()])
    assert detect_auth_kind(merged) is AuthKind.JWT
    service_only = Headers(raw=[(k.lower().encode(), v.encode()) for k, v in SERVICE_HEADERS.items()])
    assert detect_auth_kind(service_only) is AuthKind.SERVICE
    assert detect_auth_kind(Headers(raw=[])) is AuthKind.NONE


def test_ensure_role_denies_service_account_on_user_routes():
    service_user = AUTHENTICATED_USER(
        user_id=USER_A, email="svc@test.local", is_service_account=True
    )
    with pytest.raises(HTTPException) as exc_info:
        ensure_role(service_user, Role.USER)
    assert exc_info.value.status_code == 403


def test_ensure_role_passes_matching_role():
    human = AUTHENTICATED_USER(user_id=USER_A, email="user@test.local")
    assert ensure_role(human, Role.USER) is human


# ── Tenant guards ────────────────────────────────────────────────────────────

def test_assert_tenant_allows_owner():
    assert_tenant(USER_A, USER_A) is None


def test_assert_tenant_cross_user_access_is_404():
    with pytest.raises(HTTPException) as exc_info:
        assert_tenant(USER_A, USER_B)
    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Resource not found"


def test_assert_tenant_none_owner_is_denied():
    with pytest.raises(HTTPException):
        assert_tenant(None, USER_A)


def test_assert_rls_applied_mismatch_fails_closed_with_500():
    with pytest.raises(HTTPException) as exc_info:
        assert_rls_applied(USER_A, USER_B)
    assert exc_info.value.status_code == 500
    assert exc_info.value.detail == "Internal server error"


def test_assert_rls_applied_accepts_matching_context():
    assert_rls_applied(USER_A, USER_A) is None


# ── Security headers ─────────────────────────────────────────────────────────

async def test_security_headers_attached_to_every_response():
    result = await _drive(SecurityHeadersMiddleware, "/api/v1/query")
    for name, value in SECURITY_HEADERS.items():
        assert result["headers"][name.lower()] == value


async def test_security_headers_strips_server_advertisement():
    result = await _drive(
        SecurityHeadersMiddleware,
        "/api/v1/query",
        inner_headers={"server": "uvicorn", "X-Powered-By": "FastAPI"},
    )
    assert "server" not in result["headers"]
    assert "x-powered-by" not in result["headers"]
    assert result["headers"]["x-content-type-options"] == "nosniff"


async def test_rbac_rejections_are_hardened_too():
    """SecurityHeadersMiddleware mounted outside RBACMiddleware must harden
    401/403 responses as well."""
    reached = {"value": False}

    async def inner(scope, receive, send):
        reached["value"] = True
        await JSONResponse({"ok": True})(scope, receive, send)

    stack = SecurityHeadersMiddleware(RBACMiddleware(inner))
    messages: list[dict] = []

    async def send(message):
        messages.append(message)

    async def receive():
        return {"type": "http.request", "body": b""}

    await stack({"type": "http", "method": "POST", "path": "/api/v1/query", "headers": []}, receive, send)
    start = next(m for m in messages if m["type"] == "http.response.start")
    header_map = {k.decode().lower(): v.decode() for k, v in start["headers"]}
    assert start["status"] == 401
    assert header_map["x-frame-options"] == "DENY"
    assert header_map["cache-control"] == "no-store"
    assert reached["value"] is False
