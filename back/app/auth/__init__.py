"""Authentication & tenant isolation — ACCT-06 (VS-4).

``jwt``      — Cloudflare Access JWT validation, service-token checks and
               the production body of the auth dependency.
``security`` — RBAC middleware + role dependencies, security headers and
               tenant row-level-security isolation helpers.
"""

from __future__ import annotations

from .jwt import (
    AuthError,
    authenticate_request,
    invalidate_jwks_cache,
    validate_cf_jwt,
)
from .security import (
    AuthKind,
    RBACMiddleware,
    Role,
    SecurityHeadersMiddleware,
    assert_tenant,
    ensure_role,
    require_role,
    rls_transaction,
    role_of,
)

__all__ = [
    "AuthError",
    "AuthKind",
    "RBACMiddleware",
    "Role",
    "SecurityHeadersMiddleware",
    "assert_tenant",
    "authenticate_request",
    "ensure_role",
    "invalidate_jwks_cache",
    "require_role",
    "rls_transaction",
    "role_of",
    "validate_cf_jwt",
]
