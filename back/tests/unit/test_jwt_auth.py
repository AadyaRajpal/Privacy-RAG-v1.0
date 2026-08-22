"""Cloudflare Access JWT + service-token validation unit tests — ACCT-06 (Task 7).

A throwaway RS256 keypair is generated per module and published into the
JWKS cache exactly as CF's ``/cdn-cgi/access/certs`` endpoint would, so the
real ``validate_cf_jwt`` code path runs without any network access.
"""

from __future__ import annotations

import base64
import time
import uuid as uuid_lib
from unittest.mock import MagicMock

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from jose import jwt as jose_jwt

import app.auth.jwt as jwt_module
from app.auth.jwt import (
    AuthError,
    _dev_bypass_user,
    authenticate_request,
    hash_service_secret,
    validate_cf_jwt,
    validate_service_token,
)
from app.auth.security import (
    CF_CLIENT_ID_HEADER,
    CF_CLIENT_SECRET_HEADER,
    CF_JWT_HEADER,
    DEV_USER_HEADER,
)
from app.core.config import settings

KID = "test-key-1"
PRIVATE_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PRIVATE_PEM = PRIVATE_KEY.private_bytes(
    serialization.Encoding.PEM,
    serialization.PrivateFormat.PKCS8,
    serialization.NoEncryption(),
)


def _b64uint(value: int) -> str:
    raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _public_jwk() -> dict:
    numbers = PRIVATE_KEY.public_key().public_numbers()
    return {
        "kty": "RSA",
        "kid": KID,
        "use": "sig",
        "alg": "RS256",
        "n": _b64uint(numbers.n),
        "e": _b64uint(numbers.e),
    }


def make_token(
    *,
    kid: str = KID,
    email: str | None = "user@test.local",
    aud: str | None = None,
    iss: str | None = None,
    exp_offset: int = 300,
    algorithm: str = "RS256",
    key=None,
) -> str:
    now = int(time.time())
    claims = {
        "exp": now + exp_offset,
        "iat": now,
        "aud": aud or settings.CF_ACCESS_AUD,
        "iss": iss or f"https://{settings.CF_ACCESS_TEAM_DOMAIN}",
        "sub": str(uuid_lib.uuid4()),
    }
    if email is not None:
        claims["email"] = email
    return jose_jwt.encode(
        claims,
        key or PRIVATE_PEM,
        algorithm=algorithm,
        headers={"kid": kid},
    )


@pytest.fixture(autouse=True)
def seeded_jwks_cache():
    """Seed the module cache as if CF's JWKS endpoint had been fetched."""
    jwt_module._jwks_cache = {KID: _public_jwk()}
    jwt_module._jwks_fetched_at = time.time()
    yield
    jwt_module.invalidate_jwks_cache()


# ── validate_cf_jwt ──────────────────────────────────────────────────────────

async def test_valid_token_returns_claims():
    claims = await validate_cf_jwt(make_token())
    assert claims["email"] == "user@test.local"
    assert claims["aud"] == settings.CF_ACCESS_AUD


async def test_expired_token_rejected():
    with pytest.raises(AuthError, match="expired"):
        await validate_cf_jwt(make_token(exp_offset=-60))


async def test_wrong_audience_rejected():
    with pytest.raises(AuthError):
        await validate_cf_jwt(make_token(aud="someone-elses-aud"))


async def test_wrong_issuer_rejected():
    with pytest.raises(AuthError):
        await validate_cf_jwt(make_token(iss="https://evil.example.com"))


async def test_missing_email_claim_rejected():
    with pytest.raises(AuthError, match="email"):
        await validate_cf_jwt(make_token(email=None))


async def test_malformed_token_rejected():
    with pytest.raises(AuthError, match="Malformed"):
        await validate_cf_jwt("not-a-jwt")


async def test_unknown_kid_rejected_without_refresh_inside_grace():
    with pytest.raises(AuthError, match="Unknown key"):
        await validate_cf_jwt(make_token(kid="rotated-key"))


async def test_hmac_algorithm_rejected():
    """RS256-only allowlist: an HS256 token must never validate."""
    forged = jose_jwt.encode(
        {
            "exp": int(time.time()) + 300,
            "aud": settings.CF_ACCESS_AUD,
            "iss": f"https://{settings.CF_ACCESS_TEAM_DOMAIN}",
            "email": "attacker@test.local",
        },
        "shared-secret",
        algorithm="HS256",
        headers={"kid": KID},
    )
    with pytest.raises(AuthError):
        await validate_cf_jwt(forged)


async def test_tampered_signature_rejected():
    token = make_token()
    header, payload, signature = token.split(".")
    tampered = ".".join([header, payload, signature[:-6] + "AAAAAA"])
    with pytest.raises(AuthError):
        await validate_cf_jwt(tampered)


# ── Service tokens ───────────────────────────────────────────────────────────

def test_hash_service_secret_is_deterministic_sha256():
    digest = hash_service_secret("client-secret-value")
    assert digest == hash_service_secret("client-secret-value")
    assert digest != hash_service_secret("other-secret")
    assert len(digest) == 64


class _FakeFactory:
    def __init__(self, session):
        self._session = session

    def __call__(self):
        return self._session


class _FakeSession:
    def __init__(self, row):
        self._row = row

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, stmt, params=None):
        result = MagicMock()
        result.mappings.return_value.first.return_value = self._row
        return result


async def test_validate_service_token_unknown_account(monkeypatch):
    monkeypatch.setattr(jwt_module, "get_session_factory", lambda: _FakeFactory(_FakeSession(None)))
    with pytest.raises(AuthError, match="Unknown service account"):
        await validate_service_token("client-id", "client-secret")


async def test_validate_service_token_accepts_matching_secret(monkeypatch):
    user_id = uuid_lib.uuid4()
    row = {
        "user_id": user_id,
        "email": "svc@test.local",
        "client_secret_hash": hash_service_secret("correct-secret"),
    }
    monkeypatch.setattr(jwt_module, "get_session_factory", lambda: _FakeFactory(_FakeSession(row)))
    user = await validate_service_token("client-id", "correct-secret")
    assert user.user_id == str(user_id)
    assert user.is_service_account is True


async def test_validate_service_token_rejects_wrong_secret(monkeypatch):
    row = {
        "user_id": uuid_lib.uuid4(),
        "email": "svc@test.local",
        "client_secret_hash": hash_service_secret("correct-secret"),
    }
    monkeypatch.setattr(jwt_module, "get_session_factory", lambda: _FakeFactory(_FakeSession(row)))
    with pytest.raises(AuthError, match="Invalid service token"):
        await validate_service_token("client-id", "wrong-secret")


# ── Dev bypass identity ──────────────────────────────────────────────────────

def test_dev_bypass_maps_email_to_deterministic_uuid():
    first = _dev_bypass_user("tester@example.com")
    second = _dev_bypass_user("tester@example.com")
    assert first.user_id == second.user_id
    uuid_lib.UUID(first.user_id)  # valid UUID
    assert first.email == "tester@example.com"


def test_dev_bypass_passes_through_existing_uuid():
    uid = str(uuid_lib.uuid4())
    user = _dev_bypass_user(uid)
    assert user.user_id == uid


# ── authenticate_request routing ─────────────────────────────────────────────

def make_request(headers: dict):
    from starlette.requests import Request

    raw_headers = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/v1/query",
        "headers": raw_headers,
        "query_string": b"",
    }
    return Request(scope)


async def test_authenticate_without_credentials_raises_401():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        await authenticate_request(make_request({}))
    assert exc_info.value.status_code == 401
    assert exc_info.value.headers["WWW-Authenticate"] == "Bearer"


async def test_authenticate_dev_header_in_development():
    user = await authenticate_request(
        make_request({DEV_USER_HEADER: "alice@test.local"})
    )
    assert user.email == "alice@test.local"
    assert user.is_service_account is False


async def test_authenticate_service_headers_route_to_service_validation(monkeypatch):
    recorded = {}

    async def fake_validate(client_id, client_secret):
        recorded["client_id"] = client_id
        from app.database.repository import AuthenticatedUser

        return AuthenticatedUser(
            user_id=str(uuid_lib.uuid4()), email="svc@test.local", is_service_account=True
        )

    monkeypatch.setattr(jwt_module, "validate_service_token", fake_validate)
    user = await authenticate_request(
        make_request(
            {
                CF_CLIENT_ID_HEADER: "id-1",
                CF_CLIENT_SECRET_HEADER: "secret-1",
            }
        )
    )
    assert user.is_service_account is True
    assert recorded["client_id"] == "id-1"


async def test_authenticate_invalid_service_token_is_401(monkeypatch):
    from fastapi import HTTPException

    async def failing_validate(client_id, client_secret):
        raise AuthError("Invalid service token")

    monkeypatch.setattr(jwt_module, "validate_service_token", failing_validate)
    with pytest.raises(HTTPException) as exc_info:
        await authenticate_request(
            make_request(
                {
                    CF_CLIENT_ID_HEADER: "id-1",
                    CF_CLIENT_SECRET_HEADER: "bad",
                }
            )
        )
    assert exc_info.value.status_code == 401


async def test_authenticate_jwt_path_upserts_user(monkeypatch):
    """Valid JWT → user row upserted by email, never by token content."""
    from app.database.repository import AuthenticatedUser

    upserted: list[str] = []

    async def fake_upsert(email):
        upserted.append(email)
        return AuthenticatedUser(user_id=str(uuid_lib.uuid4()), email=email)

    monkeypatch.setattr(jwt_module, "_get_or_create_user", fake_upsert)
    user = await authenticate_request(
        make_request({CF_JWT_HEADER: make_token(email="bob@test.local")})
    )
    assert user.email == "bob@test.local"
    assert upserted == ["bob@test.local"]


async def test_authenticate_invalid_jwt_is_401_without_leaking_token():
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        await authenticate_request(
            make_request({CF_JWT_HEADER: make_token(exp_offset=-60)})
        )
    assert exc_info.value.status_code == 401
    assert "Authentication failed" in str(exc_info.value.detail)
