"""Application settings — ACCT-03 (VS-1).

Pydantic Settings over environment variables. Required values have NO
defaults on purpose: a missing secret must crash at startup (fast fail),
never degrade silently. ``.env`` is honoured for local development only.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-driven configuration singleton."""

    # ── Required — no defaults, startup fails fast when missing ──────────────
    DATABASE_URL: str  # postgresql+asyncpg://...

    # ── Cloudflare Access (values come from env/secrets) ─────────────────────
    CF_ACCESS_TEAM_DOMAIN: str = ""  # yourteam.cloudflareaccess.com
    CF_ACCESS_AUD: str = ""          # Application Audience tag

    # ── Optional with safe defaults ──────────────────────────────────────────
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_GEN_MODEL: str = "llama3.2:3b"
    OLLAMA_EMBED_MODEL: str = "nomic-embed-text"
    ENVIRONMENT: Literal["development", "production"] = "production"
    ALLOWED_ORIGINS: list[str] = Field(default_factory=list)
    #: Emails allowed to hit admin-only endpoints (V3 L13 chargeback).
    #: Empty list = admin routes deny everyone (fail closed).
    ADMIN_EMAILS: list[str] = Field(default_factory=list)
    LOG_LEVEL: str = "INFO"
    PORT: int = 8000

    #: Root directory that /api/v1/ingest resolves project namespaces against.
    INGEST_BASE_DIR: str = "./data/corpus"

    # ── Performance tuning (Task 8) — sized for 50 concurrent users ─────────
    #: Pool keeps these connections open; overflow borrows up to the cap.
    DB_POOL_SIZE: int = 15
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_TIMEOUT: int = 30    # seconds to wait for a pooled connection
    DB_POOL_RECYCLE: int = 1800  # recycle before Fly Postgres drops idle conns

    #: Hot-question response cache (pass-only, tenant-scoped).
    QUERY_CACHE_TTL_SECONDS: int = 300
    QUERY_CACHE_MAX_ENTRIES: int = 500

    #: Sliding-window rate limits per authenticated user.
    QUERY_RATE_LIMIT_PER_MINUTE: int = 20
    INGEST_RATE_LIMIT_PER_MINUTE: int = 5

    model_config = SettingsConfigDict(
        env_file=".env",           # local dev only — never committed
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


#: Singleton — import this object everywhere.
settings = Settings()
