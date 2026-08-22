"""Async engine and session factory — ACCT-03 (VS-1).

The engine is created lazily on first use so importing the app shell never
requires a live ``DATABASE_URL`` (unit tests, schema generation). The async
engine is process-wide and pooled; per-request sessions come from
:func:`get_session_factory` and are handed to routes via the dependency in
``app.core.dependencies`` — routes never open sessions themselves.
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from .config import settings

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    """Process-wide async engine singleton (lazy — first call creates it).

    Pool is sized for the 50-concurrent-user load target (Task 8):
    ``pool_size + max_overflow`` stays below Fly Postgres' connection cap,
    ``pool_recycle`` retires connections before the server drops idle ones,
    and ``pool_pre_ping`` silently replaces dead connections. ``echo`` must
    stay False — SQL logging would carry user data (PII rule).
    """
    global _engine
    if _engine is None:
        _engine = create_async_engine(
            settings.DATABASE_URL,
            pool_size=settings.DB_POOL_SIZE,
            max_overflow=settings.DB_MAX_OVERFLOW,
            pool_timeout=settings.DB_POOL_TIMEOUT,
            pool_recycle=settings.DB_POOL_RECYCLE,
            pool_pre_ping=True,   # drop dead pooled connections silently
            connect_args={
                # Hard ceiling on any single statement — a runaway query must
                # never hold a pooled connection past the request budget.
                "command_timeout": 30,
                # Reuse prepared statements for the repository's hot queries.
                "statement_cache_size": 100,
                # JIT compilation hurts short OLTP queries more than it helps.
                "server_settings": {"jit": "off"},
            },
            echo=False,           # NEVER True — SQL carries user data
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Session factory bound to the engine singleton."""
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            get_engine(), class_=AsyncSession, expire_on_commit=False
        )
    return _session_factory


async def check_db() -> bool:
    """Readiness probe — True when a round-trip ``SELECT 1`` succeeds."""
    try:
        async with get_engine().connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


async def dispose_engine() -> None:
    """Shutdown hook — releases pooled connections cleanly."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None
