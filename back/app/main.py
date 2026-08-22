"""FastAPI application shell — ACCT-03 (VS-1), routes wired Day 2 Task 4.

Assembly order matters and is fixed:
    1. structured JSON logging (PII-safe, stdout only)
    2. CORS — configured origins only, never wildcard
    3. request-id / access-log middleware (method, path, status, duration_ms;
       never headers, never the body)
    4. global exception handlers (no stack trace to clients)
    5. unauthenticated health endpoints (/healthz, /readyz)
    6. the contract router under /api/v1

Startup budget NFR-1.8 (< 5s): nothing in the lifespan blocks on Ollama or
the DB — readiness is reported by /readyz, not by delaying boot.
"""

from __future__ import annotations

import time
import uuid as uuid_lib
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from app.api.router import router as api_router
from app.auth.security import RBACMiddleware, SecurityHeadersMiddleware
from app.core.config import settings
from app.core.db import check_db, dispose_engine
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.core.metrics import (
    CONTENT_TYPE_LATEST,
    MetricsMiddleware,
    generate_latest,
)
from app.middleware.activity import ActivityTrackingMiddleware

logger = configure_logging(settings.LOG_LEVEL)

APP_VERSION = "1.0.0"

try:  # Machine-readable contract (PM-owned) is the source of truth.
    from shared.contracts.shared_schemas import (  # type: ignore[import-not-found]
        HealthResponse,
        ReadyResponse,
    )
except ImportError:  # pragma: no cover — fallback until shared package is on sys.path
    from typing import Literal

    class HealthResponse(BaseModel):  # type: ignore[no-redef]
        status: Literal["ok", "degraded", "down"]

    class ReadyResponse(BaseModel):  # type: ignore[no-redef]
        status: Literal["ok", "degraded", "unhealthy"]
        db: Literal["ok", "down"]
        ollama: Literal["ok", "pending", "down"]


# ── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("startup", version=APP_VERSION, environment=settings.ENVIRONMENT)
    yield
    await dispose_engine()
    logger.info("shutdown")


# ── App factory ──────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    is_dev = settings.ENVIRONMENT == "development"
    app = FastAPI(
        title="Privacy-Optimised RAG API",
        version=APP_VERSION,
        docs_url="/docs" if is_dev else None,   # hide Swagger in production
        redoc_url="/redoc" if is_dev else None,
        lifespan=lifespan,
    )

    # CORS — exact configured origins only; never wildcard.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=False,                # auth rides on CF headers, not cookies
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "CF-Access-JWT-Assertion", "X-Dev-User"],
    )

    # Access log with request-id correlation. PII-safe: method/path/status/
    # duration only — headers carry JWTs and the body carries user content.
    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        request_id = uuid_lib.uuid4().hex[:8]
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=round(duration_ms, 1),
            request_id=request_id,
        )
        response.headers["X-Request-ID"] = request_id
        return response

    # V3 L13: activity tracking on the billable routes. Added before the
    # RBAC/security layers so it sits INSIDE them — rejected requests never
    # reach it, and its latency covers the full route + stream lifetime.
    app.add_middleware(ActivityTrackingMiddleware)

    # ACCT-06 (VS-4): fail-closed RBAC gate (no credentials → 401 before
    # any route handler; service tokens only on service-allowed routes),
    # wrapped by the security-headers layer so rejections are hardened too.
    app.add_middleware(RBACMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)

    # V3 L14: Prometheus request metrics OUTERMOST (added last) so the
    # histogram covers the whole stack and the full SSE body lifetime.
    app.add_middleware(MetricsMiddleware)

    register_exception_handlers(app)

    # ── Health endpoints (no auth) ───────────────────────────────────────────

    @app.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        """Liveness — the process is up. No dependencies are touched."""
        return HealthResponse(status="ok")

    @app.get("/readyz", response_model=ReadyResponse)
    async def readyz() -> JSONResponse:
        """Full readiness — DB + Ollama. Used by Fly.io http_checks.

        The top-level ``status`` rolls the checks up for orchestrators:
        ``ok`` = everything serving, ``degraded`` = DB up but Ollama not
        fully ready, ``unhealthy`` = DB down (503)."""
        db_ok = await check_db()
        ollama_status = await _check_ollama()
        if not db_ok:
            status = "unhealthy"
        elif ollama_status == "ok":
            status = "ok"
        else:
            status = "degraded"
        content = ReadyResponse(
            status=status,
            db="ok" if db_ok else "down",
            ollama=ollama_status,
        )
        return JSONResponse(
            status_code=200 if db_ok else 503, content=_dump(content)
        )

    # ── Prometheus scrape endpoint (V3 L14 — no auth; RBAC skips non-API
    # paths, and the exposition carries no tenant data by construction) ──

    @app.get("/metrics")
    async def metrics() -> Response:
        """Prometheus exposition format; scraped by infra/prometheus."""
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ── Contract routes (Part A registry) ────────────────────────────────────
    app.include_router(api_router)

    return app


def _dump(obj) -> dict:
    """Serialise a pydantic v1/v2 model to a dict."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj.dict()


async def _check_ollama() -> str:
    """``ok`` when the local Ollama answers and both contract models are
    pulled, ``pending`` while models are still downloading, ``down`` when
    the endpoint is unreachable."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
            response.raise_for_status()
        names = " ".join(
            m.get("name", "") for m in response.json().get("models", [])
        )
        if settings.OLLAMA_GEN_MODEL.split(":")[0] in names and (
            settings.OLLAMA_EMBED_MODEL.split(":")[0] in names
        ):
            return "ok"
        return "pending"
    except Exception:
        return "down"


app = create_app()
