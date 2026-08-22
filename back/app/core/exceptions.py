"""Global exception handlers — ACCT-03 (VS-1).

Contract for every error response:
    * No stack trace, no internal field paths, no SQL ever reaches the client.
    * Ollama timeouts map to 503 + ``retry_after`` and must respond promptly
      (NFR-4.3: never hang the connection).
    * Unhandled errors are logged server-side with type only — never
      ``exc.args`` (may contain SQL with user data).
"""

from __future__ import annotations

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .logging import get_structured_logger

logger = get_structured_logger("app.exceptions")


def register_exception_handlers(app: FastAPI) -> None:
    """Attach all global handlers. Called once from ``main.create_app``."""

    @app.exception_handler(StarletteHTTPException)
    async def http_exception(request: Request, exc: StarletteHTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": str(exc.detail)},
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Never return exc.errors() — may expose internal model field paths.
        logger.warning("request_validation_failed", path=request.url.path)
        return JSONResponse(
            status_code=422, content={"detail": "Invalid request parameters"}
        )

    @app.exception_handler(httpx.TimeoutException)
    async def ollama_timeout(request: Request, exc: httpx.TimeoutException):
        logger.warning("ollama_timeout", path=request.url.path)
        return JSONResponse(
            status_code=503,
            content={
                "detail": "AI service temporarily unavailable",
                "retry_after": 5,
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception(request: Request, exc: Exception):
        logger.error(
            "unhandled_exception",
            path=request.url.path,
            error_type=type(exc).__name__,
            # Never log exc.args — may contain SQL or user data.
        )
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})
