"""Structured JSON logging — ACCT-03 (VS-1), NFR-2.7.

Single-line JSON records to stdout (Fly.io captures stdout; no file
logging). Extra fields passed via ``logger.info("event", key=val)`` are
merged into the record. Fields on :data:`JSONFormatter.NEVER_LOG` are
masked unconditionally — query text, tokens and identity data must never
reach the log stream (PII rule: only user_id UUIDs are loggable).
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import MutableMapping
from datetime import datetime, timezone

#: Reserved LogRecord attributes — anything else in ``record.__dict__`` is a
#: structured field passed by the caller and gets serialised.
_RESERVED = (
    set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__)
    | {"message", "asctime", "taskName"}
)


class JSONFormatter(logging.Formatter):
    """PII-safe single-line JSON log records."""

    #: Field names that are ALWAYS masked, regardless of origin.
    NEVER_LOG = {
        "password", "token", "secret", "jwt", "authorization",
        "email", "query_text", "answer_text", "query", "answer",
    }

    def format(self, record: logging.LogRecord) -> str:
        log = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "msg": record.getMessage(),
            "logger": record.name,
        }
        if record.exc_info:
            # Server-side traceback only — formatted text never contains the
            # request body, so no PII path into the log stream.
            log["exc_info"] = self.formatException(record.exc_info)
        for key, value in record.__dict__.items():
            if key in _RESERVED:
                continue
            log[key] = "****" if key in self.NEVER_LOG else value
        return json.dumps(log, default=str, ensure_ascii=False)


class StructuredLogger(logging.LoggerAdapter):
    """Call-style structured logging: ``logger.info("event", key=val)``.

    Keyword arguments become structured fields on the LogRecord and are
    serialised by :class:`JSONFormatter` (masking rules apply there).
    """

    def process(self, msg: object, kwargs: MutableMapping[str, object]):
        exc_info = kwargs.pop("exc_info", None)
        stack_info = kwargs.pop("stack_info", False)
        stacklevel = kwargs.pop("stacklevel", 1)
        extra = dict(self.extra)
        extra.update(kwargs.pop("extra", None) or {})
        extra.update(kwargs)  # remaining kwargs are structured fields
        return msg, {
            "exc_info": exc_info,
            "stack_info": stack_info,
            "stacklevel": stacklevel + 1,
            "extra": extra,
        }


def get_structured_logger(name: str) -> logging.Logger:
    """Structured-field logger for any module: ``log.info("event", key=val)``."""
    return StructuredLogger(logging.getLogger(name), {})


def configure_logging(level: str | None = None) -> logging.Logger:
    """Install the JSON handler on the root logger; returns the app logger."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel((level or "INFO").upper())
    return StructuredLogger(logging.getLogger("app"), {})
