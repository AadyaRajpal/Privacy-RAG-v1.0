"""Structured logging privacy tests — NFR-2.7 (Task 7).

The JSON formatter must mask every field on ``NEVER_LOG`` unconditionally,
so query text, tokens and identity data can never reach the log stream.
"""

from __future__ import annotations

import json
import logging

from app.core.logging import JSONFormatter, StructuredLogger, get_structured_logger


def _format(event: str, **fields) -> dict:
    record = logging.LogRecord(
        name="test", level=logging.INFO, pathname=__file__, lineno=1,
        msg=event, args=(), exc_info=None,
    )
    record.__dict__.update(fields)
    return json.loads(JSONFormatter().format(record))


def test_never_log_fields_are_masked():
    output = _format(
        "query_started",
        query="secret question",
        answer="secret answer",
        token="eyJhbGciOi...",
        password="hunter2",
        email="user@test.local",
        user_id="00000000-0000-0000-0000-000000000001",
    )
    assert output["query"] == "****"
    assert output["answer"] == "****"
    assert output["token"] == "****"
    assert output["password"] == "****"
    assert output["email"] == "****"
    # user_id UUIDs are the only loggable identity field
    assert output["user_id"] == "00000000-0000-0000-0000-000000000001"


def test_non_sensitive_fields_pass_through():
    output = _format("http_request", method="GET", path="/api/v1/wiki", status_code=200)
    assert output["method"] == "GET"
    assert output["status_code"] == 200
    assert output["msg"] == "http_request"


def test_single_line_json_output():
    record = logging.LogRecord(
        name="test", level=logging.INFO, pathname=__file__, lineno=1,
        msg="event", args=(), exc_info=None,
    )
    line = JSONFormatter().format(record)
    assert "\n" not in line
    json.loads(line)  # valid JSON


def test_structured_logger_kwargs_become_fields():
    logger = get_structured_logger("tests.structured")
    assert isinstance(logger, StructuredLogger)
    msg, kwargs = logger.process("event", {"extra": None, "duration_ms": 12.5})
    assert msg == "event"
    assert kwargs["extra"]["duration_ms"] == 12.5


def test_jwt_field_masked_regardless_of_origin():
    """Even an accidental ``jwt=`` kwarg must never be serialised."""
    output = _format("auth_ok", jwt="full-assertion-value")
    assert output["jwt"] == "****"
    assert "full-assertion-value" not in json.dumps(output)
