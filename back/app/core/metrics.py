"""Prometheus metrics — V3 Layer 14.

Every metric the Grafana dashboards and alert rules consume:

* HTTP request count/latency (per method/route/status)
* query TTFT (time to first streamed token — the p95 < 1.5s SLO)
* generated tokens per model (chargeback cross-check for L13)
* embedding + Ollama call latency (local model response times)
* eval score distributions + hallucination block rate
* ingestion chunk throughput

Cardinality guard: the route label is normalised through
:func:`route_label` — UUID-bearing paths collapse to a template so the
label set stays bounded no matter how many pages/sessions exist.

Privacy: metric labels carry methods, route templates, model names and
status codes only — never user ids, queries or answer content.
"""

from __future__ import annotations

import time

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)
from starlette.types import ASGIApp, Receive, Scope, Send

__all__ = [
    "CONTENT_TYPE_LATEST",
    "EMBEDDING_DURATION_SECONDS",
    "EVAL_SCORE",
    "HALLUCINATION_BLOCKS_TOTAL",
    "HTTP_REQUEST_DURATION_SECONDS",
    "HTTP_REQUESTS_TOTAL",
    "INGEST_CHUNKS_TOTAL",
    "MetricsMiddleware",
    "OLLAMA_REQUEST_DURATION_SECONDS",
    "QUERY_RESULTS_TOTAL",
    "QUERY_TTFT_SECONDS",
    "TOKENS_GENERATED_TOTAL",
    "generate_latest",
    "route_label",
]

# ── Metric definitions ───────────────────────────────────────────────────────

HTTP_REQUESTS_TOTAL = Counter(
    "app_http_requests_total",
    "HTTP requests served by the backend.",
    ["method", "route", "status"],
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "app_http_request_duration_seconds",
    "End-to-end request latency including SSE streaming.",
    ["method", "route"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 120.0),
)

#: The TTFT SLO (p95 < 1.5s) is enforced by alert_rules.yml over this.
QUERY_TTFT_SECONDS = Histogram(
    "app_query_ttft_seconds",
    "Query time-to-first-token: run start to the first streamed token.",
    buckets=(0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0),
)

TOKENS_GENERATED_TOTAL = Counter(
    "app_tokens_generated_total",
    "Tokens produced by the L6 router's generation chain, per model.",
    ["model"],
)

EMBEDDING_DURATION_SECONDS = Histogram(
    "app_embedding_duration_seconds",
    "Latency of one embedding call (local Ollama nomic-embed-text).",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
OLLAMA_REQUEST_DURATION_SECONDS = Histogram(
    "app_ollama_request_duration_seconds",
    "Raw Ollama HTTP call latency by endpoint.",
    ["endpoint"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 60.0, 300.0),
)

EVAL_SCORE = Histogram(
    "app_eval_score",
    "L12 quality-gate score distribution per metric (0..1).",
    ["metric"],
    buckets=tuple(round(i / 10, 1) for i in range(11)),
)
QUERY_RESULTS_TOTAL = Counter(
    "app_query_results_total",
    "Quality-gate verdicts per scored answer.",
    ["result"],
)
HALLUCINATION_BLOCKS_TOTAL = Counter(
    "app_hallucination_blocks_total",
    "Answers withheld by the hallucination guard (alert input).",
)

INGEST_CHUNKS_TOTAL = Counter(
    "app_ingest_chunks_total",
    "Chunks embedded and stored by the ingestion pipeline.",
)

# ── Route label normalisation (cardinality guard) ────────────────────────────

_KNOWN_ROUTES = frozenset(
    {
        "/api/v1/query",
        "/api/v1/ingest",
        "/api/v1/lint",
        "/api/v1/wiki",
        "/api/v1/wiki/index",
        "/api/v1/wiki/log",
        "/api/v1/eval/trends",
        "/healthz",
        "/readyz",
        "/metrics",
    }
)
_PREFIX_TEMPLATES = (
    ("/api/v1/wiki/", "/api/v1/wiki/{page_id}"),
    ("/api/v1/sessions/", "/api/v1/sessions/{session_id}"),
    ("/api/v1/eval/query/", "/api/v1/eval/query/{query_id}"),
)


def route_label(path: str) -> str:
    """Bounded label for the request path — exact for known routes, a
    template for UUID-bearing routes, ``other`` for everything else."""
    if path in _KNOWN_ROUTES:
        return path
    for prefix, template in _PREFIX_TEMPLATES:
        if path.startswith(prefix):
            return template
    return "other"


# ── Request middleware ───────────────────────────────────────────────────────

class MetricsMiddleware:
    """Pure-ASGI request counter/latency recorder.

    Added OUTERMOST in main.py so the histogram covers the full
    middleware stack and, for SSE, the whole streamed body — matching
    what the client actually experiences. The scrape endpoint itself is
    excluded to keep self-observation out of the SLO numbers.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path", "") == "/metrics":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "GET")
        route = route_label(scope.get("path", ""))
        status = "500"  # overwritten by the response start message

        async def send_wrapper(message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = str(message.get("status", 500))
            await send(message)

        started = time.perf_counter()
        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration = time.perf_counter() - started
            HTTP_REQUESTS_TOTAL.labels(method=method, route=route, status=status).inc()
            HTTP_REQUEST_DURATION_SECONDS.labels(method=method, route=route).observe(
                duration
            )
