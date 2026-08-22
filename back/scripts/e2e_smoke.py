"""Full-stack E2E smoke — V3 L3 CI stage 4.

Runs against the LIVE docker-compose stack (real Postgres + real Ollama),
not the in-process fakes:

  1. /healthz returns 200
  2. /metrics exposes the app_* Prometheus family
  3. POST /api/v1/ingest ingests the seeded smoke corpus document
  4. POST /api/v1/query streams SSE to a terminal frame (real 3B inference)
  5. GET /api/v1/wiki/index lists the freshly written wiki pages

Usage:  python scripts/e2e_smoke.py [--base-url http://localhost:8000]
Exit 0 = stack healthy, 1 = smoke failure (CI fails the stage).
"""

from __future__ import annotations

import argparse
import json
import sys

import httpx

PROJECT = "smoke"
DEV_HEADERS = {"X-Dev-User": "e2e-smoke@ci.test"}
#: Real 3B CPU inference is slow on CI runners — generous but bounded.
INGEST_TIMEOUT_S = 600.0
QUERY_TIMEOUT_S = 600.0


def check_healthz(client: httpx.Client) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200, f"/healthz -> {response.status_code}"
    print("healthz OK:", response.json())


def check_metrics(client: httpx.Client) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200, f"/metrics -> {response.status_code}"
    body = response.text
    assert "app_http_requests_total" in body, "app_http_requests_total missing"
    assert "app_query_ttft_seconds" in body, "app_query_ttft_seconds missing"
    print("metrics OK: app_* family exposed")


def check_ingest(client: httpx.Client) -> None:
    response = client.post(
        "/api/v1/ingest",
        json={"project": PROJECT, "paths": ["sample.md"], "force": True},
        headers=DEV_HEADERS,
        timeout=INGEST_TIMEOUT_S,
    )
    assert response.status_code == 200, f"/ingest -> {response.status_code}: {response.text[:300]}"
    result = response.json()
    chunks = result.get("results", [{}])[0].get("chunk_count", 0) if result.get("results") else 0
    assert not result.get("errors"), f"ingest errors: {result.get('errors')}"
    assert chunks > 0, f"no chunks written: {result}"
    print(f"ingest OK: {chunks} chunks")


def check_query_streams(client: httpx.Client) -> None:
    frames = 0
    terminal = None
    with client.stream(
        "POST",
        "/api/v1/query",
        json={"query": "What is this document about?", "project": PROJECT},
        headers=DEV_HEADERS,
        timeout=QUERY_TIMEOUT_S,
    ) as response:
        assert response.status_code == 200, f"/query -> {response.status_code}"
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            frames += 1
            if event.get("done"):
                terminal = event
                break
    assert terminal is not None, "SSE stream ended without a terminal frame"
    assert not terminal.get("error"), f"terminal frame error: {terminal.get('error')}"
    eval_result = terminal.get("eval_result") or {}
    print(
        f"query OK: {frames} frames, result={eval_result.get('result')}, "
        f"citations={len(terminal.get('citations') or [])}"
    )


def check_wiki_index(client: httpx.Client) -> None:
    response = client.get(f"/api/v1/wiki/index?project={PROJECT}", headers=DEV_HEADERS)
    assert response.status_code == 200, f"/wiki/index -> {response.status_code}"
    assert response.text.strip(), "wiki index is empty after ingest"
    print("wiki index OK:", response.text.splitlines()[0])


def main() -> int:
    parser = argparse.ArgumentParser(description="Full-stack E2E smoke")
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()

    with httpx.Client(base_url=args.base_url, timeout=30.0) as client:
        checks = (
            check_healthz,
            check_metrics,
            check_ingest,
            check_query_streams,
            check_wiki_index,
        )
        for check in checks:
            try:
                check(client)
            except Exception as exc:  # noqa: BLE001 — report and fail the stage
                print(f"SMOKE FAILED at {check.__name__}: {exc}")
                return 1
    print("E2E SMOKE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
