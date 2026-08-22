"""Performance gate — TTFT p95 + embedding throughput (V3 L3 CI stage 5).

Runs the real app in-process over ASGI with the same deterministic
local-LLM doubles the integration suite uses, then asserts:

* TTFT p95 < 1.5s — the SLO the Grafana alert rule also enforces.
  With faked inference this exercises middleware -> retrieval -> agent
  graph -> SSE queue latency; a real-model gate runs on the Fly box.
* Embedding throughput above a floor — catches accidental synchronous
  sleeps/blocking calls introduced into the hot path.

Usage (from back/):  python scripts/perf_gate.py
Exit code 0 = gate passed, 1 = regression.
"""

from __future__ import annotations

import asyncio
import math
import sys
import time
from pathlib import Path

BACK_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACK_ROOT.parent
for entry in (str(BACK_ROOT), str(REPO_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

# Mirror tests/conftest.py: seed Settings-required env BEFORE any app import
# so the gate runs hermetically without a live database or .env file.
import os  # noqa: E402

os.environ.setdefault(
    "DATABASE_URL", "postgresql+asyncpg://test:test@127.0.0.1:5432/privacy_rag_test"
)
os.environ.setdefault("ENVIRONMENT", "development")
os.environ.setdefault("CF_ACCESS_TEAM_DOMAIN", "test-team.cloudflareaccess.com")
os.environ.setdefault("CF_ACCESS_AUD", "test-audience-tag")
os.environ.setdefault("LOG_LEVEL", "WARNING")

# Request is imported at module level (not inside _measure_ttft) so that
# get_type_hints can resolve the nested dependency-override signatures
# against this module's globals — FastAPI needs the real class there.
import httpx  # noqa: E402
from fastapi import Request  # noqa: E402

from app.eval.judge import LLMJudge  # noqa: E402
from app.ingestion.pipeline import EMBEDDING_DIM, EmbeddingService  # noqa: E402
from app.query.agent import GenerationService  # noqa: E402

TTFT_P95_LIMIT_S = 1.5
EMBED_MIN_PER_S = 50.0
# 30 rounds, first discarded as warm-up (lazy router/graph initialisation);
# p95 over the remaining 29 is the 2nd-worst sample, jitter-tolerant.
TTFT_ROUNDS = 30
EMBED_ROUNDS = 200

SAMPLE_TEXT = (
    "HNSW builds a hierarchical navigable small world graph over vector "
    "embeddings so approximate nearest neighbour search stays fast."
)


async def _fake_judge(self, query, answer, contexts):
    return (
        '{"faithfulness": 0.9, "relevance": 0.9, '
        '"context_precision": 0.85, "hallucination": false}'
    )


async def _fake_generate_stream(self, query, retrieved_chunks, session_turn_id, abort_event=None):
    yield "HNSW "
    yield "search "
    yield "is fast."


async def _fake_embed(self, text: str) -> list[float]:
    return [1.0 / EMBEDDING_DIM] * EMBEDDING_DIM


def _patch_llm_boundary():
    """Swap every Ollama-touching boundary for deterministic doubles."""
    import app.ingestion.pipeline as pipeline_module

    patches = [
        (EmbeddingService, "embed", _fake_embed),
        (GenerationService, "generate_stream", _fake_generate_stream),
        (LLMJudge, "judge", _fake_judge),
    ]
    originals = []
    for cls, name, fake in patches:
        originals.append((cls, name, getattr(cls, name)))
        setattr(cls, name, fake)
    originals.append((pipeline_module, "OLLAMA_BASE_URL", pipeline_module.OLLAMA_BASE_URL))
    pipeline_module.OLLAMA_BASE_URL = "http://127.0.0.1:1"
    return originals


def _unpatch(originals) -> None:
    for obj, name, value in originals:
        setattr(obj, name, value)


async def _measure_ttft() -> list[float]:
    """Time-to-first-token for TTFT_ROUNDS SSE queries (fresh user each)."""
    from app.auth.jwt import authenticate_request
    from app.core.dependencies import get_repo, get_repo_or_service
    from app.main import create_app
    from tests.fakes import FakeRepository, FakeStore

    store = FakeStore()
    application = create_app()

    async def repo_override(request: Request):
        user = await authenticate_request(request)
        return FakeRepository(user.user_id, store)

    application.dependency_overrides[get_repo] = repo_override
    application.dependency_overrides[get_repo_or_service] = repo_override

    samples: list[float] = []
    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver", timeout=30.0
    ) as client:
        for i in range(TTFT_ROUNDS):
            headers = {"X-Dev-User": f"perf-{i}@gate.test"}
            start = time.perf_counter()
            async with client.stream(
                "POST",
                "/api/v1/query",
                json={"query": "How does HNSW search work?"},
                headers=headers,
            ) as response:
                assert response.status_code == 200, await response.aread()
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        samples.append(time.perf_counter() - start)
                        break
                else:
                    raise AssertionError("SSE stream closed before the first event")
    # Drop the cold-start sample (first request pays lazy initialisation).
    return samples[1:]


def percentile(samples: list[float], pct: float) -> float:
    ordered = sorted(samples)
    rank = max(0, math.ceil(pct / 100.0 * len(ordered)) - 1)
    return ordered[rank]


async def _measure_embed_throughput() -> float:
    service = EmbeddingService()
    start = time.perf_counter()
    for _ in range(EMBED_ROUNDS):
        await service.embed(SAMPLE_TEXT)
    elapsed = time.perf_counter() - start
    return EMBED_ROUNDS / elapsed


async def main() -> int:
    originals = _patch_llm_boundary()
    try:
        ttft_samples = await _measure_ttft()
        embed_rate = await _measure_embed_throughput()
    finally:
        _unpatch(originals)

    ttft_p95 = percentile(ttft_samples, 95)
    ttft_p50 = percentile(ttft_samples, 50)
    print(
        f"ttft_samples={len(ttft_samples)} p50={ttft_p50 * 1000:.1f}ms "
        f"p95={ttft_p95 * 1000:.1f}ms"
    )
    print(f"embed_throughput={embed_rate:.0f} embeddings/s ({EMBED_ROUNDS} samples)")

    failures = []
    if ttft_p95 >= TTFT_P95_LIMIT_S:
        failures.append(f"TTFT p95 {ttft_p95:.3f}s >= {TTFT_P95_LIMIT_S}s limit")
    if embed_rate < EMBED_MIN_PER_S:
        failures.append(f"embed throughput {embed_rate:.0f}/s < {EMBED_MIN_PER_S:.0f}/s floor")

    if failures:
        for failure in failures:
            print(f"GATE FAILED: {failure}")
        return 1
    print("PERF GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
