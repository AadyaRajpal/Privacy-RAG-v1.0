"""Research benchmark runner - Phase 3 of Privacy RAG v1.0 benchmarking.

This script:
1. Generates unique run IDs and records run metadata
2. Loads benchmarks/configs/research.json + datasets/manifest.json
3. Verifies the backend is healthy via /readyz
4. Prepares output directories under benchmarks/results/<run_id>/
5. Runs the HTTP query pipeline (E1/E2/E9 inputs: TTFT/E2E, server-side
   stage timings, EvalService scores, guard verdict) collecting SSE
6. Runs the E7 retrieval ablation IN-PROCESS against the existing
   RetrievalService (vector / keyword / hybrid; hybrid IS the existing
   RRF fusion; hybrid_rerank is UNAVAILABLE and never requested - the
   HTTP API has no retrieval-mode parameter and none is invented)
7. Derives AUTOMATED SILVER-LABEL retrieval metrics (answer_overlap_*)
   from authored reference answers vs retrieved chunk content - these
   are NOT human-annotated gold relevance labels; when no positive
   silver label exists the metrics stay null (never zero)
8. Writes raw.jsonl + summary.json/summary.csv grouped by experiment,
   paper, category and retrieval_mode

IMPORTANT:
- This script does NOT fabricate benchmark results.
- Per-stage latency breakdown (E2) uses server-side stage timings from
  the terminal SSE frame.
- answer_correctness uses the existing local LLM judge (temperature 0.0)
  AFTER latency measurement, so judging never alters the measured
  retrieval/latency workload.

Usage:
    python benchmarks/scripts/run_benchmark.py --dry-run
    python benchmarks/scripts/run_benchmark.py --base-url http://localhost:8000
    python benchmarks/scripts/run_benchmark.py --experiment E7
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_ROOT = REPO_ROOT / "benchmarks"
CONFIG_PATH = BENCH_ROOT / "configs" / "research.json"
MANIFEST_PATH = BENCH_ROOT / "datasets" / "manifest.json"
RESULTS_ROOT = BENCH_ROOT / "results"
SCRIPT_DIR = Path(__file__).resolve().parent

# Make the sibling metrics module AND the backend package importable whether
# this file runs as a script or is loaded by tests via importlib.
for _path in (SCRIPT_DIR, REPO_ROOT / "back", REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from retrieval_metrics import (  # noqa: E402
    DEFAULT_MIN_ANSWER_COVERAGE,
    DEFAULT_MIN_OVERLAP_TOKENS,
    LABEL_METHOD,
    answer_overlap_metrics,
    derive_relevance_labels,
)

# Ground-truth contract: every research result record carries these fields.
# The manifest keys are NOT renamed - 'answer' is aliased to reference_answer.
GROUND_TRUTH_FIELDS = (
    "question_id",
    "query",
    "reference_answer",
    "evidence_section",
    "expected_topic",
    "paper",
    "category",
    "source_file",
)

#: E7 modes RetrievalService actually supports. "hybrid" is the existing
#: RRF implementation; "hybrid_rerank" does not exist in V1.0 and can
#: never appear here (RetrievalService raises ValueError for it).
ABLATION_MODES = ("vector", "keyword", "hybrid")

#: Stable benchmark identity. MUST match the X-Dev-User identity the corpus
#: was ingested under, otherwise retrieval returns no chunks (RLS +
#: per-user scoping). Override via config benchmark.user.
DEFAULT_BENCH_USER = "benchmark-research@research.local"
DEFAULT_PROJECT = "corpus"


def ground_truth_from_question(q: dict) -> dict:
    """Map manifest question fields onto the result contract.

    Non-destructive: the manifest entry keeps its own keys; 'answer' is
    exposed as 'reference_answer' only on the result record.
    """
    return {
        "question_id": q.get("question_id"),
        "query": q.get("query") or q.get("question") or "",
        "reference_answer": q.get("answer"),
        "evidence_section": q.get("evidence_section"),
        "expected_topic": q.get("expected_topic"),
        "paper": q.get("paper"),
        "category": q.get("category"),
        "source_file": q.get("source_file"),
    }


def attach_ground_truth(result: dict, q: dict) -> dict:
    """Copy the ground-truth fields onto a result record."""
    result.update(ground_truth_from_question(q))
    return result


def _parse_sse_line(line: str) -> dict | None:
    stripped = line.strip()
    if not stripped.startswith("data: "):
        return None
    try:
        return json.loads(stripped[6:])
    except json.JSONDecodeError:
        return None


def check_backend_health(base_url: str, timeout_s: float = 10.0) -> dict[str, Any]:
    try:
        with httpx.Client(base_url=base_url, timeout=timeout_s) as client:
            response = client.get("/readyz")
        if response.status_code != 200:
            print(f"FATAL: /readyz returned {response.status_code}")
            sys.exit(1)
        status = response.json()
        print(f"[readyz] {json.dumps(status)}")
        checks = {"status": status.get("status"), "db": status.get("db"), "ollama": status.get("ollama")}
        unhealthy = [k for k, v in checks.items() if v not in ("ok", "healthy", True)]
        if unhealthy:
            print(f"FATAL: Unhealthy subsystems: {unhealthy}")
            sys.exit(1)
        return status
    except httpx.ConnectError as exc:
        print(f"FATAL: Cannot connect to {base_url}: {exc}")
        sys.exit(1)
    except httpx.TimeoutException:
        print(f"FATAL: /readyz timed out after {timeout_s}s")
        sys.exit(1)


def run_query(base_url: str, query: str, project: str, user: str, timeout_s: float = 300.0) -> dict[str, Any]:
    result: dict[str, Any] = {
        "frames": [], "terminal": {}, "answer_text": "",
        "ttft_ms": None, "e2e_ms": None, "stage_timings": None,
        "eval_result": None, "session_turn_id": None, "error": None,
    }
    start_wall = time.perf_counter()
    ttft_measured = False
    token_buffer: list[str] = []
    headers = {"X-Dev-User": user}
    try:
        with httpx.Client(base_url=base_url, timeout=timeout_s) as client:
            with client.stream("POST", "/api/v1/query", json={"query": query, "project": project}, headers=headers) as response:
                if response.status_code != 200:
                    result["error"] = f"HTTP {response.status_code}"
                    return result
                for line in response.iter_lines():
                    event = _parse_sse_line(line)
                    if event is None:
                        continue
                    if not ttft_measured and event.get("token") is not None:
                        result["ttft_ms"] = (time.perf_counter() - start_wall) * 1000
                        ttft_measured = True
                    if event.get("done"):
                        result["terminal"] = event
                        st = event.get("stage_timings")
                        if isinstance(st, dict):
                            result["stage_timings"] = st
                        break
                    elif event.get("token"):
                        token_buffer.append(event["token"])
                        result["frames"].append(event)
        result["answer_text"] = "".join(token_buffer)
    except httpx.TimeoutException:
        result["error"] = f"Timeout after {timeout_s}s"
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)[:200]
    result["e2e_ms"] = (time.perf_counter() - start_wall) * 1000
    terminal = result.get("terminal") or {}
    if terminal:
        # Guard verdict + scored turn id travel on the terminal frame.
        result["eval_result"] = terminal.get("eval_result")
        result["session_turn_id"] = terminal.get("session_turn_id")
    return result


def fetch_eval_scores(base_url: str, user: str, session_turn_id: str | None, timeout_s: float = 30.0) -> dict[str, Any] | None:
    """Numeric EvalService scores via the EXISTING per-turn drilldown
    endpoint (GET /api/v1/eval/query/{turn_id}).

    Returns None when the backend has no scored record for the turn -
    never substitutes or invents scores.
    """
    if not session_turn_id:
        return None
    try:
        with httpx.Client(base_url=base_url, timeout=timeout_s) as client:
            response = client.get(
                f"/api/v1/eval/query/{session_turn_id}",
                headers={"X-Dev-User": user},
            )
        if response.status_code != 200:
            return None
        scores = response.json().get("scores") or {}
        return {
            "faithfulness": scores.get("faithfulness"),
            "relevance": scores.get("relevance"),
            "context_precision": scores.get("context_precision"),
            "hallucination_blocked": scores.get("hallucination_blocked"),
            "result": scores.get("result"),
        }
    except Exception:  # noqa: BLE001 - missing scores stay missing
        return None


# ── answer_correctness (local LLM judge, deterministic, post-measurement) ───

CORRECTNESS_SYSTEM_PROMPT = (
    "You are an impartial judge comparing a model answer with an "
    "authoritative reference answer for the same question. Score only "
    "correctness relative to the reference answer. Respond ONLY with a "
    "JSON object - no prose, no code fences."
)


def build_correctness_prompt(query: str, answer: str, reference_answer: str) -> str:
    return (
        "Score how correct the model answer is relative to the reference "
        "answer, on 0.0-1.0 (1.0 = fully correct, 0.5 = partly correct, "
        "0.0 = incorrect or contradicts the reference).\n"
        'Respond ONLY with: {"answer_correctness": 0.0}\n\n'
        f"Question: {query[:400]}\n\n"
        f"Reference answer: {reference_answer[:2000]}\n\n"
        f"Model answer: {answer[:1200]}"
    )


def _first_json_object(text: str | None) -> dict | None:
    if not text:
        return None
    start = text.find("{")
    if start < 0:
        return None
    try:
        parsed, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_answer_correctness(text: str | None) -> float | None:
    """Parse the judge's {"answer_correctness": x} verdict; None when
    unparseable (caller records unavailable - never a fallback score)."""
    parsed = _first_json_object(text)
    if not isinstance(parsed, dict) or "answer_correctness" not in parsed:
        return None
    try:
        value = float(parsed["answer_correctness"])
    except (TypeError, ValueError):
        return None
    try:
        from app.eval.metrics import clamp01  # reuse the existing clamp

        return float(clamp01(value))
    except Exception:  # noqa: BLE001 - identical semantics fallback
        return max(0.0, min(1.0, value))


def evaluate_answer_correctness(
    query: str, answer: str, reference_answer: str | None
) -> tuple[float | None, str]:
    """Score the generated answer against the authored reference answer
    with the EXISTING local LLM judge path (app.llm_router, temperature
    0.0; judge model recorded in run metadata from config models.judge).

    Deterministic settings and the same judge model are used on every
    run. Call this only AFTER latency measurement - judging must never
    alter the measured retrieval/latency workload. Any failure returns
    ``(None, "unavailable:...")``; a missing metric stays missing.
    """
    if not reference_answer:
        return None, "unavailable:no_reference_answer"
    if not answer:
        return None, "unavailable:no_answer"
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        return None, "unavailable:event_loop_running"
    try:
        from app.llm_router import get_llm_router
    except Exception as exc:  # noqa: BLE001
        return None, f"unavailable:import:{type(exc).__name__}"
    try:
        router = get_llm_router()
    except Exception as exc:  # noqa: BLE001
        return None, f"unavailable:router:{type(exc).__name__}"
    if router is None:
        return None, "unavailable:no_router_policy"
    try:
        raw = asyncio.run(
            router.generate(
                prompt=build_correctness_prompt(query, answer, reference_answer),
                system=CORRECTNESS_SYSTEM_PROMPT,
                options={"temperature": 0.0},
            )
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"unavailable:judge:{type(exc).__name__}"
    value = parse_answer_correctness(getattr(raw, "text", None))
    if value is None:
        return None, "unavailable:unparseable_judge_output"
    return value, "local_llm_judge"
# ── Run metadata + output plumbing ─────────────────────────────────────────────

def generate_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{ts}-{uuid.uuid4().hex[:4]}"


def create_run_metadata(run_id: str, config: dict, backend_status: dict) -> dict:
    return {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_version": config.get("version", "unknown"),
        "backend": {"base_url": config.get("environment", {}).get("api_base_url", "unknown"), "readyz": backend_status},
        "models": config.get("models", {}),
        "benchmark": config.get("benchmark", {}),
        "retrieval": config.get("retrieval", {}),
        "experiments": list(config.get("experiments", {}).keys()),
        "note": (
            "Real measurements only. Stage timings from terminal SSE frame. "
            "E7 runs in-process (vector/keyword/hybrid; hybrid = existing RRF). "
            "answer_overlap_* metrics are automated silver-label proxies, not "
            "human gold labels. answer_correctness uses the local LLM judge "
            "(temperature 0.0) after latency measurement."
        ),
    }


def prepare_output_dir(run_id: str) -> Path:
    out_dir = RESULTS_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def write_run_metadata(out_dir: Path, metadata: dict) -> None:
    path = out_dir / "run_metadata.json"
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[meta] written {path}")


def _p50(vals): return round(sorted(vals)[len(vals) // 2], 1) if vals else None


def _p95(vals): return round(sorted(vals)[min(int(len(vals) * 0.95), len(vals) - 1)], 1) if vals else None


def _mean(vals): return round(sum(vals) / len(vals), 1) if vals else None


def _mean4(vals): return round(sum(vals) / len(vals), 4) if vals else None


def _score(rows: list[dict], key: str) -> dict:
    """Mean + n for one numeric field over rows where it is present.
    Missing values are skipped - never defaulted to zero."""
    values = [
        row.get(key)
        for row in rows
        if isinstance(row.get(key), (int, float)) and not isinstance(row.get(key), bool)
    ]
    return {"mean": _mean4(values), "n": len(values)}


def _group_stats(rows: list[dict]) -> dict:
    """Aggregate one grouping bucket from actually-measured values only."""
    errors = sum(1 for row in rows if row.get("error"))
    ttft_vals = [row["ttft_ms"] for row in rows if row.get("ttft_ms") is not None]
    e2e_vals = [row["e2e_ms"] for row in rows if row.get("e2e_ms") is not None]
    lat_vals = [
        row["retrieval_latency_ms"]
        for row in rows
        if row.get("retrieval_latency_ms") is not None
    ]
    eval_counts: dict[str, int] = {}
    for row in rows:
        if "eval_result" in row:
            verdict = row.get("eval_result") or "not_scored"
            eval_counts[verdict] = eval_counts.get(verdict, 0) + 1
    labeled = sum(1 for row in rows if row.get("labels_available"))
    return {
        "n": len(rows),
        "errors": errors,
        "ttft_ms": {
            "p50": _p50(ttft_vals), "p95": _p95(ttft_vals),
            "mean": _mean(ttft_vals), "n": len(ttft_vals),
        },
        "e2e_ms": {
            "p50": _p50(e2e_vals), "p95": _p95(e2e_vals),
            "mean": _mean(e2e_vals), "n": len(e2e_vals),
        },
        "retrieval_latency_ms": {"mean": _mean(lat_vals), "n": len(lat_vals)},
        "eval_results": eval_counts,
        "scores": {
            "faithfulness": _score(rows, "faithfulness"),
            "relevance": _score(rows, "relevance"),
            "context_precision": _score(rows, "context_precision"),
        },
        "answer_correctness": _score(rows, "answer_correctness"),
        "answer_overlap_retrieval": {
            "note": (
                "Automated silver-label retrieval metrics derived from lexical "
                "overlap between authored reference answers and retrieved chunk "
                "content. They are not human-annotated gold relevance labels."
            ),
            "n_labeled": labeled,
            "answer_overlap_hit_rate_at_k": _score(rows, "answer_overlap_hit_rate_at_k"),
            "answer_overlap_recall_at_k": _score(rows, "answer_overlap_recall_at_k"),
            "answer_overlap_mrr_at_k": _score(rows, "answer_overlap_mrr_at_k"),
        },
    }


def build_summary(run_id: str, query_results: list[dict], config: dict) -> dict:
    total = len(query_results)
    errors = sum(1 for r in query_results if r.get("error"))
    ttft_vals = [r["ttft_ms"] for r in query_results if r.get("ttft_ms") is not None]
    e2e_vals = [r["e2e_ms"] for r in query_results if r.get("e2e_ms") is not None]
    eval_counts: dict[str, int] = {}
    for r in query_results:
        if "eval_result" in r:
            verdict = r.get("eval_result") or "not_scored"
            eval_counts[verdict] = eval_counts.get(verdict, 0) + 1
    # Per-stage timings (Phase 3 instrumentation) - server-measured values
    # carried on the terminal SSE frame. Aggregated ONLY when present; a
    # missing stays null rather than being estimated.
    stage_keys = (
        "retrieval_ms", "expand_ms", "embed_ms", "search_ms",
        "rank_ms", "generation_ms", "eval_ms",
    )
    stages: dict[str, dict] = {}
    for key in stage_keys:
        vals = [
            r.get("stage_timings", {}).get(key)
            for r in query_results
            if isinstance(r.get("stage_timings"), dict)
            and r.get("stage_timings", {}).get(key) is not None
        ]
        stages[key] = {"p50": _p50(vals), "p95": _p95(vals), "mean": _mean(vals), "n": len(vals)}

    # Grouping buckets required by the analysis plan.
    groups: dict[str, dict[str, dict]] = {}
    for field in ("experiment", "paper", "category", "retrieval_mode"):
        bucket: dict[str, list[dict]] = {}
        for row in query_results:
            key = row.get(field)
            key = str(key) if key not in (None, "") else "unknown"
            bucket.setdefault(key, []).append(row)
        groups[field] = {key: _group_stats(rows) for key, rows in sorted(bucket.items())}

    http_rows = [r for r in query_results if r.get("experiment") != "E7"]
    ablation_rows = [r for r in query_results if r.get("experiment") == "E7"]
    return {
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_records": total,
        "http_queries": len(http_rows),
        "ablation_records": len(ablation_rows),
        "total_queries": total,  # kept for backward compatibility
        "successful": total - errors,
        "errors": errors,
        "timing": {
            "ttft_ms": {"p50": _p50(ttft_vals), "p95": _p95(ttft_vals), "mean": _mean(ttft_vals), "n": len(ttft_vals)},
            "e2e_ms": {"p50": _p50(e2e_vals), "p95": _p95(e2e_vals), "mean": _mean(e2e_vals), "n": len(e2e_vals)},
            "stages": stages,
        },
        "eval_results": eval_counts,
        "groups": groups,
        "note": (
            "Stage timings are server-measured. The HTTP pipeline is hybrid-only "
            "(no mode parameter exists). E7 ablation runs in-process. "
            "answer_overlap_* are automated silver-label metrics (lexical overlap "
            "of authored reference answers vs retrieved chunk content), NOT human "
            "gold labels; unavailable metrics are null, never zero."
        ),
        "query_results": query_results,
    }


def write_raw_results(out_dir: Path, raw_lines: list[dict]) -> None:
    path = out_dir / "raw.jsonl"
    with path.open("a", encoding="utf-8") as f:
        for record in raw_lines:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[raw] appended {len(raw_lines)} records to {path}")


def write_summary_json(out_dir: Path, summary: dict) -> None:
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[summary] written {path}")


CSV_COLUMNS = [
    "experiment", "question_id", "paper", "category", "retrieval_mode",
    "ttft_ms", "e2e_ms", "retrieval_ms", "retrieval_latency_ms",
    "answer_overlap_hit_rate_at_k", "answer_overlap_recall_at_k",
    "answer_overlap_mrr_at_k", "labels_available", "faithfulness",
    "relevance", "context_precision", "hallucination_blocked",
    "answer_correctness", "answer_correctness_source", "eval_result",
    "answer_length", "error",
]


def write_summary_csv(out_dir: Path, summary: dict) -> None:
    path = out_dir / "summary.csv"
    rows = summary.get("query_results", [])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            stage = row.get("stage_timings") if isinstance(row.get("stage_timings"), dict) else {}
            writer.writerow({
                "experiment": row.get("experiment", ""),
                "question_id": row.get("question_id", ""),
                "paper": row.get("paper", ""),
                "category": row.get("category", ""),
                "retrieval_mode": row.get("retrieval_mode", ""),
                "ttft_ms": row.get("ttft_ms", ""),
                "e2e_ms": row.get("e2e_ms", ""),
                "retrieval_ms": stage.get("retrieval_ms", ""),
                "retrieval_latency_ms": row.get("retrieval_latency_ms", ""),
                "answer_overlap_hit_rate_at_k": row.get("answer_overlap_hit_rate_at_k", ""),
                "answer_overlap_recall_at_k": row.get("answer_overlap_recall_at_k", ""),
                "answer_overlap_mrr_at_k": row.get("answer_overlap_mrr_at_k", ""),
                "labels_available": row.get("labels_available", ""),
                "faithfulness": row.get("faithfulness", ""),
                "relevance": row.get("relevance", ""),
                "context_precision": row.get("context_precision", ""),
                "hallucination_blocked": row.get("hallucination_blocked", ""),
                "answer_correctness": row.get("answer_correctness", ""),
                "answer_correctness_source": row.get("answer_correctness_source", ""),
                "eval_result": row.get("eval_result", ""),
                "answer_length": row.get("answer_length", ""),
                "error": row.get("error", ""),
            })
    print(f"[summary] written {path}")


def load_queries_from_manifest(config: dict) -> list[dict]:
    """Load query definitions from datasets/manifest.json.

    The manifest has two query sets under query_sets:
    - research_queries: the 150 authored research questions (15 papers x
      10) used BOTH for the HTTP query pipeline (E1/E2/E9 inputs) and for
      the E7 retrieval ablation;
    - ablation_queries: EMPTY (status PENDING_AUTHORING) - E7 reuses the
      research queries above; no ablation queries are invented here.
    """
    manifest_path = MANIFEST_PATH
    if not manifest_path.exists():
        print(f"[WARN] manifest not found at {manifest_path}, using config queries")
        return config.get("queries", [])

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_queries: list[dict] = []

    query_sets = manifest.get("query_sets", {})
    for set_name, set_data in query_sets.items():
        if not isinstance(set_data, dict):
            continue
        for q in set_data.get("queries", []):
            q = dict(q)
            q["query_set"] = set_name
            q["dataset"] = set_name
            # HTTP records feed the E1/E2/E9 measurements; E7 records are
            # tagged separately by run_ablation.
            q["experiment"] = "query_pipeline"
            all_queries.append(q)

    return all_queries
# ── E7 retrieval ablation (in-process over the EXISTING RetrievalService) ─────

class InProcessRetrievalSession:
    """E7 session: the existing RetrievalService run in-process.

    Opens its own DB session, upserts the benchmark identity, applies the
    RLS context (SET LOCAL app.current_user_id - required because every
    RLS policy compares against current_setting) and embeds via the local
    Ollama EmbeddingService. The HTTP pipeline is untouched: it exposes
    no retrieval-mode parameter and stays hybrid-only.
    """

    def __init__(self, user_email: str, project: str) -> None:
        self.user_email = user_email
        self.project = project
        self.user_id: str | None = None
        self._session_cm = None
        self._embedder = None
        self._service = None

    async def __aenter__(self) -> "InProcessRetrievalSession":
        from app.core.db import get_session_factory
        from app.database.repository import Repository
        from app.ingestion.pipeline import EmbeddingService
        from app.query.retriever import RetrievalService

        self._session_cm = get_session_factory()()
        session = await self._session_cm.__aenter__()
        bootstrap = Repository(session)
        user = await bootstrap.get_or_create_user(self.user_email)
        await session.commit()  # finish the upsert transaction
        self.user_id = user.user_id
        bound = Repository(session, user_id=self.user_id)
        # RLS SET LOCAL lives for the rest of this transaction - do not
        # commit again while the ablation runs.
        await bound.apply_rls_context()
        self._embedder = EmbeddingService()
        self._service = RetrievalService(bound, self._embedder)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._embedder is not None:
            try:
                await self._embedder.close()
            except Exception:  # noqa: BLE001
                pass
        if self._session_cm is not None:
            try:
                await self._session_cm.__aexit__(exc_type, exc, tb)
            except Exception:  # noqa: BLE001
                pass

    async def retrieve(self, *, query: str, mode: str, top_k: int) -> tuple[list, dict]:
        timings: dict[str, float] = {}
        chunks = await self._service.retrieve(
            query=query,
            user_id=self.user_id,
            project=self.project,
            top_k=top_k,
            mode=mode,
            timings=timings,
        )
        return chunks, timings


def ablation_modes(config: dict) -> list[str]:
    """E7 modes from config, filtered to what RetrievalService supports.

    ``hybrid_rerank`` can never appear: it is not in ABLATION_MODES and
    RetrievalService raises ValueError for it.
    """
    requested = config.get("retrieval", {}).get("modes") or list(ABLATION_MODES)
    return [mode for mode in requested if mode in ABLATION_MODES]


def run_ablation(
    queries: list[dict],
    config: dict,
    *,
    dry_run: bool = False,
    retrieval_session: Any = None,
) -> tuple[list[dict], list[dict]]:
    """E7 retrieval ablation over the existing RetrievalService.

    Every query runs through modes vector/keyword/hybrid IN-PROCESS (no
    fake HTTP parameter). For each (query, mode) the record carries the
    question id, mode, wall-clock retrieval latency, stage timings, the
    top-k chunk ids, retrieved document ids and the ranking information
    RetrievalService exposes (relevance_score / vector_score / ann_rank /
    bm25_rank).

    Silver labels: relevance is derived once per query from the union of
    all modes' candidate pools via ``derive_relevance_labels`` (authored
    reference answer vs chunk content). Metrics are the ``answer_overlap_*``
    silver-label metrics - NOT human gold labels - and stay ``None`` when
    no positive label exists or when a mode's retrieval failed (a failed
    retrieval is an error, never a 0.0 score).

    ``retrieval_session`` may inject a test double exposing
    ``async retrieve(query=..., mode=..., top_k=...) -> (chunks, timings)``
    and optional async context-manager methods.
    """
    retrieval_cfg = config.get("retrieval", {})
    bench_cfg = config.get("benchmark", {})
    modes = ablation_modes(config)
    k = int(retrieval_cfg.get("ablation_top_k", 10))
    pool_k = max(int(retrieval_cfg.get("pool_k", 20)), k)
    labeling = retrieval_cfg.get("labeling", {})
    min_coverage = float(
        labeling.get("min_answer_coverage", DEFAULT_MIN_ANSWER_COVERAGE)
    )
    min_overlap = int(labeling.get("min_overlap_tokens", DEFAULT_MIN_OVERLAP_TOKENS))

    def _base_record(gt: dict, mode: str) -> dict:
        return {
            "type": "ablation_result",
            "experiment": "E7",
            **gt,
            "retrieval_mode": mode,
            "measured": False,
            "retrieval_latency_ms": None,
            "stage_timings": None,
            "k": k,
            "pool_k": pool_k,
            "retrieved_chunk_ids": [],
            "pool_chunk_ids": [],
            "retrieved_document_ids": [],
            "retrieved_chunks": [],
            "relevance_labels": {
                "method": LABEL_METHOD,
                "available": False,
                "positive_chunk_ids": [],
                "reason": "not_measured",
            },
            "labels_available": False,
            "answer_overlap_hit_rate_at_k": None,
            "answer_overlap_recall_at_k": None,
            "answer_overlap_mrr_at_k": None,
            "error": None,
        }

    if dry_run:
        raw_lines: list[dict] = []
        results: list[dict] = []
        for q in queries:
            gt = ground_truth_from_question(q)
            for mode in modes:
                record = _base_record(gt, mode)
                record["relevance_labels"]["reason"] = "dry-run: not measured"
                results.append(record)
                raw_lines.append(dict(record))
        return raw_lines, results

    results: list[dict] = []

    async def _drive() -> None:
        session = retrieval_session
        if session is None:
            session = InProcessRetrievalSession(
                user_email=str(bench_cfg.get("user", DEFAULT_BENCH_USER)),
                project=str(bench_cfg.get("project", DEFAULT_PROJECT)),
            )
        entered = False
        try:
            if hasattr(session, "__aenter__"):
                await session.__aenter__()
                entered = True
        except Exception as exc:  # noqa: BLE001 - record, never fabricate
            for q in queries:
                gt = ground_truth_from_question(q)
                for mode in modes:
                    record = _base_record(gt, mode)
                    record["error"] = f"retrieval session unavailable: {str(exc)[:200]}"
                    record["relevance_labels"]["reason"] = "session_unavailable"
                    results.append(record)
            return
        try:
            for q in queries:
                gt = ground_truth_from_question(q)
                per_mode: dict[str, tuple[list, dict, float | None, str | None]] = {}
                for mode in modes:
                    try:
                        started = time.perf_counter()
                        chunks, timings = await session.retrieve(
                            query=str(gt.get("query") or ""), mode=mode, top_k=pool_k
                        )
                        latency_ms = round((time.perf_counter() - started) * 1000, 3)
                        per_mode[mode] = (list(chunks or []), timings or {}, latency_ms, None)
                    except Exception as exc:  # noqa: BLE001
                        per_mode[mode] = ([], {}, None, str(exc)[:200])

                # Label pool = union across modes: a mode-independent
                # denominator (all modes rank the same SQL candidate pool).
                pool_contents: dict[str, str] = {}
                for chunks, _timings, _latency, _error in per_mode.values():
                    for chunk in chunks:
                        pool_contents.setdefault(
                            str(getattr(chunk, "chunk_id", "")),
                            str(getattr(chunk, "content", "") or ""),
                        )
                labels, label_stats = derive_relevance_labels(
                    gt.get("reference_answer"),
                    pool_contents,
                    min_answer_coverage=min_coverage,
                    min_overlap_tokens=min_overlap,
                )
                positive_ids = sorted(cid for cid, flag in labels.items() if flag)

                for mode in modes:
                    chunks, timings, latency_ms, error = per_mode[mode]
                    record = _base_record(gt, mode)
                    record["measured"] = error is None
                    record["retrieval_latency_ms"] = latency_ms
                    record["stage_timings"] = timings or None

                    ranked_ids = [str(chunk.chunk_id) for chunk in chunks]
                    record["pool_chunk_ids"] = ranked_ids
                    record["retrieved_chunk_ids"] = ranked_ids[:k]

                    top_doc_ids: list[str] = []
                    for chunk in chunks[:k]:
                        doc_id = str(getattr(chunk, "document_id", ""))
                        if doc_id and doc_id not in top_doc_ids:
                            top_doc_ids.append(doc_id)
                    record["retrieved_document_ids"] = top_doc_ids

                    detail: list[dict] = []
                    for rank, chunk in enumerate(chunks, start=1):
                        detail.append({
                            "rank": rank,
                            "chunk_id": str(getattr(chunk, "chunk_id", "")),
                            "document_id": str(getattr(chunk, "document_id", "")),
                            "relevance_score": getattr(chunk, "relevance_score", None),
                            "vector_score": getattr(chunk, "vector_score", None),
                            "ann_rank": getattr(chunk, "ann_rank", None),
                            "bm25_rank": getattr(chunk, "bm25_rank", None),
                        })
                    record["retrieved_chunks"] = detail

                    record["relevance_labels"] = {
                        **label_stats,
                        "positive_chunk_ids": positive_ids,
                        "note": (
                            "Automated silver-label retrieval metrics derived from "
                            "lexical overlap between authored reference answers and "
                            "retrieved chunk content. They are not human-annotated "
                            "gold relevance labels."
                        ),
                    }
                    record["labels_available"] = bool(label_stats.get("available"))
                    if error is None:
                        metrics = answer_overlap_metrics(ranked_ids, labels, k)
                        record["answer_overlap_hit_rate_at_k"] = metrics[
                            "answer_overlap_hit_rate_at_k"
                        ]
                        record["answer_overlap_recall_at_k"] = metrics[
                            "answer_overlap_recall_at_k"
                        ]
                        record["answer_overlap_mrr_at_k"] = metrics[
                            "answer_overlap_mrr_at_k"
                        ]
                    else:
                        # Failed retrieval = error, never a 0.0 metric.
                        record["relevance_labels"]["reason"] = "retrieval_error"
                        record["answer_overlap_hit_rate_at_k"] = None
                        record["answer_overlap_recall_at_k"] = None
                        record["answer_overlap_mrr_at_k"] = None
                    record["error"] = error
                    results.append(record)
        finally:
            if entered:
                try:
                    await session.__aexit__(None, None, None)
                except Exception:  # noqa: BLE001
                    pass

    asyncio.run(_drive())
    raw_lines = [dict(record) for record in results]
    return raw_lines, results
# ── HTTP query pipeline (E1/E2/E9 inputs) ───────────────────────────────────

def run_experiment(base_url: str, queries: list[dict], config: dict, dry_run: bool = False) -> tuple[list[dict], list[dict]]:
    """Run the HTTP query pipeline across all queries.

    Returns (raw_lines, query_results). Ground truth is preserved on every
    record; EvalService scores come from the existing per-turn drilldown
    (None when the backend has no record); answer_correctness is judged by
    the local LLM judge AFTER latency measurement. The HTTP pipeline always
    runs hybrid retrieval - the API exposes no mode parameter and none is
    invented here.
    """
    bench_cfg = config.get("benchmark", {})
    default_user = str(bench_cfg.get("user", DEFAULT_BENCH_USER))
    default_project = str(bench_cfg.get("project", DEFAULT_PROJECT))
    correctness_enabled = bool(bench_cfg.get("answer_correctness", True))
    raw_lines: list[dict] = []
    query_results: list[dict] = []
    total = len(queries)

    for i, q in enumerate(queries, 1):
        gt = ground_truth_from_question(q)
        qid = gt.get("question_id") or str(uuid.uuid4())[:8]
        experiment = str(q.get("experiment", "query_pipeline"))
        user = str(q.get("user") or default_user)
        project = str(q.get("project") or default_project)
        print(f"[{i}/{total}] {experiment} | {qid} | {str(gt.get('query'))[:60]}...")

        if dry_run:
            result: dict[str, Any] = {
                "type": "query_result",
                "query_id": str(uuid.uuid4())[:8],
                "experiment": experiment,
                "dataset": q.get("dataset", ""),
                "measured": False,
                "user": user,
                "project": project,
                "ttft_ms": None,
                "e2e_ms": None,
                "retrieval_mode": "hybrid",  # HTTP pipeline is hybrid-only
                "stage_timings": None,
                "answer_text": "[DRY RUN - NOT MEASURED]",
                "answer_length": 0,
                "citations_count": 0,
                "eval_result": None,
                "session_turn_id": None,
                "eval_scores": None,
                "faithfulness": None,
                "relevance": None,
                "context_precision": None,
                "hallucination_blocked": None,
                "answer_correctness": None,
                "answer_correctness_source": "skipped:dry_run",
                "error": None,
            }
        else:
            result = run_query(
                base_url=base_url,
                query=str(gt.get("query") or ""),
                project=project,
                user=user,
                timeout_s=float(config.get("query_timeout_s", 300.0)),
            )
            result["query_id"] = str(uuid.uuid4())[:8]
            result["experiment"] = experiment
            result["dataset"] = q.get("dataset", "")
            result["measured"] = True
            result["user"] = user
            result["project"] = project
            result["retrieval_mode"] = "hybrid"  # no mode parameter exists
            result["answer_length"] = len(result.get("answer_text", ""))
            result["citations_count"] = len(
                (result.get("terminal") or {}).get("citations", [])
            )

            # Numeric EvalService scores via the existing drilldown endpoint.
            scores = fetch_eval_scores(base_url, user, result.get("session_turn_id"))
            if scores is not None:
                result["eval_scores"] = scores
                result["faithfulness"] = scores.get("faithfulness")
                result["relevance"] = scores.get("relevance")
                result["context_precision"] = scores.get("context_precision")
                result["hallucination_blocked"] = scores.get("hallucination_blocked")
            else:
                result["eval_scores"] = None
                result["faithfulness"] = None
                result["relevance"] = None
                result["context_precision"] = None
                verdict = result.get("eval_result")
                result["hallucination_blocked"] = (
                    True if verdict == "block"
                    else False if verdict in ("pass", "warn")
                    else None
                )

            # answer_correctness - local LLM judge (temperature 0.0) AFTER
            # latency measurement: judging never alters ttft/e2e/stage
            # timings. Unavailable judge -> null + reason, never a fallback.
            reference = gt.get("reference_answer")
            if not correctness_enabled:
                result["answer_correctness"] = None
                result["answer_correctness_source"] = "disabled"
            elif not reference:
                result["answer_correctness"] = None
                result["answer_correctness_source"] = "unavailable:no_reference_answer"
            else:
                value, source = evaluate_answer_correctness(
                    str(gt.get("query") or ""),
                    result.get("answer_text", "") or "",
                    reference,
                )
                result["answer_correctness"] = value
                result["answer_correctness_source"] = source

        attach_ground_truth(result, q)
        query_results.append(result)
        raw_lines.append({"type": "query_result", **result})

    return raw_lines, query_results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Privacy RAG v1.0 Research Benchmark Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "IMPORTANT: This script collects REAL measurements only.\n"
            "Per-stage latencies come from server-side instrumentation on the\n"
            "terminal SSE frame. E7 runs in-process via RetrievalService\n"
            "modes vector/keyword/hybrid (hybrid = existing RRF);\n"
            "hybrid_rerank does not exist in V1.0. answer_overlap_* metrics\n"
            "are automated silver-label proxies, not human gold labels;\n"
            "unavailable metrics stay null. No measurements are fabricated."
        ),
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="Backend API base URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate setup without sending any queries",
    )
    parser.add_argument(
        "--config",
        default=str(CONFIG_PATH),
        help=f"Benchmark config file (default: {CONFIG_PATH})",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Override run ID (default: auto-generated UUID)",
    )
    parser.add_argument(
        "--experiment",
        choices=("all", "query_pipeline", "E7"),
        default="all",
        help="Run only the HTTP query pipeline or only the E7 ablation (default: all)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Cap the number of manifest queries loaded (0 = all 150)",
    )
    parser.add_argument(
        "--skip-ablation",
        action="store_true",
        help="Skip the E7 in-process retrieval ablation",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Privacy RAG v1.0 Research Benchmark Runner")
    print("=" * 60)
    print("Phase: 3 (ground truth + E7 ablation + silver-label metrics)")
    print("IMPORTANT: Real measurements only. No fabricated results.")
    print("=" * 60)

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"FATAL: Config not found: {config_path}")
        sys.exit(1)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    print(f"[config] loaded {config_path} (version={config.get('version', 'unknown')})")

    # Generate run ID
    run_id = args.run_id or str(uuid.uuid4())[:8]
    print(f"[run_id] {run_id}")

    # Health check (skip in dry-run mode)
    backend_info = {}
    if args.dry_run:
        print("[health] SKIPPED (dry-run mode)")
    else:
        print(f"[health] checking {args.base_url}/readyz...")
        backend_info = check_backend_health(args.base_url)

    # Prepare output directory
    out_dir = prepare_output_dir(run_id)
    print(f"[output] {out_dir}")

    # Build and write run metadata
    metadata = create_run_metadata(run_id, config, backend_info)
    write_run_metadata(out_dir, metadata)

    # Load queries
    queries = load_queries_from_manifest(config)
    if not queries:
        print("FATAL: No queries found in config or manifest")
        sys.exit(1)
    if args.limit and args.limit > 0:
        queries = queries[: args.limit]
        print(f"[queries] limited to {len(queries)} (--limit {args.limit})")
    print(f"[queries] loaded {len(queries)} queries from manifest")

    run_http = args.experiment in ("all", "query_pipeline")
    run_e7 = args.experiment in ("all", "E7") and not args.skip_ablation

    raw_lines: list[dict] = []
    query_results: list[dict] = []
    if run_http:
        print(f"\n[query_pipeline] Starting {'(DRY RUN)' if args.dry_run else ''}")
        print("-" * 60)
        http_raw, http_results = run_experiment(
            args.base_url, queries, config, dry_run=args.dry_run
        )
        raw_lines.extend(http_raw)
        query_results.extend(http_results)
        print("-" * 60)
    if run_e7:
        print(f"\n[E7 ablation] Starting {'(DRY RUN)' if args.dry_run else ''}")
        print("-" * 60)
        e7_raw, e7_results = run_ablation(queries, config, dry_run=args.dry_run)
        raw_lines.extend(e7_raw)
        query_results.extend(e7_results)
        print("-" * 60)
    if not query_results:
        print("FATAL: no experiments selected")
        sys.exit(1)

    http_count = sum(1 for r in query_results if r.get("experiment") != "E7")
    e7_count = len(query_results) - http_count
    print(
        f"[benchmark] Completed {len(query_results)} records "
        f"(http={http_count}, ablation={e7_count})"
    )

    # Write results
    write_raw_results(out_dir, raw_lines)
    summary = build_summary(run_id, query_results, config)
    write_summary_json(out_dir, summary)
    write_summary_csv(out_dir, summary)

    # Final report
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"Run ID:    {run_id}")
    print(f"Output:    {out_dir}")
    print(f"Records:   {summary['total_records']} (http={http_count}, E7={e7_count})")
    print(f"Errors:    {summary['errors']}")
    ttft = summary["timing"]["ttft_ms"]
    print(f"TTFT (ms): p50={ttft['p50']} p95={ttft['p95']} mean={ttft['mean']} n={ttft['n']}")
    print(f"Eval:      {summary['eval_results']}")
    print()
    print("IMPORTANT NOTES:")
    print("  - Per-stage latencies (retrieval, generation, eval) are server-measured;")
    print("    see summary timing.stages (n > 0 means the backend reported them).")
    print("  - E7 runs in-process via RetrievalService modes vector/keyword/hybrid;")
    print("    hybrid IS the existing RRF fusion. hybrid_rerank does not exist in V1.0.")
    print("  - answer_overlap_* are AUTOMATED SILVER-LABEL metrics (lexical overlap")
    print("    of authored reference answers vs retrieved chunk content), NOT human")
    print("    gold labels; unavailable metrics stay null, never zero.")
    print("  - Hallucination guard is ENABLED (judge hallucination flag -> block).")
    print("  - answer_correctness uses the local LLM judge (temperature 0.0) AFTER")
    print("    latency measurement; an unavailable judge leaves it null.")
    print("  - All measurements above are REAL unless --dry-run was used.")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())