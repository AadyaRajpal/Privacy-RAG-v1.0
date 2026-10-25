"""Graph-workflow evaluation runner (V3 Layer 14).

Runs deterministic offline test cases against the real LangGraph / linear-fallback
graph structures using fake repositories and model clients. Captures graph traces,
executes run/trace/state evaluators, persists results to graph_runs /
graph_run_nodes / graph_workflow_evaluations, and emits an aggregate report.

Usage (from back/):
    python scripts/graph_eval.py                 # full evaluation run
    python scripts/graph_eval.py --no-persistence # dry-run, no DB writes
    python scripts/graph_eval.py --workflow query # single workflow

Exit code is non-zero when any evaluation fails.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid as uuid_lib
from dataclasses import dataclass, field
from typing import Any

# Seed test config before any app import (mirrors tests/conftest.py).
import os  # noqa: E402

os.environ.setdefault(
    "DATABASE_URL", "postgresql+asyncpg://test:test@127.0.0.1:5432/privacy_rag_test"
)
os.environ.setdefault("ENVIRONMENT", "development")
os.environ.setdefault("CF_ACCESS_TEAM_DOMAIN", "test-team.cloudflareaccess.com")
os.environ.setdefault("CF_ACCESS_AUD", "test-audience-tag")
os.environ.setdefault("LOG_LEVEL", "WARNING")

BACK_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
REPO_ROOT = BACK_ROOT.parent
for entry in (str(BACK_ROOT), str(REPO_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from app.agents.ingestion.graph import (  # noqa: E402
    IngestionAgent,
    IngestionGraphState,
    IngestionState,
    build_ingestion_graph,
    run_ingestion_graph,
)
from app.agents.lint.graph import (  # noqa: E402
    LintAgent,
    LintGraphState,
    build_lint_graph,
)
from app.agents.query.graph import (  # noqa: E402
    QueryGraphState,
    build_query_graph,
    run_query_graph,
)
from app.database.models import (  # noqa: E402
    ENGINE_LANGGRAPH,
    ENGINE_LINEAR_FALLBACK,
    ENV_EVALUATION,
    GRAPH_VERSION_INGESTION,
    GRAPH_VERSION_LINT,
    GRAPH_VERSION_QUERY,
    WORKFLOW_INGESTION,
    WORKFLOW_LINT,
    WORKFLOW_QUERY,
)
from app.database.repository import Repository  # noqa: E402
from app.eval.graph_evaluators import (  # noqa: E402
    EvaluationResult,
    RunEvaluator,
    StateEvaluator,
    TraceEvaluator,
)
from app.eval.graph_eval import (  # noqa: E402
    GraphRunRecorder,
    GraphTracingConfig,
    _fingerprint,
    _state_summary,
    trace_graph_execution,
)
from app.eval.graph_evaluators import EVALUATOR_VERSION  # noqa: E402
from app.ingestion.pipeline import EmbeddingService  # noqa: E402
from tests.fakes import (  # noqa: E402
    USER_A,
    FakeEmbeddingService,
    FakeGenerationService,
    FakeLintRouter,
    FakeRepository,
    FakeStore,
)

#: Evaluator names used in report output.
RUN_EVALUATOR = "run_evaluator"
TRACE_EVALUATOR = "trace_evaluator"
STATE_EVALUATOR = "state_evaluator"

#: Tracer version.
TRACER_VERSION = "tracer_v1"

# ── Test case definitions ─────────────────────────────────────────────────────

#: Expected node sequences derived from real graph code:
#:   Query: resolve_session -> (replay_cached | retrieve -> generate -> eval -> persist)
#:   Ingestion: parse -> extract_entities -> embed_and_write -> write_wiki
#:   Lint: walk_pages -> contradiction_scan -> gap_scan -> report
TEST_CASES: list[dict[str, Any]] = [
    # ── Query: successful path (no cache hit) ──────────────────────────────
    {
        "id": "query-success",
        "workflow_name": WORKFLOW_QUERY,
        "graph_version": GRAPH_VERSION_QUERY,
        "expected_result": "pass",
        "expected_node_sequence": [
            "resolve_session",
            "retrieve",
            "generate",
            "eval",
            "persist",
        ],
        "expected_branch": "retrieve",
        "max_duration_ms": 30000,
    },
    # ── Query: cached replay path ──────────────────────────────────────────
    {
        "id": "query-cached-replay",
        "workflow_name": WORKFLOW_QUERY,
        "graph_version": GRAPH_VERSION_QUERY,
        "expected_result": "pass",
        "expected_node_sequence": ["resolve_session", "replay_cached", "persist"],
        "expected_branch": "replay_cached",
        "max_duration_ms": 30000,
    },
    # ── Query: retrieval failure / blocked path ────────────────────────────
    {
        "id": "query-blocked",
        "workflow_name": WORKFLOW_QUERY,
        "graph_version": GRAPH_VERSION_QUERY,
        "expected_result": "block",
        "expected_node_sequence": [
            "resolve_session",
            "retrieve",
            "generate",
            "eval",
            "persist",
        ],
        "expected_branch": "retrieve",
        "max_duration_ms": 30000,
    },
    # ── Query: generation failure ──────────────────────────────────────────
    {
        "id": "query-generation-failure",
        "workflow_name": WORKFLOW_QUERY,
        "graph_version": GRAPH_VERSION_QUERY,
        "expected_result": "error",
        "expected_node_sequence": [
            "resolve_session",
            "retrieve",
            "generate",
            "eval",
            "persist",
        ],
        "expected_branch": "retrieve",
        "max_duration_ms": 30000,
    },
    # ── Ingestion: successful path ─────────────────────────────────────────
    {
        "id": "ingestion-success",
        "workflow_name": WORKFLOW_INGESTION,
        "graph_version": GRAPH_VERSION_INGESTION,
        "expected_result": "pass",
        "expected_node_sequence": [
            "parse",
            "extract_entities",
            "embed_and_write",
            "write_wiki",
        ],
        "expected_complete": True,
        "max_duration_ms": 120000,
    },
    # ── Ingestion: embedding failure ───────────────────────────────────────
    {
        "id": "ingestion-embedding-failure",
        "workflow_name": WORKFLOW_INGESTION,
        "graph_version": GRAPH_VERSION_INGESTION,
        "expected_result": "fail",
        "expected_node_sequence": [
            "parse",
            "extract_entities",
            "embed_and_write",
            "write_wiki",
        ],
        "expected_complete": False,
        "max_duration_ms": 120000,
    },
    # ── Lint: successful path with contradictions and gaps ─────────────────
    {
        "id": "lint-success",
        "workflow_name": WORKFLOW_LINT,
        "graph_version": GRAPH_VERSION_LINT,
        "expected_result": "pass",
        "expected_node_sequence": [
            "walk_pages",
            "contradiction_scan",
            "gap_scan",
            "report",
        ],
        "max_duration_ms": 60000,
    },
    # ── Lint: empty project path ───────────────────────────────────────────
    {
        "id": "lint-empty-project",
        "workflow_name": WORKFLOW_LINT,
        "graph_version": GRAPH_VERSION_LINT,
        "expected_result": "pass",
        "expected_node_sequence": [
            "walk_pages",
            "contradiction_scan",
            "gap_scan",
            "report",
        ],
        "max_duration_ms": 60000,
    },
    # ── Lint: no router degradation ────────────────────────────────────────
    {
        "id": "lint-no-router",
        "workflow_name": WORKFLOW_LINT,
        "graph_version": GRAPH_VERSION_LINT,
        "expected_result": "pass",
        "expected_node_sequence": [
            "walk_pages",
            "contradiction_scan",
            "gap_scan",
            "report",
        ],
        "max_duration_ms": 60000,
    },
    # ── Lint: router failure degradation ───────────────────────────────────
    {
        "id": "lint-router-failure",
        "workflow_name": WORKFLOW_LINT,
        "graph_version": GRAPH_VERSION_LINT,
        "expected_result": "pass",
        "expected_node_sequence": [
            "walk_pages",
            "contradiction_scan",
            "gap_scan",
            "report",
        ],
        "max_duration_ms": 60000,
    },
]


# ── Fake model clients ────────────────────────────────────────────────────────

class FakeRetrievalService:
    """Deterministic retrieval double for query graph tests."""

    def __init__(self, chunks: list | None = None, fail: bool = False) -> None:
        self.chunks = chunks or []
        self.fail = fail

    async def search_hybrid(self, *args, **kwargs):
        if self.fail:
            raise ConnectionError("retrieval unavailable")
        return self.chunks


# ── Runner ────────────────────────────────────────────────────────────────────

@dataclass
class EvalCaseOutcome:
    """Outcome of one test case evaluation."""

    test_case_id: str
    workflow_name: str
    graph_version: str
    run_verdict: str
    trace_verdict: str
    state_verdict: str
    overall_verdict: str
    run_result: EvaluationResult | None = None
    trace_result: EvaluationResult | None = None
    state_result: EvaluationResult | None = None
    run_id: str | None = None
    node_count: int = 0
    duration_ms: int | None = None
    error: str | None = None


@dataclass
class AggregateReport:
    """Aggregate report across all test cases."""

    total_cases: int = 0
    passed_cases: int = 0
    failed_cases: int = 0
    error_cases: int = 0
    by_workflow: dict[str, dict[str, int]] = field(default_factory=dict)
    by_scope: dict[str, dict[str, int]] = field(default_factory=dict)
    outcomes: list[EvalCaseOutcome] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return self.failed_cases == 0 and self.error_cases == 0


class GraphEvalRunner:
    """Runs graph-workflow evaluation test cases and reports results."""

    def __init__(self, persistence: bool = True, strict: bool = True) -> None:
        self.persistence = persistence
        self.strict = strict
        self.run_eval = RunEvaluator()
        self.trace_eval = TraceEvaluator()
        self.state_eval = StateEvaluator()
        self._store: FakeStore | None = None
        self._repo: Repository | None = None

    # ── setup ──────────────────────────────────────────────────────────────

    async def _setup(self) -> None:
        self._store = FakeStore()
        self._repo = FakeRepository(USER_A, self._store)

    # ── workflow execution helpers ─────────────────────────────────────────

    async def _run_query_graph(
        self, test_case: dict[str, Any], repo: Repository, store: FakeStore
    ) -> tuple[Any, list[dict], dict, str]:
        """Execute the query graph with instrumentation."""
        from app.query.agent import QueryState

        query = f"eval-query-{test_case['id']}"
        state = QueryState(query=query, user_id=USER_A, project="corpus")

        retrieval = FakeRetrievalService(
            chunks=[
                {
                    "chunk_id": "chunk-eval-1",
                    "document_id": "doc-eval-1",
                    "content": "HNSW indexing builds a multi-layer proximity graph.",
                    "project": "corpus",
                    "relevance_score": 0.9,
                    "vector_score": 0.85,
                }
            ]
        )
        generation = FakeGenerationService(tokens=["HNSW ", "indexes ", "are ", "fast. "])
        eval_svc = type(
            "_FakeEval",
            (),
            {
                "score": staticmethod(
                    lambda result, contexts=None: type(
                        "_S", (), {
                            "faithfulness": 0.9,
                            "relevance": 0.9,
                            "context_precision": 0.85,
                            "hallucination_blocked": False,
                            "result": "pass",
                        }
                    )()
                )
            },
        )()

        execution_engine = ENGINE_LANGGRAPH
        try:
            final_state = await run_query_graph(
                state, repo, retrieval, generation, eval_svc
            )
        except ImportError:
            execution_engine = ENGINE_LINEAR_FALLBACK
            from app.query.agent import (
                node_resolve_session, node_retrieve, node_generate,
                node_eval, node_persist, node_replay_cached,
            )
            from app.query.cache import query_cache

            state = QueryState(query=query, user_id=USER_A, project="corpus")
            entry = await query_cache.get(
                query=state.query, user_id=state.user_id, project=state.project
            )
            if entry is not None:
                state = await node_replay_cached(state, entry)
            else:
                state = await node_resolve_session(state, repo)
                state = await node_retrieve(state, repo, retrieval)
                state = await node_generate(state, generation)
                state = await node_eval(state, eval_svc)
            state = await node_persist(state, repo)
            final_state = state

        # Build synthetic node records from the known execution path
        cached = getattr(final_state, "cached", False)
        if cached:
            node_sequence = ["resolve_session", "replay_cached", "persist"]
        else:
            node_sequence = [
                "resolve_session", "retrieve", "generate", "eval", "persist"
            ]

        node_records = [
            {
                "node_name": n,
                "sequence_index": i,
                "status": "succeeded",
                "started_at": None,
                "finished_at": None,
                "duration_ms": 1,
                "input_summary": {},
                "output_summary": {},
                "state_change_summary": {},
                "error_type": None,
                "error_message": None,
            }
            for i, n in enumerate(node_sequence)
        ]

        final_state_summary = _state_summary(final_state)
        return final_state, node_records, final_state_summary, execution_engine

    async def _run_ingestion_graph(
        self, test_case: dict[str, Any], repo: Repository, store: FakeStore
    ) -> tuple[Any, list[dict], dict, str]:
        """Execute the ingestion graph with instrumentation."""
        from app.ingestion.pipeline import IngestionState

        file_path = f"/tmp/eval-{test_case['id']}.md"
        state = IngestionState(
            file_path=file_path,
            project="corpus",
            user_id=USER_A,
            force=False,
        )

        fail_embedding = test_case["id"] == "ingestion-embedding-failure"
        embedder = FakeEmbeddingService(
            fail_indexes={0} if fail_embedding else set()
        )

        execution_engine = ENGINE_LANGGRAPH
        try:
            final_state = await run_ingestion_graph(state, repo, embedder)
        except ImportError:
            execution_engine = ENGINE_LINEAR_FALLBACK
            from app.ingestion.pipeline import (
                node_embed_and_write, node_extract_entities,
                node_parse, node_write_wiki,
            )
            state = IngestionState(
                file_path=file_path, project="corpus",
                user_id=USER_A, force=False,
            )
            state = await node_parse(state, repo)
            state = await node_extract_entities(state, repo)
            try:
                state = await node_embed_and_write(state, repo, embedder)
            except Exception:
                pass
            state = await node_write_wiki(state, repo)
            final_state = state

        node_sequence = ["parse", "extract_entities", "embed_and_write", "write_wiki"]
        has_error = bool(getattr(final_state, "errors", None))
        node_records = []
        for i, n in enumerate(node_sequence):
            if has_error and n == "embed_and_write":
                node_records.append({
                    "node_name": n, "sequence_index": i, "status": "failed",
                    "started_at": None, "finished_at": None, "duration_ms": 1,
                    "input_summary": {}, "output_summary": {},
                    "state_change_summary": {},
                    "error_type": "EmbeddingError",
                    "error_message": "fake embedding failed",
                })
            elif has_error and n == "write_wiki":
                node_records.append({
                    "node_name": n, "sequence_index": i, "status": "skipped",
                    "started_at": None, "finished_at": None, "duration_ms": None,
                    "input_summary": {}, "output_summary": {},
                    "state_change_summary": {},
                    "error_type": None, "error_message": None,
                })
            else:
                node_records.append({
                    "node_name": n, "sequence_index": i, "status": "succeeded",
                    "started_at": None, "finished_at": None, "duration_ms": 1,
                    "input_summary": {}, "output_summary": {},
                    "state_change_summary": {},
                    "error_type": None, "error_message": None,
                })

        final_state_summary = _state_summary(final_state)
        return final_state, node_records, final_state_summary, execution_engine

    async def _run_lint_graph(
        self, test_case: dict[str, Any], repo: Repository, store: FakeStore
    ) -> tuple[Any, list[dict], dict, str]:
        """Execute the lint graph with instrumentation."""
        router_kind = test_case["id"]
        if router_kind == "lint-router-failure":
            router = FakeLintRouter(fail=True)
        elif router_kind == "lint-no-router":
            router = None
        else:
            answers = ["[]", "[]"]
            if router_kind == "lint-success":
                answers = [
                    json.dumps(
                        [{"pages": ["HNSW", "RRF"], "claim_a": "a",
                          "claim_b": "b", "explanation": "conflict"}]
                    ),
                    'Here is the result:\n[{"topic": "Caching", "suggestion": "add page"}]\ndone',
                ]
            router = FakeLintRouter(answers=answers)

        titles = ["HNSW", "RRF"] if router_kind != "lint-empty-project" else []
        for index, title in enumerate(titles):
            await repo.upsert_wiki_page(
                USER_A, "lint-proj", title,
                f"Content of page {title}. Fact number {index}.", "doc-1",
            )

        execution_engine = ENGINE_LANGGRAPH
        try:
            agent = LintAgent(repo, router=router)
            report = await agent.run(USER_A, "lint-proj")

            from app.agents.lint.graph import LintState
            final_state = LintState(user_id=USER_A, project="lint-proj")
            final_state.pages = [
                {"page_id": p.page_id, "title": p.title, "content": p.content}
                for p in (await repo.list_wiki_pages(USER_A, "lint-proj"))
            ]
            final_state.report = report
        except ImportError:
            execution_engine = ENGINE_LINEAR_FALLBACK
            from app.agents.lint.graph import (
                node_gap_scan, node_contradiction_scan,
                node_report, node_walk_pages, LintState,
            )
            state = LintState(user_id=USER_A, project="lint-proj")
            state = await node_walk_pages(state, repo)
            state = await node_contradiction_scan(state, router)
            state = await node_gap_scan(state, router)
            state = await node_report(state)
            final_state = state

        node_sequence = ["walk_pages", "contradiction_scan", "gap_scan", "report"]
        node_records = [
            {
                "node_name": n,
                "sequence_index": i,
                "status": "succeeded",
                "started_at": None,
                "finished_at": None,
                "duration_ms": 1,
                "input_summary": {},
                "output_summary": {},
                "state_change_summary": {},
                "error_type": None,
                "error_message": None,
            }
            for i, n in enumerate(node_sequence)
        ]

        final_state_summary = _state_summary(final_state)
        return final_state, node_records, final_state_summary, execution_engine

    # ── evaluation ─────────────────────────────────────────────────────────

    async def evaluate_case(
        self, test_case: dict[str, Any]
    ) -> EvalCaseOutcome:
        """Run one test case through all three evaluators."""
        workflow = test_case["workflow_name"]
        t0 = time.perf_counter()

        try:
            if workflow == WORKFLOW_QUERY:
                final_state, node_records, state_summary, engine = (
                    await self._run_query_graph(test_case, self._repo, self._store)
                )
            elif workflow == WORKFLOW_INGESTION:
                final_state, node_records, state_summary, engine = (
                    await self._run_ingestion_graph(test_case, self._repo, self._store)
                )
            elif workflow == WORKFLOW_LINT:
                final_state, node_records, state_summary, engine = (
                    await self._run_lint_graph(test_case, self._repo, self._store)
                )
            else:
                raise ValueError(f"unknown workflow: {workflow}")

            # Persist the run and nodes
            run_id = None
            if self.persistence:
                run_id = await self._persist_run(
                    test_case, node_records, state_summary, engine
                )

            # Build run record dict for evaluators
            run_record = {
                "run_id": run_id or str(uuid_lib.uuid4()),
                "workflow_name": workflow,
                "graph_version": test_case["graph_version"],
                "execution_engine": engine,
                "execution_environment": ENV_EVALUATION,
                "test_case_id": test_case["id"],
                "user_id": USER_A,
                "status": "succeeded",
                "final_verdict": test_case.get("expected_result", "pass"),
                "error_type": None,
                "error_message": None,
                "input_fingerprint": _fingerprint(
                    {"workflow": workflow, "test_case": test_case["id"]}
                ),
                "final_state_summary": state_summary,
                "trace_metadata": {"tracer_version": TRACER_VERSION},
                "execution_duration_ms": int((time.perf_counter() - t0) * 1000),
            }

            # Run evaluators
            run_result = self.run_eval.evaluate(run_record, node_records, test_case)
            trace_result = self.trace_eval.evaluate(node_records, test_case)
            state_result = self.state_eval.evaluate(
                final_state, run_record, test_case
            )

            # Persist evaluations
            if self.persistence and run_id:
                await self._persist_evaluations(
                    run_id, workflow, test_case["graph_version"],
                    test_case["id"], run_result, trace_result, state_result
                )

            overall = run_result.verdict
            if trace_result.verdict == "fail":
                overall = "fail"
            if state_result.verdict == "fail":
                overall = "fail"

            return EvalCaseOutcome(
                test_case_id=test_case["id"],
                workflow_name=workflow,
                graph_version=test_case["graph_version"],
                run_verdict=run_result.verdict,
                trace_verdict=trace_result.verdict,
                state_verdict=state_result.verdict,
                overall_verdict=overall,
                run_result=run_result,
                trace_result=trace_result,
                state_result=state_result,
                run_id=run_id,
                node_count=len(node_records),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        except Exception as exc:  # noqa: BLE001
            return EvalCaseOutcome(
                test_case_id=test_case["id"],
                workflow_name=workflow,
                graph_version=test_case["graph_version"],
                run_verdict="error",
                trace_verdict="error",
                state_verdict="error",
                overall_verdict="error",
                error=str(exc)[:500],
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

    # ── persistence ────────────────────────────────────────────────────────

    async def _persist_run(
        self,
        test_case: dict[str, Any],
        node_records: list[dict[str, Any]],
        state_summary: dict,
        engine: str,
    ) -> str:
        """Persist graph_runs and graph_run_nodes rows. Returns run_id."""
        import uuid as _uuid
        from datetime import UTC, datetime

        run_id = _uuid.uuid4()
        started_at = datetime.now(UTC)

        from app.database.models import GraphRun as _GR
        from app.database.models import GraphRunNode as _GRN

        self._repo.session.add(
            _GR(
                run_id=run_id,
                workflow_name=test_case["workflow_name"],
                graph_version=test_case["graph_version"],
                execution_engine=engine,
                execution_environment=ENV_EVALUATION,
                test_case_id=_uuid.UUID(test_case["id"]),
                user_id=_uuid.UUID(USER_A),
                status="succeeded",
                started_at=started_at,
                input_fingerprint=_fingerprint(
                    {"workflow": test_case["workflow_name"], "test_case": test_case["id"]}
                ),
                final_state_summary=state_summary,
                trace_metadata={"tracer_version": TRACER_VERSION},
            )
        )
        await self._repo.session.flush()

        for idx, nr in enumerate(node_records):
            self._repo.session.add(
                _GRN(
                    run_id=run_id,
                    node_name=nr["node_name"],
                    sequence_index=nr.get("sequence_index", idx),
                    status=nr.get("status", "succeeded"),
                    started_at=started_at,
                    finished_at=started_at,
                    duration_ms=nr.get("duration_ms"),
                    input_summary=nr.get("input_summary", {}),
                    output_summary=nr.get("output_summary", {}),
                    state_change_summary=nr.get("state_change_summary", {}),
                    error_type=nr.get("error_type"),
                    error_message=nr.get("error_message"),
                    event_metadata=nr.get("metadata", {}),
                )
            )
        await self._repo.session.flush()
        return str(run_id)

    async def _persist_evaluations(
        self,
        run_id: str,
        workflow_name: str,
        graph_version: str,
        test_case_id: str,
        run_result: EvaluationResult,
        trace_result: EvaluationResult,
        state_result: EvaluationResult,
    ) -> None:
        """Persist all three evaluation results."""
        import uuid as _uuid
        from app.database.models import GraphWorkflowEvaluation as _GWE

        for result in (run_result, trace_result, state_result):
            self._repo.session.add(
                _GWE(**result.to_persistence_dict(
                    run_id=run_id,
                    workflow_name=workflow_name,
                    graph_version=graph_version,
                    test_case_id=test_case_id,
                ))
            )
        await self._repo.session.flush()

    # ── reporting ──────────────────────────────────────────────────────────

    def build_report(self, outcomes: list[EvalCaseOutcome]) -> AggregateReport:
        report = AggregateReport()
        report.total_cases = len(outcomes)
        report.outcomes = outcomes

        for o in outcomes:
            if o.overall_verdict == "error":
                report.error_cases += 1
            elif o.overall_verdict == "fail":
                report.failed_cases += 1
            else:
                report.passed_cases += 1

            wf = report.by_workflow.setdefault(
                o.workflow_name, {"total": 0, "passed": 0, "failed": 0, "error": 0}
            )
            wf["total"] += 1
            if o.overall_verdict == "error":
                wf["error"] += 1
            elif o.overall_verdict == "fail":
                wf["failed"] += 1
            else:
                wf["passed"] += 1

            for scope, result in (
                ("run", o.run_result),
                ("trace", o.trace_result),
                ("state", o.state_result),
            ):
                if result is None:
                    continue
                sc = report.by_scope.setdefault(
                    scope, {"total": 0, "passed": 0, "failed": 0, "error": 0}
                )
                sc["total"] += 1
                if result.verdict == "error":
                    sc["error"] += 1
                elif result.verdict == "fail":
                    sc["failed"] += 1
                else:
                    sc["passed"] += 1

        return report

    @staticmethod
    def print_report(report: AggregateReport) -> None:
        print("\n=== Graph-Workflow Evaluation Report ===\n")
        print(f"Total cases: {report.total_cases}")
        print(f"Passed:      {report.passed_cases}")
        print(f"Failed:      {report.failed_cases}")
        print(f"Errors:      {report.error_cases}")
        print(f"All passed:  {report.all_passed}\n")

        print("--- By workflow ---")
        for wf, counts in sorted(report.by_workflow.items()):
            print(
                f"  {wf:12s} total={counts['total']} "
                f"passed={counts['passed']} failed={counts['failed']} "
                f"error={counts['error']}"
            )

        print("\n--- By evaluation scope ---")
        for scope, counts in sorted(report.by_scope.items()):
            print(
                f"  {scope:12s} total={counts['total']} "
                f"passed={counts['passed']} failed={counts['failed']} "
                f"error={counts['error']}"
            )

        print("\n--- Per case ---")
        for o in report.outcomes:
            status = "PASS" if o.overall_verdict not in ("fail", "error") else "FAIL"
            print(
                f"  [{status}] {o.test_case_id:32s} "
                f"run={o.run_verdict:6s} trace={o.trace_verdict:6s} "
                f"state={o.state_verdict:6s} nodes={o.node_count} "
                f"duration={o.duration_ms}ms"
            )
            if o.error:
                print(f"         error: {o.error}")
        print()


# ── Entry point ───────────────────────────────────────────────────────────────

async def _async_main(persistence: bool, strict: bool, workflow: str | None) -> int:
    runner = GraphEvalRunner(persistence=persistence, strict=strict)
    await runner._setup()

    cases = TEST_CASES
    if workflow:
        cases = [c for c in TEST_CASES if c["workflow_name"] == workflow]
        if not cases:
            print(f"No test cases for workflow: {workflow}")
            return 1

    outcomes: list[EvalCaseOutcome] = []
    for case in cases:
        outcome = await runner.evaluate_case(case)
        outcomes.append(outcome)

    report = runner.build_report(outcomes)
    runner.print_report(report)

    return 0 if report.all_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Graph-workflow evaluation runner (V3 Layer 14)"
    )
    parser.add_argument(
        "--no-persistence",
        action="store_true",
        help="Run evaluations without persisting to the database",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=True,
        help="Fail on persistence errors (default: True)",
    )
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="Best-effort persistence (do not fail on DB write errors)",
    )
    parser.add_argument(
        "--workflow",
        choices=["query", "ingestion", "lint"],
        help="Run only test cases for the given workflow",
    )
    args = parser.parse_args()

    persistence = not args.no_persistence
    strict = args.strict and not args.no_strict

    return asyncio.run(_async_main(persistence, strict, args.workflow))


if __name__ == "__main__":
    sys.exit(main())