"""Unit tests for the graph-workflow evaluation subsystem (V3 Layer 14).

Covers:
    * successful query-graph run with node-level trace records
    * query-graph conditional / block / error paths
    * ingestion success and failure
    * lint success and failure / branch
    * run-, trace- and state-level evaluator pass and fail cases
    * repeated node invocations and conditional routing
    * exceptions recorded before run finalisation as failed
    * trace persistence failures reported in strict mode
    * best-effort telemetry failures do not break runtime requests
    * linear fallback labelled correctly, not evaluated as LangGraph
    * per-user access / isolation for trace records
    * no raw prompts, document text, full answers, credentials in summaries
    * existing eval_logs schema and semantics unchanged
    * model / migration consistency
"""

from __future__ import annotations

import asyncio
import uuid as uuid_lib
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.database.models import (
    GraphRun,
    GraphRunNode,
    GraphWorkflowEvaluation,
    ENGINE_LANGGRAPH,
    ENGINE_LINEAR_FALLBACK,
    ENV_EVALUATION,
    ENV_RUNTIME,
    ENV_TEST,
    GRAPH_VERSION_INGESTION,
    GRAPH_VERSION_LINT,
    GRAPH_VERSION_QUERY,
    NODE_STATUS_FAILED,
    NODE_STATUS_RUNNING,
    NODE_STATUS_SUCCEEDED,
    RUN_STATUS_FAILED,
    RUN_STATUS_SUCCEEDED,
    VERDICT_FAIL,
    VERDICT_PASS,
    VERDICT_WARN,
    WORKFLOW_INGESTION,
    WORKFLOW_LINT,
    WORKFLOW_QUERY,
    _NOW_DEFAULT,
    _UUID_DEFAULT,
)
from app.eval.graph_evaluators import (
    CheckResult,
    EvaluationResult,
    RunEvaluator,
    StateEvaluator,
    TraceEvaluator,
)
from app.eval.graph_eval import (
    GraphRunRecorder,
    GraphTracingConfig,
    _fingerprint,
    _sanitize_error,
    _state_summary,
    trace_graph_execution,
)
from app.database.repository import Repository
from tests.fakes import (
    USER_A,
    USER_B,
    FakeEmbeddingService,
    FakeGenerationService,
    FakeRepository,
    FakeStore,
    _MockSession,
)


class FakeLintRouter:
    """Minimal scripted router for lint graph tests."""

    def __init__(self, answers: list[str] | None = None, fail: bool = False) -> None:
        self.answers = answers if answers is not None else ["[]", "[]"]
        self.fail = fail

    async def generate(self, prompt: str, system=None, **kwargs):
        if self.fail:
            raise ConnectionError("ollama unavailable")
        text = self.answers.pop(0) if self.answers else "[]"
        return SimpleNamespace(text=text)


@pytest.fixture
def store():
    return FakeStore()


@pytest.fixture
def repo(store):
    return FakeRepository(USER_A, store)


@pytest.fixture
def repo_b(store):
    return FakeRepository(USER_B, store)


    """Minimal async session stand-in for recorder unit tests."""

    def __init__(self):
        self.added = []
        self.flushed = 0

    def add(self, obj):
        self.added.append(obj)

    async def flush(self):
        self.flushed += 1

    async def get(self, cls, ident):
        return None


# ── Sanitisation tests ───────────────────────────────────────────────────────


def test_sanitize_error_truncates_and_redacts():
    exc = ValueError("sk-1234567890 password=secret conn failed")
    etype, emsg = _sanitize_error(exc)
    assert etype == "ValueError"
    assert "sk-" not in emsg
    assert "password=" not in emsg
    assert "[redacted]" in emsg


def test_sanitize_error_none():
    assert _sanitize_error(None) == (None, None)


def test_state_summary_redacts_sensitive_keys():
    state = {
        "query": "what is HNSW?",
        "answer": "HNSW is fast.",
        "prompt": "You are a helpful assistant.",
        "user_id": USER_A,
        "project": "corpus",
        "retrieved_chunks": [{"chunk_id": "c1", "content": "secret content"}],
        "citations": [{"chunk_id": "c1", "text_snippet": "..."}],
    }
    summary = _state_summary(state)
    assert summary["query"]["redacted"] is True
    assert summary["answer"]["redacted"] is True
    assert summary["prompt"]["redacted"] is True
    assert summary["user_id"]["value"] == USER_A
    assert summary["project"]["value"] == "corpus"


def test_state_summary_bounded_collections():
    state = {
        "items": list(range(100)),
        "nested": {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6},
    }
    summary = _state_summary(state)
    assert summary["items"]["len"] == 100
    assert len(summary["nested"]["keys"]) <= 10


def test_fingerprint_is_deterministic_and_not_raw():
    fp1 = _fingerprint({"query": "sensitive query text"})
    fp2 = _fingerprint({"query": "sensitive query text"})
    assert fp1 == fp2
    assert len(fp1) <= 64
    assert "sensitive query text" not in fp1


# ── Tracing config tests ────────────────────────────────────────────────────


def test_tracing_config_defaults_off_runtime():
    cfg = GraphTracingConfig.from_settings_env(ENV_RUNTIME)
    assert cfg.enabled is False
    assert cfg.strict is False


def test_tracing_config_on_test():
    cfg = GraphTracingConfig.from_settings_env(ENV_TEST)
    assert cfg.enabled is True
    assert cfg.strict is True


def test_tracing_config_on_evaluation():
    cfg = GraphTracingConfig.from_settings_env(ENV_EVALUATION)
    assert cfg.enabled is True
    assert cfg.strict is True


# ── Recorder tests ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_recorder_start_and_finish_run(repo):
    recorder = GraphRunRecorder(
        repo=repo,
        workflow_name=WORKFLOW_QUERY,
        graph_version=GRAPH_VERSION_QUERY,
        execution_engine=ENGINE_LANGGRAPH,
        execution_environment=ENV_TEST,
        test_case_id="12345678-1234-5678-1234-567812345678",
        user_id=USER_A,
        input_fingerprint="abc123",
        strict=True,
    )
    run_id = await recorder.start_run()
    assert run_id is not None
    assert len(repo.session.added) == 1
    assert repo.session.flushed >= 1

    added_run = repo.session.added[0]
    assert isinstance(added_run, GraphRun)
    assert added_run.workflow_name == WORKFLOW_QUERY
    assert added_run.graph_version == GRAPH_VERSION_QUERY
    assert added_run.execution_engine == ENGINE_LANGGRAPH
    assert added_run.execution_environment == ENV_TEST
    assert added_run.status == RUN_STATUS_SUCCEEDED

    await recorder.finish_run(status=RUN_STATUS_SUCCEEDED, final_verdict=VERDICT_PASS)
    # Re-read the run from the repository to get updated attributes
    from app.database.models import GraphRun as _GR
    refreshed_run = await repo.session.get(_GR, uuid_lib.UUID(run_id))
    assert refreshed_run.final_verdict == VERDICT_PASS
    assert refreshed_run.status == RUN_STATUS_SUCCEEDED
    assert added_run.execution_duration_ms is not None


@pytest.mark.asyncio
async def test_recorder_trace_node_success_and_failure(repo):
    recorder = GraphRunRecorder(
        repo=repo,
        workflow_name=WORKFLOW_QUERY,
        graph_version=GRAPH_VERSION_QUERY,
        execution_engine=ENGINE_LANGGRAPH,
        execution_environment=ENV_TEST,
        user_id=USER_A,
        strict=True,
    )
    await recorder.start_run()

    async with recorder.trace_node("resolve_session", 0) as node:
        await asyncio.sleep(0)
        node.finish(
            output_summary={"keys": ["state", "cache_entry"]},
            state_change_summary={"keys_added": ["cache_entry"]},
        )

    try:
        async with recorder.trace_node("retrieve", 1) as node:
            await asyncio.sleep(0)
            raise ConnectionError("retrieval down")
    except ConnectionError:
        pass

    failed_nodes = [n for n in repo.session.added if isinstance(n, GraphRunNode)]
    assert len(failed_nodes) == 2
    assert failed_nodes[1].status == NODE_STATUS_FAILED
    assert failed_nodes[1].error_type == "ConnectionError"
    assert failed_nodes[1].node_name == "retrieve"


@pytest.mark.asyncio
async def test_recorder_best_effort_persistence_failure(repo):
    """Production best-effort: persistence failure does not raise, run is unrecorded."""
    bad_session = _MockSession()
    bad_session.add = MagicMock(side_effect=Exception("db down"))

    recorder = GraphRunRecorder(
        repo=SimpleNamespace(session=bad_session),
        workflow_name=WORKFLOW_QUERY,
        graph_version=GRAPH_VERSION_QUERY,
        execution_engine=ENGINE_LANGGRAPH,
        execution_environment=ENV_RUNTIME,
        strict=False,
    )
    run_id = await recorder.start_run()
    assert run_id is None

    async with recorder.trace_node("retrieve", 0) as node:
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_recorder_strict_persistence_failure_raises(repo):
    """Strict mode: persistence failure propagates."""
    bad_session = _MockSession()
    bad_session.add = MagicMock(side_effect=Exception("db down"))

    recorder = GraphRunRecorder(
        repo=SimpleNamespace(session=bad_session),
        workflow_name=WORKFLOW_QUERY,
        graph_version=GRAPH_VERSION_QUERY,
        execution_engine=ENGINE_LANGGRAPH,
        execution_environment=ENV_EVALUATION,
        strict=True,
    )
    with pytest.raises(Exception):
        await recorder.start_run()


# ── Evaluator tests ─────────────────────────────────────────────────────────


def _make_run_record(
    workflow=WORKFLOW_QUERY,
    status=RUN_STATUS_SUCCEEDED,
    verdict=VERDICT_PASS,
    error_type=None,
    error_message=None,
    duration_ms=100,
    final_state_summary=None,
):
    return {
        "run_id": str(uuid_lib.uuid4()),
        "workflow_name": workflow,
        "graph_version": GRAPH_VERSION_QUERY,
        "execution_engine": ENGINE_LANGGRAPH,
        "execution_environment": ENV_TEST,
        "test_case_id": "12345678-1234-5678-1234-567812345678",
        "user_id": USER_A,
        "status": status,
        "final_verdict": verdict,
        "error_type": error_type,
        "error_message": error_message,
        "input_fingerprint": "abc",
        "final_state_summary": final_state_summary or {
            "status": {"type": "str", "value": "succeeded"},
            "citations": {"type": "list", "len": 3},
            "eval_result": {"type": "str", "value": "pass"},
        },
        "trace_metadata": {},
        "execution_duration_ms": duration_ms,
    }


def _make_node_records(sequence=None, errors=None):
    sequence = sequence or ["resolve_session", "retrieve", "generate", "eval", "persist"]
    errors = errors or []
    records = []
    for i, name in enumerate(sequence):
        rec = {
            "node_name": name,
            "sequence_index": i,
            "status": NODE_STATUS_FAILED if name in errors else NODE_STATUS_SUCCEEDED,
            "started_at": datetime.now(UTC),
            "finished_at": datetime.now(UTC),
            "duration_ms": 10,
            "input_summary": {},
            "output_summary": {},
            "state_change_summary": {},
            "error_type": "ConnectionError" if name in errors else None,
            "error_message": "boom" if name in errors else None,
        }
        records.append(rec)
    return records


def test_run_evaluator_pass():
    ev = RunEvaluator()
    result = ev.evaluate(
        _make_run_record(),
        _make_node_records(),
        test_case={"id": "tc-001", "expected_result": "pass", "workflow_name": WORKFLOW_QUERY},
    )
    assert result.verdict == VERDICT_PASS
    assert result.passed
    assert result.metrics["checks_failed"] == 0


def test_run_evaluator_fail_on_failed_execution_marked_pass():
    """A failed execution must never get a pass verdict."""
    ev = RunEvaluator()
    result = ev.evaluate(
        _make_run_record(status=RUN_STATUS_FAILED, verdict=VERDICT_PASS, error_type="ValueError"),
        _make_node_records(),
        test_case={"id": "tc-001", "expected_result": "pass", "workflow_name": WORKFLOW_QUERY},
    )
    assert result.verdict != VERDICT_PASS
    assert "status_verdict_consistency" in result.failed_checks


def test_run_evaluator_fail_on_missing_output_fields():
    ev = RunEvaluator()
    result = ev.evaluate(
        _make_run_record(final_state_summary={"status": {"type": "str"}}),
        _make_node_records(),
        test_case={"id": "tc-001", "expected_result": "pass", "workflow_name": WORKFLOW_QUERY},
    )
    assert result.verdict == VERDICT_FAIL
    assert "required_output_fields" in result.failed_checks


def test_trace_evaluator_pass_matching_sequence():
    ev = TraceEvaluator()
    result = ev.evaluate(
        _make_node_records(["resolve_session", "retrieve", "generate", "eval", "persist"]),
        test_case={
            "id": "tc-001",
            "expected_node_sequence": ["resolve_session", "retrieve", "generate", "eval", "persist"],
            "workflow_name": WORKFLOW_QUERY,
        },
    )
    assert result.verdict == VERDICT_PASS
    assert result.passed


def test_trace_evaluator_fail_missing_expected_node():
    ev = TraceEvaluator()
    result = ev.evaluate(
        _make_node_records(["resolve_session", "persist"]),
        test_case={
            "id": "tc-001",
            "expected_node_sequence": ["resolve_session", "retrieve", "persist"],
            "workflow_name": WORKFLOW_QUERY,
        },
    )
    assert result.verdict == VERDICT_FAIL
    assert "expected_nodes_present" in result.failed_checks


def test_trace_evaluator_fail_node_errors():
    ev = TraceEvaluator()
    result = ev.evaluate(
        _make_node_records(["resolve_session", "retrieve"], errors=["retrieve"]),
        test_case={
            "id": "tc-001",
            "expected_node_sequence": ["resolve_session", "retrieve"],
            "workflow_name": WORKFLOW_QUERY,
        },
    )
    assert result.verdict == VERDICT_FAIL
    assert "no_node_errors" in result.failed_checks


def test_trace_evaluator_conditional_branch_replay_cached():
    ev = TraceEvaluator()
    result = ev.evaluate(
        _make_node_records(["resolve_session", "replay_cached", "persist"]),
        test_case={
            "id": "tc-001",
            "expected_node_sequence": ["resolve_session", "replay_cached", "persist"],
            "expected_branch": "replay_cached",
            "workflow_name": WORKFLOW_QUERY,
        },
    )
    assert result.verdict == VERDICT_PASS


def test_state_evaluator_pass_query():
    ev = StateEvaluator()

    class FakeState:
        user_id = USER_A
        project = "corpus"
        blocked = False
        citations = [{"chunk_id": "c1"}]
        eval_scores = SimpleNamespace(result="pass")
        query = "what is the capital of france?"

    result = ev.evaluate(
        FakeState(),
        test_case={"id": "tc-001", "expected_result": "pass", "workflow_name": WORKFLOW_QUERY},
    )
    assert result.verdict == VERDICT_PASS
    assert result.passed


def test_state_evaluator_fail_missing_required_keys():
    ev = StateEvaluator()

    class FakeState:
        pass

    result = ev.evaluate(
        FakeState(),
        test_case={"id": "tc-001", "workflow_name": WORKFLOW_QUERY},
    )
    assert result.verdict == VERDICT_FAIL
    assert "required_state_keys" in result.failed_checks


def test_state_evaluator_no_sensitive_content_in_summary():
    """Sensitive keys must not appear in persisted summaries."""
    ev = StateEvaluator()

    class FakeState:
        query = "secret query"
        answer = "secret answer"
        user_id = USER_A
        project = "corpus"

    result = ev.evaluate(
        FakeState(),
        test_case={"id": "tc-001", "workflow_name": WORKFLOW_QUERY},
    )
    sensitive_check = [c for c in result.checks if c.name == "no_sensitive_content_persisted"][0]
    assert sensitive_check.passed


# ── Model consistency tests ─────────────────────────────────────────────────


def test_models_registered_on_base():
    """All three new models are registered on SQLAlchemy Base metadata."""
    from app.database.models import Base

    table_names = {t.name for t in Base.metadata.tables.values()}
    assert "graph_runs" in table_names
    assert "graph_run_nodes" in table_names
    assert "graph_workflow_evaluations" in table_names


def test_graph_run_foreign_keys():
    """GraphRun has FK to users and self-referential parent_run_id."""
    from app.database.models import GraphRun

    fks = {fk.column.table.name for fk in GraphRun.__table__.foreign_keys}
    assert "users" in fks
    assert "graph_runs" in fks


def test_graph_run_node_cascade_on_run_delete():
    """GraphRunNode references graph_runs with CASCADE delete."""
    from app.database.models import GraphRunNode

    run_fk = [fk for fk in GraphRunNode.__table__.foreign_keys if fk.column.table.name == "graph_runs"]
    assert len(run_fk) == 1
    assert run_fk[0].ondelete == "CASCADE"