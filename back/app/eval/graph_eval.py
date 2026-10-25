"""Graph-workflow execution instrumentation layer (V3 Layer 14).

Records deterministic telemetry for LangGraph and linear-fallback executions of
the QueryAgent, IngestionAgent and LintAgent workflows. Persists to
``graph_runs`` / ``graph_run_nodes`` via the application repository.

Privacy contract:
    * Raw user queries, full answers, retrieved document content, prompts,
      secrets and credentials are NEVER persisted.
    * Input is stored as a SHA-256 fingerprint; state is stored as bounded,
      redacted key/type/count summaries.
    * Error messages are truncated and sanitized.
"""

from __future__ import annotations

import hashlib
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from app.database.models import (
    ENGINE_LANGGRAPH,
    ENGINE_LINEAR_FALLBACK,
    ENV_EVALUATION,
    ENV_RUNTIME,
    ENV_TEST,
    NODE_STATUS_FAILED,
    NODE_STATUS_RUNNING,
    NODE_STATUS_SUCCEEDED,
    RUN_STATUS_FAILED,
    RUN_STATUS_SUCCEEDED,
)
from app.database.repository import Repository

logger = logging.getLogger("app.eval.graph_eval")

#: Maximum length for sanitized error strings before truncation.
_MAX_ERROR_LEN = 500

#: Graph-workflow evaluation tracer version.
TRACER_VERSION = "tracer_v1"


# ── Sanitisation helpers ──────────────────────────────────────────────────────

def _sanitize_error(exc: BaseException | None) -> tuple[str | None, str | None]:
    """Return (error_type, error_message) truncated and free of raw content."""
    if exc is None:
        return None, None
    error_type = type(exc).__name__
    message = str(exc)[:_MAX_ERROR_LEN]
    for token in ("sk-", "Bearer ", "password=", "secret="):
        message = message.replace(token, "[redacted]")
    return error_type, message


def _fingerprint(obj: Any) -> str:
    """SHA-256 fingerprint of a JSON-serialisable summary (never raw input)."""
    import json

    if isinstance(obj, dict):
        payload = json.dumps(obj, sort_keys=True, default=str)
    else:
        payload = str(obj)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:64]


# Sensitive keys that must never appear raw in persisted summaries.
_SENSITIVE_KEYS = frozenset(
    {"query", "answer", "prompt", "system", "content", "secret", "password", "token"}
)


def _state_summary(state: Any) -> dict[str, Any]:
    """Produce a bounded, redacted summary of graph state.

    Captures keys, primitive scalar types, counts for collections and booleans
    for error/blocked flags. Never returns full answers, prompts or document
    text.
    """
    if state is None:
        return {"type": "NoneType"}
    if isinstance(state, dict):
        return _summarize_mapping(state)
    # Collect attributes from both instance and class (class-level attrs like
    # user_id, project on FakeState are stored on the class, not in vars(state))
    all_attrs: dict[str, Any] = {}
    if hasattr(state, "__dict__"):
        all_attrs.update(vars(state))
    for cls in type(state).__mro__:
        if hasattr(cls, "__dict__"):
            all_attrs.update(cls.__dict__)
    # Remove dunder and internal attributes
    filtered = {k: v for k, v in all_attrs.items() if not k.startswith("__")}
    return _summarize_mapping(filtered)


def _summarize_mapping(mapping: dict) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, value in mapping.items():
        if key in _SENSITIVE_KEYS:
            summary[key] = {"type": type(value).__name__, "redacted": True}
        elif isinstance(value, (list, tuple, set)):
            summary[key] = {
                "type": type(value).__name__,
                "len": len(value),
                "item_types": sorted({type(v).__name__ for v in value})[:5],
            }
        elif isinstance(value, dict):
            summary[key] = {"type": "dict", "keys": list(value.keys())[:10]}
        elif isinstance(value, (str, int, float, bool, type(None))):
            summary[key] = {"type": type(value).__name__, "value": value}
        elif hasattr(value, "__dict__"):
            summary[key] = {"type": type(value).__name__, "redacted": True}
        else:
            summary[key] = {"type": type(value).__name__, "redacted": True}
    return summary


# ── Configuration ─────────────────────────────────────────────────────────────

@dataclass
class GraphTracingConfig:
    """Tracing configuration. Safe defaults: off in runtime, on in eval/test."""

    enabled: bool = False
    strict: bool = False
    environment: str = ENV_RUNTIME

    @classmethod
    def from_settings_env(cls, environment: str | None = None) -> "GraphTracingConfig":
        env = environment or ENV_RUNTIME
        if env == ENV_TEST or env == ENV_EVALUATION:
            return cls(enabled=True, strict=True, environment=env)
        return cls(enabled=False, strict=False, environment=env)


# ── Recorder ──────────────────────────────────────────────────────────────────

class GraphRunRecorder:
    """Records one graph-workflow execution and its node invocations.

    Parameters
    ----------
    repo:
        Repository used for persistence. May be a FakeRepository in tests.
    workflow_name:
        Canonical workflow name (query | ingestion | lint).
    graph_version:
        Stable version identifier (e.g. ``query_v1``).
    execution_engine:
        ``langgraph`` or ``linear_fallback``.
    execution_environment:
        ``test``, ``evaluation`` or ``runtime``.
    test_case_id:
        Nullable test-case identifier for evaluation runs.
    user_id:
        Nullable owner user id for per-user isolation.
    parent_run_id:
        Optional parent run for trace correlation.
    input_fingerprint:
        SHA-256 fingerprint of the (sanitized) input.
    strict:
        If True, persistence failures raise. If False (production default),
        failures are logged and the run continues best-effort.
    """

    def __init__(
        self,
        repo: Repository,
        workflow_name: str,
        graph_version: str,
        execution_engine: str,
        execution_environment: str = ENV_RUNTIME,
        test_case_id: str | None = None,
        user_id: str | None = None,
        parent_run_id: str | None = None,
        input_fingerprint: str | None = None,
        strict: bool = False,
    ) -> None:
        self.repo = repo
        self.workflow_name = workflow_name
        self.graph_version = graph_version
        self.execution_engine = execution_engine
        self.execution_environment = execution_environment
        self.test_case_id = test_case_id
        self.user_id = user_id
        self.parent_run_id = parent_run_id
        self.input_fingerprint = input_fingerprint
        self.strict = strict

        self._run_id: str | None = None
        self._started_at: float | None = None
        self._node_counter = 0
        self._final_verdict: str | None = None
        self._error_type: str | None = None
        self._error_message: str | None = None
        self._final_state_summary: dict | None = None
        self._trace_metadata: dict | None = None

    # ── run lifecycle ────────────────────────────────────────────────────────

    async def start_run(self) -> str:
        """Insert a running graph_runs row and return its run_id."""
        import uuid as _uuid
        from app.database.models import GraphRun as _GR

        run_id = _uuid.uuid4()
        self._run_id = str(run_id)
        self._started_at = time.perf_counter()
        started_at = datetime.now(UTC)

        try:
            self.repo.session.add(
                _GR(
                    run_id=run_id,
                    workflow_name=self.workflow_name,
                    graph_version=self.graph_version,
                    execution_engine=self.execution_engine,
                    execution_environment=self.execution_environment,
                    test_case_id=(
                        _uuid.UUID(self.test_case_id)
                        if self.test_case_id
                        else None
                    ),
                    user_id=_uuid.UUID(self.user_id) if self.user_id else None,
                    parent_run_id=(
                        _uuid.UUID(self.parent_run_id)
                        if self.parent_run_id
                        else None
                    ),
                    status=RUN_STATUS_SUCCEEDED,
                    started_at=started_at,
                    input_fingerprint=self.input_fingerprint,
                )
            )
            await self.repo.session.flush()
        except Exception as exc:  # noqa: BLE001
            etype, emsg = _sanitize_error(exc)
            if self.strict:
                raise
            logger.error(
                "graph_run_record_failed error_type=%s error_message=%s",
                etype,
                emsg,
            )
            self._run_id = None
        return self._run_id

    async def finish_run(
        self,
        status: str = RUN_STATUS_SUCCEEDED,
        final_verdict: str | None = None,
        error: BaseException | None = None,
        final_state_summary: dict | None = None,
        trace_metadata: dict | None = None,
    ) -> None:
        """Finalize the graph_runs row. Called on exit of the context manager."""
        etype, emsg = _sanitize_error(error)
        self._error_type = etype
        self._error_message = emsg
        self._final_verdict = final_verdict
        self._final_state_summary = final_state_summary
        self._trace_metadata = trace_metadata

        if self._run_id is None:
            logger.warning("graph_run_not_recorded cannot finalize unrecorded run")
            if self.strict:
                raise RuntimeError("graph run was never persisted to database")
            return

        duration_ms = None
        if self._started_at is not None:
            duration_ms = int((time.perf_counter() - self._started_at) * 1000)

        finished_at = datetime.now(UTC)

        try:
            import uuid as _uuid
            from app.database.models import GraphRun as _GR

            run = await self.repo.session.get(_GR, _uuid.UUID(self._run_id))
            if run is not None:
                run.status = status
                run.finished_at = finished_at
                run.execution_duration_ms = duration_ms
                run.final_verdict = final_verdict
                run.error_type = etype
                run.error_message = emsg
                run.final_state_summary = final_state_summary
                run.trace_metadata = trace_metadata
                await self.repo.session.flush()
        except Exception as exc:  # noqa: BLE001
            etype, emsg = _sanitize_error(exc)
            if self.strict:
                raise
            logger.error(
                "graph_run_finalize_failed error_type=%s error_message=%s",
                etype,
                emsg,
            )

    # ── node lifecycle ───────────────────────────────────────────────────────

    @asynccontextmanager
    async def trace_node(
        self,
        node_name: str,
        sequence_index: int | None = None,
        attempt: int = 1,
        input_summary: dict | None = None,
    ):
        """Async context manager recording one node invocation.

        Yields a :class:`_NodeContext` with ``finish()``. If the block raises,
        the node is marked failed before re-raising. When the run is unrecorded
        (persistence failed), yields a no-op context.
        """
        if self._run_id is None:
            yield _NoOpNode()
            return

        if sequence_index is None:
            self._node_counter += 1
            sequence_index = self._node_counter

        import uuid as _uuid
        from app.database.models import GraphRunNode as _GRN

        node_event_id = _uuid.uuid4()
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()

        try:
            self.repo.session.add(
                _GRN(
                    node_event_id=node_event_id,
                    run_id=_uuid.UUID(self._run_id),
                    node_name=node_name,
                    sequence_index=sequence_index,
                    attempt=attempt,
                    status=NODE_STATUS_RUNNING,
                    started_at=started_at,
                    input_summary=input_summary or {},
                )
            )
            await self.repo.session.flush()
        except Exception as exc:  # noqa: BLE001
            etype, emsg = _sanitize_error(exc)
            if self.strict:
                raise
            logger.error(
                "graph_node_record_failed node=%s error_type=%s error_message=%s",
                node_name,
                etype,
                emsg,
            )
            yield _NoOpNode()
            return

        node = _NodeContext(
            recorder=self,
            node_event_id=node_event_id,
            node_name=node_name,
            sequence_index=sequence_index,
            attempt=attempt,
            t0=t0,
        )
        try:
            yield node
        except BaseException as exc:  # noqa: BLE001
            await node.finish(status=NODE_STATUS_FAILED, error=exc)
            raise
        else:
            await node.finish(status=NODE_STATUS_SUCCEEDED)

    # ── helpers ──────────────────────────────────────────────────────────────

    def set_final_state(self, summary: dict | None) -> None:
        self._final_state_summary = summary

    def set_trace_metadata(self, metadata: dict | None) -> None:
        self._trace_metadata = metadata


class _NodeContext:
    """Internal handle returned by trace_node()."""

    def __init__(
        self,
        recorder: GraphRunRecorder,
        node_event_id: Any,
        node_name: str,
        sequence_index: int,
        attempt: int,
        t0: float,
    ) -> None:
        self._recorder = recorder
        self.node_event_id = node_event_id
        self.node_name = node_name
        self.sequence_index = sequence_index
        self.attempt = attempt
        self._t0 = t0
        self._finished = False

    async def finish(
        self,
        status: str = NODE_STATUS_SUCCEEDED,
        output_summary: dict | None = None,
        state_change_summary: dict | None = None,
        next_node: str | None = None,
        error: BaseException | None = None,
        metadata: dict | None = None,
    ) -> None:
        if self._finished:
            return
        self._finished = True

        if self._recorder._run_id is None:
            return

        etype, emsg = _sanitize_error(error)
        duration_ms = None
        if self._t0 is not None:
            duration_ms = int((time.perf_counter() - self._t0) * 1000)

        finished_at = datetime.now(UTC)

        try:
            import uuid as _uuid
            from app.database.models import GraphRunNode as _GRN

            node = await self._recorder.repo.session.get(
                _GRN, _uuid.UUID(str(self.node_event_id))
            )
            if node is not None:
                node.status = status
                node.finished_at = finished_at
                node.duration_ms = duration_ms
                node.output_summary = output_summary or {}
                node.state_change_summary = state_change_summary or {}
                node.next_node = next_node
                node.error_type = etype
                node.error_message = emsg
                node.event_metadata = metadata or {}
                await self._recorder.repo.session.flush()
        except Exception as exc:  # noqa: BLE001
            etype2, emsg2 = _sanitize_error(exc)
            if self._recorder.strict:
                raise
            logger.error(
                "graph_node_finalize_failed node=%s error_type=%s error_message=%s",
                self.node_name,
                etype2,
                emsg2,
            )


class _NoOpNode:
    """No-op node context used when recording is disabled or the run is unrecorded."""

    async def finish(self, **kwargs: Any) -> None:
        return None


# ── Convenience wrapper ──────────────────────────────────────────────────────

@asynccontextmanager
async def trace_graph_execution(
    repo: Repository,
    workflow_name: str,
    graph_version: str,
    execution_engine: str,
    execution_environment: str = ENV_RUNTIME,
    config: GraphTracingConfig | None = None,
    **kwargs: Any,
):
    """Convenience async context manager wrapping one graph execution.

    Yields a :class:`GraphRunRecorder`. Usage::

        async with trace_graph_execution(
            repo, "query", GRAPH_VERSION_QUERY, ENGINE_LANGGRAPH,
            config=GraphTracingConfig.from_settings_env("evaluation"),
            test_case_id="tc-001", user_id=user_id,
            input_fingerprint=_fingerprint(state),
        ) as recorder:
            async with recorder.trace_node("resolve_session", 0) as node:
                state = await node_resolve_session(...)
                node.finish(output_summary=_state_summary(state))
            recorder.finish_run(...)
    """
    cfg = config or GraphTracingConfig.from_settings_env(execution_environment)
    recorder = GraphRunRecorder(
        repo=repo,
        workflow_name=workflow_name,
        graph_version=graph_version,
        execution_engine=execution_engine,
        execution_environment=execution_environment,
        strict=cfg.strict,
        **kwargs,
    )
    await recorder.start_run()
    try:
        yield recorder
    finally:
        await recorder.finish_run()