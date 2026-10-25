"""Graph-workflow evaluators (V3 Layer 14).

Three deterministic evaluator types — run, trace and state — that inspect
actual graph execution records and in-memory state, then persist structured
evaluation results to ``graph_workflow_evaluations``.

Persisted data is limited to pass/fail outcomes, safe summaries and failure
reasons. Raw prompts, full user queries, full model answers, retrieved
document contents, secrets and credentials are never stored.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from collections.abc import Callable

from app.database.models import (
    VERDICT_ERROR,
    VERDICT_FAIL,
    VERDICT_PASS,
    VERDICT_SKIPPED,
    VERDICT_UNASSESSED,
    VERDICT_WARN,
)
from app.eval.graph_eval import _state_summary
from app.database.repository import Repository

EVALUATOR_VERSION = "evaluator_v1"
DEFAULT_DURATION_THRESHOLD_MS = {
    "query": 30000,
    "ingestion": 120000,
    "lint": 60000,
}
_SENSITIVE_KEYS = frozenset(
    {"query", "token", "answer", "prompt", "secret", "system", "content", "password"}
)


@dataclass
class CheckResult:
    """Outcome of one individual check."""

    name: str
    passed: bool
    reason: str = ""
    expected: Any = None
    actual: Any = None


@dataclass
class EvaluationResult:
    """Aggregated result of one evaluator over one graph run."""

    scope: str = ""
    evaluator_name: str = ""
    verdict: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    checks: list[CheckResult] = field(default_factory=list)
    failed_checks: list[str] = field(default_factory=list)
    diagnostic_reasons: list[str] = field(default_factory=list)
    expected_vs_actual: dict[str, Any] = field(default_factory=dict)
    duration_ms: int | None = None

    @property
    def passed(self) -> bool:
        return self.verdict in (VERDICT_PASS, VERDICT_WARN)

    def to_persistence_dict(
        self,
        run_id: str,
        workflow_name: str,
        graph_version: str,
        test_case_id: str | None = None,
    ) -> dict[str, Any]:
        """Serialize for insertion into graph_workflow_evaluations."""
        import uuid as _uuid

        return {
            "run_id": _uuid.UUID(run_id),
            "workflow_name": workflow_name,
            "graph_version": graph_version,
            "test_case_id": _uuid.UUID(test_case_id) if test_case_id else None,
            "evaluation_scope": self.scope,
            "evaluator_name": self.evaluator_name,
            "evaluator_version": EVALUATOR_VERSION,
            "metrics": self.metrics,
            "expected_vs_actual": self.expected_vs_actual,
            "failed_checks": self.failed_checks,
            "diagnostic_reasons": self.diagnostic_reasons,
            "final_verdict": self.verdict,
            "evaluation_duration_ms": self.duration_ms,
        }
class BaseEvaluator:
    """Base class for graph-workflow evaluators.

    Subclasses implement ``evaluate()`` and may register workflow-specific
    check hooks via ``register_check()``.
    """

    def __init__(self, scope=None, evaluator_name=None):
        self.scope = scope
        self.evaluator_name = evaluator_name
        self._workflow_checks = {}

    def register_check(self, workflow_name=None, fn=None):
        self._workflow_checks.setdefault(workflow_name, []).append(fn)

    def _run_workflow_checks(self, workflow_name=None, context=None):
        results = []
        for fn in self._workflow_checks.get(workflow_name, []):
            try:
                result = fn(context)
                if isinstance(result, CheckResult):
                    results.append(result)
                elif isinstance(result, tuple) and len(result) == 2:
                    passed, reason = result
                    results.append(
                        CheckResult(name=fn.__name__, passed=passed, reason=reason)
                    )
            except Exception as exc:
                results.append(
                    CheckResult(
                        name=fn.__name__,
                        passed=False,
                        reason=f"check raised {type(exc).__name__}: {str(exc)[:200]}",
                    )
                )
        return results
class RunEvaluator(BaseEvaluator):
    def __init__(self):
        super().__init__(scope="run", evaluator_name="run_evaluator")

    @staticmethod
    def _required_output_fields(workflow):
        base = {"status", "final_verdict"}
        if workflow == "query":
            return list(base | {"citations", "eval_result"})
        if workflow == "ingestion":
            return list(base | {"document_id", "chunk_count"})
        if workflow == "lint":
            return list(base | {"report"})
        return list(base)

    def evaluate(self, run_record, node_records=None, test_case=None):
        t0 = time.perf_counter()
        checks = []
        reasons = []
        metrics = {}
        expected_vs_actual = {}

        if node_records is None:
            node_records = []

        workflow = run_record.get("workflow_name", "")
        status = run_record.get("status", "")
        final_verdict = run_record.get("final_verdict")
        duration_ms = run_record.get("execution_duration_ms")
        error_type = run_record.get("error_type")
        error_message = run_record.get("error_message")
        final_state_summary = run_record.get("final_state_summary")
        if not final_state_summary:
            final_state_summary = {}

        is_terminal = status in ("succeeded", "failed")
        checks.append(
            CheckResult(
                name="terminal_outcome",
                passed=is_terminal,
                reason="run reached terminal status"
                if is_terminal
                else f"run still in non-terminal status: {status}",
                expected="succeeded or failed",
                actual=status,
            )
        )
        if not is_terminal:
            reasons.append(f"run not terminal: status={status}")

        failed_execution = status == "failed" or error_type is not None
        verdict_consistent = not (
            failed_execution and final_verdict == VERDICT_PASS
        )
        checks.append(
            CheckResult(
                name="status_verdict_consistency",
                passed=verdict_consistent,
                reason="failed execution not marked pass"
                if verdict_consistent
                else "failed execution incorrectly marked pass",
                expected="fail/warn/error for failed execution",
                actual=final_verdict,
            )
        )
        if not verdict_consistent:
            reasons.append("failed execution received pass verdict")

        required_fields = self._required_output_fields(workflow)
        missing = [
            f
            for f in required_fields
            if f not in (set(final_state_summary.keys()) | set(run_record.keys()))
        ]
        checks.append(
            CheckResult(
                name="required_output_fields",
                passed=len(missing) == 0,
                reason="all required output fields present"
                if not missing
                else f"missing required fields: {missing}",
                expected=required_fields,
                actual=list(final_state_summary.keys()),
            )
        )
        if missing:
            reasons.append(f"missing output fields: {missing}")

        checks.append(
            CheckResult(
                name="no_unexpected_exception",
                passed=error_type is None,
                reason="no unexpected exception"
                if error_type is None
                else f"unexpected exception: {error_type}: {error_message}",
                expected=None,
                actual=error_type,
            )
        )
        if error_type:
            reasons.append(f"unexpected exception: {error_type}")

        threshold = DEFAULT_DURATION_THRESHOLD_MS.get(workflow, 60000)
        if test_case:
            threshold = test_case.get("max_duration_ms", threshold)
        if duration_ms is None:
            duration_ok = True
        else:
            duration_ok = duration_ms <= threshold
        checks.append(
            CheckResult(
                name="duration_within_threshold",
                passed=duration_ok,
                reason=f"duration {duration_ms}ms within {threshold}ms"
                if duration_ok
                else f"duration {duration_ms}ms exceeds {threshold}ms",
                expected=f"<= {threshold}ms",
                actual=f"{duration_ms}ms",
            )
        )
        if not duration_ok:
            reasons.append(
                f"duration exceeded threshold: {duration_ms}ms > {threshold}ms"
            )

        if test_case:
            expected_result = test_case.get("expected_result")
            if expected_result is not None:
                match = final_verdict == expected_result
                checks.append(
                    CheckResult(
                        name="expected_result_contract",
                        passed=match,
                        reason=f"final verdict matches expected: {expected_result}"
                        if match
                        else f"final verdict {final_verdict} != expected {expected_result}",
                        expected=expected_result,
                        actual=final_verdict,
                    )
                )
                if not match:
                    reasons.append(
                        f"result contract mismatch: got {final_verdict}, expected {expected_result}"
                    )

        context = {
            "run_record": run_record,
            "node_records": node_records,
            "test_case": test_case,
            "final_state_summary": final_state_summary,
        }
        for cr in self._run_workflow_checks(workflow, context):
            checks.append(cr)

        failed = [c for c in checks if not c.passed]
        if failed:
            verdict = VERDICT_FAIL
        elif error_type or status == "failed":
            verdict = VERDICT_ERROR
        elif final_verdict == VERDICT_WARN:
            verdict = VERDICT_WARN
        else:
            verdict = VERDICT_PASS

        metrics = {
            "checks_total": len(checks),
            "checks_passed": len(checks) - len(failed),
            "checks_failed": len(failed),
            "status": status,
            "duration_ms": duration_ms,
        }
        expected_vs_actual = {"succeeded or failed": status}
        if test_case and test_case.get("expected_result") is not None:
            expected_vs_actual = {
                "expected": test_case.get("expected_result"),
                "actual": final_verdict,
            }
            expected_vs_actual = {
                "status": status,
                "final_verdict": final_verdict,
            }

        return EvaluationResult(
            scope=self.scope,
            evaluator_name=self.evaluator_name,
            verdict=verdict,
            metrics=metrics,
            checks=checks,
            failed_checks=[c.name for c in failed],
            diagnostic_reasons=reasons,
            expected_vs_actual=expected_vs_actual,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )

class TraceEvaluator(BaseEvaluator):
    def __init__(self):
        super().__init__(scope="trace", evaluator_name="trace_evaluator")

    @staticmethod
    def _check_branch(actual_sequence, expected_branch):
        if expected_branch == "replay_cached":
            return "replay_cached" in actual_sequence and "retrieve" not in actual_sequence
        if expected_branch == "retrieve":
            return "retrieve" in actual_sequence and "replay_cached" not in actual_sequence
        return expected_branch in actual_sequence

    def evaluate(self, node_records, test_case=None, graph_definition=None):
        t0 = time.perf_counter()
        checks = []
        reasons = []
        metrics = {}
        expected_vs_actual = {}

        if node_records is None:
            node_records = []

        actual_sequence = [nr.get("node_name", "") for nr in node_records]
        actual_errors = []
        for nr in node_records:
            if nr.get("status") == "failed" or nr.get("error_type"):
                actual_errors.append(
                    (nr.get("node_name", ""), nr.get("error_type"))
                )

        unfinished = [
            nr.get("node_name", "")
            for nr in node_records
            if nr.get("finished_at") is None or nr.get("status") == "running"
        ]

        test_case = test_case or {}
        expected_sequence = test_case.get("expected_node_sequence")
        sequence_matches = True
        if expected_sequence is not None:
            sequence_matches = actual_sequence == list(expected_sequence)
            checks.append(
                CheckResult(
                    name="node_sequence",
                    passed=sequence_matches,
                    reason="actual node sequence matches expected"
                    if sequence_matches
                    else f"node sequence mismatch: expected={expected_sequence}, actual={actual_sequence}",
                    expected=expected_sequence,
                    actual=actual_sequence,
                )
            )
            if not sequence_matches:
                reasons.append(
                    f"node sequence mismatch: {actual_sequence} != {expected_sequence}"
                )

        expected_nodes = set(expected_sequence or [])
        actual_nodes = set(actual_sequence)
        missing_nodes = expected_nodes - actual_nodes
        checks.append(
            CheckResult(
                name="expected_nodes_present",
                passed=len(missing_nodes) == 0,
                reason="all expected nodes executed"
                if not missing_nodes
                else f"expected nodes missing from trace: {sorted(missing_nodes)}",
                expected=sorted(expected_nodes),
                actual=sorted(actual_nodes),
            )
        )
        if missing_nodes:
            reasons.append(f"missing expected nodes: {sorted(missing_nodes)}")

        forbidden = test_case.get("forbidden_nodes") or []
        unexpected = [n for n in actual_sequence if n in forbidden]
        checks.append(
            CheckResult(
                name="forbidden_nodes",
                passed=len(unexpected) == 0,
                reason="no unexpected or forbidden nodes"
                if not unexpected
                else f"unexpected/forbidden nodes: {unexpected}",
                expected="none",
                actual=unexpected if unexpected else "none",
            )
        )
        if unexpected:
            reasons.append(f"forbidden nodes hit: {unexpected}")

        checks.append(
            CheckResult(
                name="no_node_errors",
                passed=len(actual_errors) == 0,
                reason="no node errors" if not actual_errors else f"node errors: {actual_errors}",
                expected="no errors",
                actual=f"{len(actual_errors)} errors",
            )
        )
        if actual_errors:
            reasons.append(f"node errors: {actual_errors}")

        checks.append(
            CheckResult(
                name="no_dangling_nodes",
                passed=len(unfinished) == 0,
                reason="no dangling node executions"
                if not unfinished
                else f"unfinished nodes: {unfinished}",
                expected="no dangling",
                actual=f"{len(unfinished)} dangling",
            )
        )
        if unfinished:
            reasons.append(f"dangling nodes: {unfinished}")

        from collections import Counter

        node_counts = Counter(actual_sequence)
        repeated = {n: c for n, c in node_counts.items() if c > 1}
        allow_repeated = test_case.get("allow_repeated_nodes", False)
        if repeated and not allow_repeated:
            checks.append(
                CheckResult(
                    name="repeated_node_invocations",
                    passed=False,
                    reason=f"repeated nodes: {repeated}",
                    expected="none unless allowed",
                    actual=repeated,
                )
            )
            reasons.append(f"repeated node invocations: {repeated}")
        else:
            checks.append(
                CheckResult(
                    name="repeated_node_invocations",
                    passed=True,
                    reason="no unexpected repeated invocations",
                    expected="none unless allowed",
                    actual=repeated if repeated else "none",
                )
            )

        expected_branch = test_case.get("expected_branch")
        if expected_branch is not None:
            branch_match = self._check_branch(actual_sequence, expected_branch)
            checks.append(
                CheckResult(
                    name="conditional_branch",
                    passed=bool(branch_match),
                    reason="conditional branch matches expected"
                    if branch_match
                    else f"conditional branch mismatch: expected {expected_branch}",
                    expected=expected_branch,
                    actual=actual_sequence,
                )
            )
            if not branch_match:
                reasons.append(
                    f"conditional branch mismatch: expected {expected_branch}, actual_path={actual_sequence}"
                )

        context = {
            "node_records": node_records,
            "test_case": test_case,
            "graph_definition": graph_definition,
            "actual_sequence": actual_sequence,
        }
        for cr in self._run_workflow_checks(
            test_case.get("workflow_name", ""), context
        ):
            checks.append(cr)

        failed = [c for c in checks if not c.passed]
        if failed:
            verdict = VERDICT_FAIL
        else:
            verdict = VERDICT_PASS

        metrics = {
            "checks_total": len(checks),
            "checks_passed": len(checks) - len(failed),
            "checks_failed": len(failed),
            "node_count": len(node_records),
            "unique_nodes": len(actual_nodes),
            "errors": len(actual_errors),
            "dangling": len(unfinished),
        }
        expected_vs_actual = {"node_count": len(node_records)}
        if test_case.get("expected_node_sequence") is not None:
            expected_vs_actual = {
                "expected": test_case.get("expected_node_sequence"),
                "actual": actual_sequence,
            }

        return EvaluationResult(
            scope=self.scope,
            evaluator_name=self.evaluator_name,
            verdict=verdict,
            metrics=metrics,
            checks=checks,
            failed_checks=[c.name for c in failed],
            diagnostic_reasons=reasons,
            expected_vs_actual=expected_vs_actual,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )

class StateEvaluator(BaseEvaluator):
    def __init__(self):
        super().__init__(scope="state", evaluator_name="state_evaluator")

    @staticmethod
    def _required_state_keys(workflow):
        if workflow == "query":
            return {"user_id", "project"}
        if workflow == "ingestion":
            return {"project", "user_id", "file_path"}
        if workflow == "lint":
            return {"user_id", "project"}
        return set()

    @staticmethod
    def _check_state_types(final_state, workflow):
        checks = []
        if final_state is None:
            checks.append(
                CheckResult(
                    name="state_not_none",
                    passed=False,
                    reason="final state is None",
                    expected="non-None state",
                    actual=None,
                )
            )
            return checks
        checks.append(
            CheckResult(
                name="state_not_none",
                passed=True,
                reason="final state is present",
            )
        )
        return checks

    @staticmethod
    def _check_query_state(final_state, test_case):
        checks = []
        blocked = getattr(final_state, "blocked", False)
        citations = getattr(final_state, "citations", [])
        if not blocked:
            checks.append(
                CheckResult(
                    name="query_citations_when_not_blocked",
                    passed=bool(citations) or getattr(final_state, "retrieved_chunks", None) is not None,
                    reason="citations or retrieved chunks present for non-blocked query",
                    expected="citations or chunks",
                    actual=f"{len(citations)} citations",
                )
            )
        eval_scores = getattr(final_state, "eval_scores", None)
        checks.append(
            CheckResult(
                name="query_eval_scores_present",
                passed=eval_scores is not None,
                reason="eval scores present in final state",
                expected="eval_scores object",
                actual="present" if eval_scores else "missing",
            )
        )

        if test_case:
            expected_result = test_case.get("expected_result")
            if expected_result:
                actual_result = getattr(final_state, "eval_scores", None)
                actual_verdict = (
                    getattr(actual_result, "result", None)
                    if actual_result
                    else None
                )
                match = actual_verdict == expected_result
                checks.append(
                    CheckResult(
                        name="query_result_contract",
                        passed=match,
                        reason=f"eval result matches expected: {expected_result}"
                        if match
                        else f"eval result {actual_verdict} != expected {expected_result}",
                        expected=expected_result,
                        actual=actual_verdict,
                    )
                )
        return checks

    @staticmethod
    def _check_ingestion_state(final_state, test_case):
        checks = []
        blocked = getattr(final_state, "blocked", False)
        citations = getattr(final_state, "citations", [])
        document_id = getattr(final_state, "document_id", None)
        errors = getattr(final_state, "errors", [])
        checks.append(
            CheckResult(
                name="ingestion_document_id",
                passed=document_id is not None,
                reason="document_id present in final state",
                expected="document_id",
                actual="present" if document_id else "missing",
            )
        )
        checks.append(
            CheckResult(
                name="ingestion_no_errors",
                passed=len(errors) == 0,
                reason="no ingestion errors recorded",
                expected="no errors",
                actual=f"{len(errors)} errors",
            )
        )
        if test_case:
            expected_complete = test_case.get("expected_complete", True)
            is_complete = len(errors) == 0
            match = is_complete == expected_complete
            checks.append(
                CheckResult(
                    name="ingestion_completion_contract",
                    passed=match,
                    reason="completion matches expected"
                    if match
                    else f"completion {is_complete} != expected {expected_complete}",
                    expected=expected_complete,
                    actual=is_complete,
                )
            )
        return checks

    @staticmethod
    def _check_lint_state(final_state, test_case):
        checks = []
        blocked = getattr(final_state, "blocked", False)
        citations = getattr(final_state, "citations", [])
        report = getattr(final_state, "report", None)
        checks.append(
            CheckResult(
                name="lint_report_present",
                passed=report is not None,
                reason="lint report present in final state",
                expected="report dict",
                actual="present" if report else "missing",
            )
        )
        if isinstance(report, dict):
            checks.append(
                CheckResult(
                    name="lint_report_has_project",
                    passed=report.get("project") is not None,
                    reason="report contains project field",
                    expected="project field",
                    actual=report.get("project"),
                )
            )
        return checks

    def evaluate(self, final_state, run_record=None, test_case=None, node_states=None):
        t0 = time.perf_counter()
        checks = []
        reasons = []
        metrics = {}
        expected_vs_actual = {}

        test_case = test_case or {}
        state_summary = _state_summary(final_state)
        workflow = test_case.get("workflow_name", "") if test_case else ""
        required_keys = self._required_state_keys(workflow)
        state_keys = set(state_summary.keys())
        missing_keys = required_keys - state_keys
        checks.append(
            CheckResult(
                name="required_state_keys",
                passed=len(missing_keys) == 0,
                reason="all required state keys present"
                if not missing_keys
                else f"missing state keys: {sorted(missing_keys)}",
                expected=sorted(required_keys),
                actual=sorted(state_keys),
            )
        )
        if missing_keys:
            reasons.append(f"missing state keys: {sorted(missing_keys)}")

        type_checks = self._check_state_types(final_state, workflow)
        checks.extend(type_checks)

        if workflow == "query":
            checks.extend(self._check_query_state(final_state, test_case))
        elif workflow == "ingestion":
            checks.extend(self._check_ingestion_state(final_state, test_case))
        elif workflow == "lint":
            checks.extend(self._check_lint_state(final_state, test_case))

        # Collect raw sensitive values from the final state for bypass detection.
        sensitive_values = set()
        if final_state is not None:
            if isinstance(final_state, dict):
                attrs = dict(final_state)
            else:
                attrs = {}
                if hasattr(final_state, "__dict__"):
                    attrs.update(vars(final_state))
                for cls in type(final_state).__mro__:
                    if hasattr(cls, "__dict__"):
                        attrs.update(cls.__dict__)
            for sk in _SENSITIVE_KEYS:
                if sk in attrs:
                    v = attrs[sk]
                    if isinstance(v, str) and v.strip():
                        sensitive_values.add(v)

        leaked = []
        for k in state_summary.keys():
            if k in _SENSITIVE_KEYS:
                val = state_summary[k]
                if isinstance(val, dict) and val.get("redacted") is True:
                    continue
                leaked.append(k)
                continue
            # Bypass prevention: detect raw sensitive values under non-sensitive keys.
            if sensitive_values:
                val = state_summary[k]
                if self._contains_sensitive_value(val, sensitive_values):
                    leaked.append(k)

        checks.append(
            CheckResult(
                name="no_sensitive_content_persisted",
                passed=len(leaked) == 0,
                reason="no sensitive raw content in state summary"
                if not leaked
                else f"sensitive keys with unredacted values: {leaked}",
                expected=[],
                actual=leaked,
            )
        )
        if leaked:
            reasons.append(
                f"sensitive keys with unredacted values in state summary: {leaked}"
            )

        failed = [c for c in checks if not c.passed]
        if failed:
            verdict = VERDICT_FAIL
        else:
            verdict = VERDICT_PASS

        metrics = {
            "checks_total": len(checks),
            "checks_passed": len(checks) - len(failed),
            "checks_failed": len(failed),
            "state_keys": len(state_keys),
        }
        expected_vs_actual = {
            "state_keys": {
                "expected": sorted(required_keys),
                "actual": sorted(state_keys),
            }
        }

        return EvaluationResult(
            scope=self.scope,
            evaluator_name=self.evaluator_name,
            verdict=verdict,
            metrics=metrics,
            checks=checks,
            failed_checks=[c.name for c in failed],
            diagnostic_reasons=reasons,
            expected_vs_actual=expected_vs_actual,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )

    @staticmethod
    def _contains_sensitive_value(obj, sensitive_values, seen=None):
        if seen is None:
            seen = set()
        oid = id(obj)
        if oid in seen:
            return False
        if isinstance(obj, dict):
            if obj.get("redacted") is True:
                return False
            seen.add(oid)
            for v in obj.values():
                if StateEvaluator._contains_sensitive_value(
                    v, sensitive_values, seen
                ):
                    return True
            return False
        if isinstance(obj, (list, tuple, set, frozenset)):
            seen.add(oid)
            for v in obj:
                if StateEvaluator._contains_sensitive_value(
                    v, sensitive_values, seen
                ):
                    return True
            return False
        if isinstance(obj, str):
            return any(sv in obj for sv in sensitive_values)
        return False