"""Unit tests for the research benchmark runner (benchmarks/scripts).

Covers: ground-truth preservation, the silver-label retrieval metrics
(answer_overlap_hit_rate / recall / mrr at k), in-process E7 mode
execution over the existing RetrievalService contract, and the
no-fabricated-labels rules (unavailable metrics stay null, never zero).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "benchmarks" / "scripts"
MANIFEST_PATH = REPO_ROOT / "benchmarks" / "datasets" / "manifest.json"
CONFIG_PATH = REPO_ROOT / "benchmarks" / "configs" / "research.json"


def _load_script_module(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rm = _load_script_module("retrieval_metrics")
rb = _load_script_module("run_benchmark")


@pytest.fixture(scope="module")
def config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def queries() -> list[dict]:
    return rb.load_queries_from_manifest({})


# ── A. Ground-truth metadata preservation ───────────────────────────────────


def test_manifest_fields_not_renamed_or_dropped(queries):
    first = queries[0]
    assert "answer" in first  # original manifest key untouched
    assert "reference_answer" not in first  # aliasing happens on results only
    for field in (
        "question_id", "query", "answer", "evidence_section",
        "expected_topic", "paper", "category", "source_file",
    ):
        assert field in first


def test_query_pipeline_results_carry_ground_truth(queries):
    _raw, results = rb.run_experiment(
        "http://localhost:0", queries[:3], {}, dry_run=True
    )
    assert len(results) == 3
    for record, source in zip(results, queries[:3], strict=False):
        for field in rb.GROUND_TRUTH_FIELDS:
            assert field in record, field
        assert record["question_id"] == source["question_id"]
        assert record["reference_answer"] == source["answer"]
        assert record["evidence_section"] == source["evidence_section"]
        assert record["expected_topic"] == source["expected_topic"]
        assert record["paper"] == source["paper"]
        assert record["category"] == source["category"]
        assert record["source_file"] == source["source_file"]
        assert record["query"] == source["query"]


def test_manifest_ablation_queries_stay_empty():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["query_sets"]["ablation_queries"]["queries"] == []


# ── C. Silver-label retrieval metrics ───────────────────────────────────────


def test_answer_overlap_hit_rate_at_k():
    labels = {"a": True, "b": False, "c": True}
    assert rm.answer_overlap_hit_rate_at_k(["b", "a"], labels, 1) == 0.0
    assert rm.answer_overlap_hit_rate_at_k(["b", "a"], labels, 2) == 1.0
    assert rm.answer_overlap_hit_rate_at_k(["b"], labels, 10) == 0.0
    # No positive silver label: undefined (None), never zero.
    assert rm.answer_overlap_hit_rate_at_k(["b"], {"b": False}, 10) is None
    assert rm.answer_overlap_hit_rate_at_k(["b"], {}, 10) is None


def test_answer_overlap_recall_at_k_is_pool_relative():
    labels = {"a": True, "b": False, "c": True, "d": False}
    # Defined 0.0 is a real measurement (positives exist, none retrieved).
    assert rm.answer_overlap_recall_at_k(["b"], labels, 10) == 0.0
    assert rm.answer_overlap_recall_at_k(["b", "a"], labels, 10) == 0.5
    assert rm.answer_overlap_recall_at_k(["b", "a", "c"], labels, 2) == 0.5
    assert rm.answer_overlap_recall_at_k(["a"], {"a": False}, 10) is None


def test_answer_overlap_mrr_at_k():
    labels = {"a": False, "b": True, "c": True}
    assert rm.answer_overlap_mrr_at_k(["b", "c"], labels, 10) == 1.0
    assert rm.answer_overlap_mrr_at_k(["a", "c"], labels, 10) == 0.5
    assert rm.answer_overlap_mrr_at_k(["a"], labels, 1) == 0.0  # ranked, no hit
    assert rm.answer_overlap_mrr_at_k(["a"], {"a": False}, 10) is None


# ── B. E7 mode execution (in-process) ───────────────────────────────────────


class FakeChunk:
    def __init__(self, chunk_id, content="content", document_id="doc-1"):
        self.chunk_id = chunk_id
        self.document_id = document_id
        self.content = content
        self.relevance_score = 1.0
        self.vector_score = 0.5
        self.ann_rank = 1
        self.bm25_rank = 1


class FakeRetrievalSession:
    def __init__(self, contents=None):
        self.calls = []
        self.contents = contents or {}

    async def retrieve(self, *, query, mode, top_k):
        self.calls.append({"query": query, "mode": mode, "top_k": top_k})
        chunks = [
            FakeChunk(f"{mode}-1", content=self.contents.get("1", "filler text")),
            FakeChunk(
                f"{mode}-2",
                content=self.contents.get("2", "other text"),
                document_id="doc-2",
            ),
        ]
        return chunks, {"embed_ms": 1.0, "search_ms": 2.0}


def test_e7_runs_exactly_the_three_supported_modes(queries, config):
    session = FakeRetrievalSession()
    _raw, results = rb.run_ablation(
        queries[:2], config, dry_run=False, retrieval_session=session
    )
    assert len(results) == 2 * 3
    assert [c["mode"] for c in session.calls[:3]] == ["vector", "keyword", "hybrid"]
    assert {r["retrieval_mode"] for r in results} == {"vector", "keyword", "hybrid"}
    for record in results:
        assert record["experiment"] == "E7"
        assert record["measured"] is True
        assert record["retrieval_latency_ms"] is not None
        assert record["retrieved_chunk_ids"]
        assert record["retrieved_document_ids"] == ["doc-1", "doc-2"]
        assert record["stage_timings"] == {"embed_ms": 1.0, "search_ms": 2.0}
        detail = record["retrieved_chunks"][0]
        assert detail["relevance_score"] is not None
        assert detail["vector_score"] is not None
        assert detail["ann_rank"] is not None
        assert detail["bm25_rank"] is not None
        # Ground truth preserved on ablation records too.
        assert record["question_id"]
        assert record["reference_answer"]
        assert record["paper"] and record["category"] and record["source_file"]


def test_e7_modes_exclude_unavailable_hybrid_rerank(config):
    mutated = json.loads(json.dumps(config))
    mutated["retrieval"]["modes"] = ["vector", "hybrid_rerank", "hybrid"]
    assert rb.ablation_modes(mutated) == ["vector", "hybrid"]
    assert "hybrid_rerank" not in rb.ablation_modes(config)


def test_e7_metrics_computed_when_silver_labels_exist(queries, config):
    reference = queries[0]["answer"]
    session = FakeRetrievalSession(contents={"1": reference, "2": "filler"})
    _raw, results = rb.run_ablation(
        queries[:1], config, dry_run=False, retrieval_session=session
    )
    assert results
    for record in results:
        assert record["labels_available"] is True
        assert record["answer_overlap_hit_rate_at_k"] == 1.0
        assert record["answer_overlap_mrr_at_k"] == 1.0
        assert record["relevance_labels"]["method"] == "answer_overlap_silver_label"
        assert "not human-annotated" in record["relevance_labels"]["note"]
# ── F. No fabricated / unsupported gold labels ──────────────────────────────


def test_unrelated_content_yields_no_labels_and_null_metrics():
    labels, stats = rm.derive_relevance_labels(
        "reinforcement learning reward normalization across environments",
        {"c1": "banana bread recipe with flour sugar and butter"},
    )
    assert stats["available"] is False
    assert stats["positive_count"] == 0
    assert labels == {"c1": False}
    metrics = rm.answer_overlap_metrics(["c1"], labels, 10)
    assert metrics["labels_available"] is False
    assert metrics["answer_overlap_hit_rate_at_k"] is None
    assert metrics["answer_overlap_recall_at_k"] is None
    assert metrics["answer_overlap_mrr_at_k"] is None


def test_missing_reference_answer_yields_no_labels():
    labels, stats = rm.derive_relevance_labels(None, {"c1": "anything at all"})
    assert stats["available"] is False
    assert stats["reason"] == "no_reference_answer"
    assert labels == {"c1": False}


def test_dry_run_ablation_records_never_report_metrics(queries, config):
    _raw, results = rb.run_ablation(queries[:1], config, dry_run=True)
    assert len(results) == 3
    for record in results:
        assert record["measured"] is False
        assert record["labels_available"] is False
        assert record["answer_overlap_hit_rate_at_k"] is None
        assert record["answer_overlap_recall_at_k"] is None
        assert record["answer_overlap_mrr_at_k"] is None
        assert record["retrieval_latency_ms"] is None


def test_summary_groups_report_null_means_when_unlabeled(queries, config):
    _raw, results = rb.run_ablation(queries[:2], config, dry_run=True)
    summary = rb.build_summary("test-run", results, config)
    assert set(summary["groups"]) == {
        "experiment", "paper", "category", "retrieval_mode",
    }
    silver = summary["groups"]["experiment"]["E7"]["answer_overlap_retrieval"]
    assert silver["n_labeled"] == 0
    assert silver["answer_overlap_hit_rate_at_k"] == {"mean": None, "n": 0}
    assert silver["answer_overlap_recall_at_k"]["mean"] is None
    assert silver["answer_overlap_mrr_at_k"]["mean"] is None
    assert "not human-annotated gold" in silver["note"]
    assert set(summary["groups"]["retrieval_mode"]) == {
        "vector", "keyword", "hybrid",
    }


def test_e7_retrieval_error_reports_null_metrics_not_zero(queries, config):
    class FailingSession:
        async def retrieve(self, *, query, mode, top_k):
            raise RuntimeError("db down")

    _raw, results = rb.run_ablation(
        queries[:1], config, dry_run=False, retrieval_session=FailingSession()
    )
    assert results
    for record in results:
        assert record["error"]
        assert record["measured"] is False
        assert record["answer_overlap_hit_rate_at_k"] is None
        assert record["answer_overlap_recall_at_k"] is None
        assert record["answer_overlap_mrr_at_k"] is None
        assert record["retrieval_latency_ms"] is None


# ── D. answer_correctness via the existing local judge ──────────────────────


def test_answer_correctness_null_without_router(monkeypatch):
    import app.llm_router as llm_router_module

    monkeypatch.setattr(llm_router_module, "get_llm_router", lambda: None)
    value, source = rb.evaluate_answer_correctness("q?", "answer", "reference")
    assert value is None
    assert source == "unavailable:no_router_policy"


def test_answer_correctness_uses_deterministic_local_judge(monkeypatch):
    import app.llm_router as llm_router_module

    calls: list[dict] = []

    class FakeRouter:
        async def generate(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(text='verdict: {"answer_correctness": 0.75}')

    monkeypatch.setattr(llm_router_module, "get_llm_router", lambda: FakeRouter())
    value, source = rb.evaluate_answer_correctness("q?", "answer", "reference")
    assert value == pytest.approx(0.75)
    assert source == "local_llm_judge"
    assert calls[0]["options"] == {"temperature": 0.0}  # deterministic
    # The judge is never invoked when the reference answer is missing.
    missing, missing_source = rb.evaluate_answer_correctness("q?", "answer", None)
    assert missing is None
    assert missing_source == "unavailable:no_reference_answer"
    assert len(calls) == 1


def test_parse_answer_correctness_rejects_garbage_and_clamps():
    assert rb.parse_answer_correctness("no json here") is None
    assert rb.parse_answer_correctness('{"other": 1}') is None
    assert rb.parse_answer_correctness('{"answer_correctness": "x"}') is None
    assert rb.parse_answer_correctness('{"answer_correctness": 4}') == 1.0
    assert rb.parse_answer_correctness('{"answer_correctness": -1}') == 0.0
    assert rb.parse_answer_correctness('{"answer_correctness": 0.42}') == 0.42


# ── G. Config consistency ───────────────────────────────────────────────────


def test_config_declares_supported_modes_and_enabled_guard(config):
    assert config["retrieval"]["modes"] == ["vector", "keyword", "hybrid"]
    assert "ENABLED" in config["known_limitations"]["hallucination_guard"]
    assert "silver-label" in config["retrieval"]["labeling"]["method"] or (
        config["retrieval"]["labeling"]["method"] == "answer_overlap_silver_label"
    )
    assert "150 authored" in config["known_limitations"]["ground_truth"]
    e7_metrics = config["experiments"]["E7"]["metrics"]
    assert "answer_overlap_hit_rate_at_k" in e7_metrics
    assert "recall_at_k" not in e7_metrics  # no unqualified gold-style names