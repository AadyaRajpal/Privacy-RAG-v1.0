"""Unit tests for the LangGraph LintAgent (V3 L7).

Covers:
    * full 4-node run over a fake repository + scripted router
    * graceful degradation when no router is configured
    * router failure recorded as a note (never raises)
    * malformed LLM JSON parsed defensively to empty findings
    * empty-project note and tenant scoping via the repository
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from app.agents.lint.graph import LintAgent, LintState, _parse_json_array
from tests.fakes import USER_A, USER_B, FakeRepository, FakeStore

PROJECT = "lint-proj"


class FakeLintRouter:
    """Scripted router answering lint prompts with canned JSON."""

    def __init__(self, answers: list[str] | None = None, fail: bool = False) -> None:
        #: One canned answer per generate() call (contradiction scan, gap scan).
        self.answers = answers if answers is not None else ["[]", "[]"]
        self.fail = fail
        self.prompts: list[str] = []

    async def generate(self, prompt: str, system=None, **kwargs):
        self.prompts.append(prompt)
        if self.fail:
            raise ConnectionError("ollama unavailable")
        text = self.answers.pop(0) if self.answers else "[]"
        return SimpleNamespace(text=text)


def make_repo_with_pages(titles: list[str], user: str = USER_A, project: str = PROJECT):
    store = FakeStore()
    repo = FakeRepository(user, store)
    for index, title in enumerate(titles):
        asyncio.run(
            repo.upsert_wiki_page(
                user, project, title,
                f"Content of page {title}. Fact number {index}.", "doc-1",
            )
        )
    return repo, store


# ── Full run ─────────────────────────────────────────────────────────────────

def test_full_run_reports_contradictions_and_gaps():
    repo, _ = make_repo_with_pages(["HNSW", "RRF"])
    router = FakeLintRouter(answers=[
        json.dumps([{"pages": ["HNSW", "RRF"], "claim_a": "a",
                     "claim_b": "b", "explanation": "conflict"}]),
        'Here is the result:\n[{"topic": "Caching", "suggestion": "add page"}]\ndone',
    ])
    report = asyncio.run(LintAgent(repo, router).run(USER_A, PROJECT))
    assert report["project"] == PROJECT
    assert report["page_count"] == 2
    assert report["pages"] == ["HNSW", "RRF"]
    assert len(report["contradictions"]) == 1
    assert report["gaps"] == [{"topic": "Caching", "suggestion": "add page"}]
    assert report["notes"] == []
    # Both LLM scans actually ran through the router.
    assert len(router.prompts) == 2


def test_contradiction_scan_skipped_with_single_page():
    repo, _ = make_repo_with_pages(["Solo"])
    router = FakeLintRouter(answers=['[{"topic": "t", "suggestion": "s"}]'])
    report = asyncio.run(LintAgent(repo, router).run(USER_A, PROJECT))
    assert report["contradictions"] == []
    assert any("needs >= 2 pages" in n for n in report["notes"])
    # Only the gap scan hit the router.
    assert len(router.prompts) == 1


def test_empty_project_noted():
    repo, _ = make_repo_with_pages([])
    report = asyncio.run(LintAgent(repo, FakeLintRouter()).run(USER_A, PROJECT))
    assert report["page_count"] == 0
    assert any("no wiki pages found" in n for n in report["notes"])


# ── Degradation paths ────────────────────────────────────────────────────────

def test_no_router_degrades_with_notes():
    repo, _ = make_repo_with_pages(["HNSW", "RRF"])
    report = asyncio.run(LintAgent(repo, router=None).run(USER_A, PROJECT))
    assert report["contradictions"] == []
    assert report["gaps"] == []
    assert any("no LLM router" in n for n in report["notes"])
    assert report["page_count"] == 2


def test_router_failure_recorded_not_raised():
    repo, _ = make_repo_with_pages(["HNSW", "RRF"])
    report = asyncio.run(LintAgent(repo, FakeLintRouter(fail=True)).run(USER_A, PROJECT))
    assert report["contradictions"] == []
    assert report["gaps"] == []
    failed_notes = [n for n in report["notes"] if "failed" in n]
    assert len(failed_notes) == 2  # one per scan


def test_tenant_scoping_hides_other_users_pages():
    repo, store = make_repo_with_pages(["Mine"], user=USER_A)
    other = FakeRepository(USER_B, store)
    asyncio.run(other.upsert_wiki_page(USER_B, PROJECT, "Theirs", "secret", "d"))
    report = asyncio.run(LintAgent(repo, FakeLintRouter()).run(USER_A, PROJECT))
    assert report["pages"] == ["Mine"]


# ── Defensive parsing ────────────────────────────────────────────────────────

def test_parse_json_array_extracts_from_prose():
    text = 'Sure! ```json\n[{"topic": "x"}]\n``` hope that helps'
    assert _parse_json_array(text) == [{"topic": "x"}]


def test_parse_json_array_rejects_garbage():
    assert _parse_json_array("no array here") == []
    assert _parse_json_array("[{broken") == []
    assert _parse_json_array("") == []
    # Non-object elements are dropped.
    assert _parse_json_array('[1, {"a": 1}, "x"]') == [{"a": 1}]


def test_findings_capped_at_ten():
    state = LintState(user_id=USER_A, project=PROJECT)
    state.pages = [
        {"page_id": str(i), "title": f"p{i}", "content": "c"} for i in range(2)
    ]
    router = FakeLintRouter(answers=[
        json.dumps([{"pages": ["a", "b"]} for _ in range(15)]),
        "[]",
    ])
    # Drive the nodes directly for a deterministic cap check.
    from app.agents.lint.graph import node_contradiction_scan, node_gap_scan

    state = asyncio.run(node_contradiction_scan(state, router))
    assert len(state.contradictions) == 10
    state = asyncio.run(node_gap_scan(state, router))
    assert state.gaps == []
