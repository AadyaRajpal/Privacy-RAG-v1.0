"""LangGraph LintAgent (V3 Layer 7) — wiki quality scanner.

Four nodes over one project's wiki namespace:

    START -> walk_pages -> contradiction_scan -> gap_scan -> report -> END

* walk_pages        — load every wiki page for the project (repo-scoped)
* contradiction_scan— LLM pass over page excerpts hunting conflicting claims
* gap_scan          — LLM pass identifying missing topics + patch suggestions
* report            — assemble findings into a machine-readable report

The two LLM scans go through the L6 LLMRouter (local-first fallback chain).
When no router is configured they degrade to empty findings with a note —
the endpoint always answers, never 500s on model unavailability.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, TypedDict

from app.database.repository import Repository

logger = logging.getLogger("app.agents.lint")

#: Per-page excerpt budget for LLM prompts — keeps scans inside small-model
#: context windows while preserving the statements most likely to conflict.
PAGE_EXCERPT_CHARS = 800
#: Hard cap on pages fed into one scan (very large wikis stay bounded).
MAX_SCAN_PAGES = 20

_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)


@dataclass
class LintState:
    """Typed state flowing through the 4 lint nodes."""

    user_id: str
    project: str
    pages: list[dict] = field(default_factory=list)
    contradictions: list[dict] = field(default_factory=list)
    gaps: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    report: dict | None = None


class LintGraphState(TypedDict):
    """Single-channel wrapper around the mutable lint state."""

    state: Any


def _excerpt_pages(pages: list[dict]) -> str:
    """Render bounded page excerpts into one prompt block."""
    parts = []
    for page in pages[:MAX_SCAN_PAGES]:
        parts.append(
            f"### {page['title']}\n{page['content'][:PAGE_EXCERPT_CHARS]}"
        )
    return "\n\n".join(parts)


def _parse_json_array(text: str) -> list[dict]:
    """Defensive extraction of a JSON array from an LLM answer.

    Small local models wrap JSON in prose or code fences; take the first
    array-looking span and validate every element is an object.
    """
    if not text:
        return []
    match = _JSON_ARRAY_RE.search(text)
    if match is None:
        return []
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [item for item in parsed if isinstance(item, dict)]


async def node_walk_pages(state: LintState, repo: Repository) -> LintState:
    """Load the project's wiki pages (tenant-scoped via the repository)."""
    pages = await repo.list_wiki_pages(state.user_id, state.project)
    state.pages = [
        {"page_id": p.page_id, "title": p.title, "content": p.content}
        for p in pages
    ]
    if not state.pages:
        state.notes.append("no wiki pages found for project")
    if len(state.pages) > MAX_SCAN_PAGES:
        state.notes.append(
            f"scanning first {MAX_SCAN_PAGES} of {len(state.pages)} pages"
        )
    return state


async def node_contradiction_scan(state: LintState, router) -> LintState:
    """LLM scan for conflicting statements across pages."""
    if router is None:
        state.notes.append("contradiction scan skipped: no LLM router")
        return state
    if len(state.pages) < 2:
        state.notes.append("contradiction scan skipped: needs >= 2 pages")
        return state
    prompt = (
        "You are a knowledge-base linter. Below are wiki pages from one "
        "project. Find statements that CONTRADICT each other across pages "
        "(conflicting facts, numbers, dates, or claims).\n"
        "Respond ONLY with a JSON array; each element has keys:\n"
        '  "pages": [<the two page titles>], "claim_a": "<first claim>", '
        '"claim_b": "<conflicting claim>", "explanation": "<why they conflict>"\n'
        "Return [] when there are no contradictions.\n\n"
        + _excerpt_pages(state.pages)
    )
    try:
        result = await router.generate(prompt=prompt, system=None)
        state.contradictions = _parse_json_array(result.text)[:10]
    except Exception as exc:  # noqa: BLE001 — lint degrades, never crashes
        logger.warning("contradiction_scan_failed error=%s", str(exc)[:200])
        state.notes.append(f"contradiction scan failed: {type(exc).__name__}")
    return state


async def node_gap_scan(state: LintState, router) -> LintState:
    """LLM scan for missing topics and suggested patches."""
    if router is None:
        state.notes.append("gap scan skipped: no LLM router")
        return state
    if not state.pages:
        return state
    prompt = (
        "You are a knowledge-base linter. Below are the wiki pages of one "
        "project. Identify important TOPICS that are referenced but missing "
        "their own page, or areas that need more coverage.\n"
        "Respond ONLY with a JSON array; each element has keys:\n"
        '  "topic": "<missing topic>", "suggestion": "<what a new page should cover>"\n'
        "Return [] when coverage looks complete.\n\n"
        + _excerpt_pages(state.pages)
    )
    try:
        result = await router.generate(prompt=prompt, system=None)
        state.gaps = _parse_json_array(result.text)[:10]
    except Exception as exc:  # noqa: BLE001 — lint degrades, never crashes
        logger.warning("gap_scan_failed error=%s", str(exc)[:200])
        state.notes.append(f"gap scan failed: {type(exc).__name__}")
    return state


async def node_report(state: LintState) -> LintState:
    """Assemble the final machine-readable lint report."""
    state.report = {
        "project": state.project,
        "page_count": len(state.pages),
        "pages": [p["title"] for p in state.pages],
        "contradictions": state.contradictions,
        "gaps": state.gaps,
        "notes": state.notes,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    return state


def build_lint_graph(repo: Repository, router):
    """Compile the 4-node lint graph with repo/router bound."""
    from langgraph.graph import END, START, StateGraph

    async def walk_pages(gs: LintGraphState) -> dict:
        return {"state": await node_walk_pages(gs["state"], repo)}

    async def contradiction_scan(gs: LintGraphState) -> dict:
        return {"state": await node_contradiction_scan(gs["state"], router)}

    async def gap_scan(gs: LintGraphState) -> dict:
        return {"state": await node_gap_scan(gs["state"], router)}

    async def report(gs: LintGraphState) -> dict:
        return {"state": await node_report(gs["state"])}

    graph = StateGraph(LintGraphState)
    graph.add_node("walk_pages", walk_pages)
    graph.add_node("contradiction_scan", contradiction_scan)
    graph.add_node("gap_scan", gap_scan)
    graph.add_node("report", report)
    graph.add_edge(START, "walk_pages")
    graph.add_edge("walk_pages", "contradiction_scan")
    graph.add_edge("contradiction_scan", "gap_scan")
    graph.add_edge("gap_scan", "report")
    graph.add_edge("report", END)
    return graph.compile()


class LintAgent:
    """Runs the 4-node lint graph for one project namespace."""

    def __init__(self, repo: Repository, router=None) -> None:
        self.repo = repo
        self.router = router

    async def run(self, user_id: str, project: str) -> dict:
        state = LintState(user_id=user_id, project=project)
        try:
            compiled = build_lint_graph(self.repo, self.router)
            result = await compiled.ainvoke({"state": state})
            state = result["state"]
        except ImportError:  # langgraph absent — legacy linear chain
            state = await node_walk_pages(state, self.repo)
            state = await node_contradiction_scan(state, self.router)
            state = await node_gap_scan(state, self.router)
            state = await node_report(state)
        return state.report or {}
