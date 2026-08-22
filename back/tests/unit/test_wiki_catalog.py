"""Unit tests for the V3 L11 wiki file-store restructure.

Covers:
    * key-concept parsing (dedup, caps, separators)
    * log.md entry formatting + index.md rendering
    * node_write_wiki namespace classification (summaries/raw/entities/
      topics) and its log.md audit append
    * FakeRepository append/read wiki-log semantics
    * GET /api/v1/wiki/index and GET /api/v1/wiki/log handlers
"""

from __future__ import annotations

import asyncio
import uuid as uuid_lib
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.ingestion.parsers import Chunk
from app.ingestion.pipeline import IngestionState, node_write_wiki
from app.wiki.catalog import (
    MAX_ENTITY_PAGES,
    WIKI_LOG_EMPTY,
    format_log_entry,
    parse_key_concepts,
    render_wiki_index,
)
from tests.fakes import USER_A, FakeRepository, FakeStore

WIKI_CONTENT = (
    "Title: Doc One\n"
    "Summary: A study of vector indexing and retrieval.\n"
    "Key concepts: alpha, beta, Alpha; gamma"
)


def make_state(**overrides) -> IngestionState:
    state = IngestionState(
        file_path="corpus/doc.md",
        project="corpus",
        user_id=USER_A,
    )
    state.document_id = str(uuid_lib.uuid4())
    state.wiki_content = WIKI_CONTENT
    state.chunks = [
        Chunk(content="raw body text about vector indexing", chunk_index=0),
    ]
    for key, value in overrides.items():
        setattr(state, key, value)
    return state


def pages_by_namespace(store: FakeStore) -> dict[str, list]:
    grouped: dict[str, list] = {}
    for _, page in store.wiki_pages.values():
        grouped.setdefault(page.namespace, []).append(page)
    return grouped


# ── parse_key_concepts ──────────────────────────────────────────────────────

def test_parse_key_concepts_dedupes_case_insensitively():
    concepts = parse_key_concepts(WIKI_CONTENT)
    assert concepts == ["alpha", "beta", "gamma"]


def test_parse_key_concepts_caps_at_max_entity_pages():
    content = "Key concepts: " + ", ".join(f"c{i}" for i in range(20))
    assert len(parse_key_concepts(content)) == MAX_ENTITY_PAGES


def test_parse_key_concepts_missing_or_empty():
    assert parse_key_concepts("no concepts line here") == []
    assert parse_key_concepts(None) == []
    assert parse_key_concepts("Key concepts: ,,") == []


# ── format_log_entry / render_wiki_index ────────────────────────────────────

def test_format_log_entry_is_dated_single_line():
    now = datetime(2026, 8, 22, 12, 0, 0, tzinfo=timezone.utc)
    line = format_log_entry("ingest", "pages=5", now=now)
    assert line == "- 2026-08-22T12:00:00+00:00 ingest pages=5\n"


def test_render_wiki_index_groups_by_namespace_and_hides_meta():
    pages = [
        SimpleNamespace(namespace="summaries", title="Doc One", page_id="p1"),
        SimpleNamespace(namespace="entities", title="alpha", page_id="p2"),
        SimpleNamespace(namespace="raw", title="log.md", page_id="p3"),
        SimpleNamespace(namespace="raw", title="Doc One", page_id="p4"),
    ]
    index = render_wiki_index("corpus", pages)
    assert "# Wiki index — corpus" in index
    assert "## summaries (1)" in index
    assert "## entities (1)" in index
    assert "## raw (1)" in index  # log.md excluded
    assert "log.md" not in index
    assert "- alpha (`p2`)" in index


def test_render_wiki_index_empty_store():
    assert "_No wiki pages yet._" in render_wiki_index(None, [])


# ── node_write_wiki classification ──────────────────────────────────────────

def test_write_wiki_classifies_into_all_namespaces():
    store = FakeStore()
    repo = FakeRepository(USER_A, store)
    state = asyncio.run(node_write_wiki(make_state(), repo))

    grouped = pages_by_namespace(store)
    assert [p.title for p in grouped["summaries"]] == ["Doc One"]
    # Raw page carries the parsed text verbatim.
    assert grouped["raw"][0].content == "raw body text about vector indexing"
    assert sorted(p.title for p in grouped["entities"]) == ["alpha", "beta", "gamma"]
    assert grouped["topics"][0].title == "Doc One"
    assert "- alpha" in grouped["topics"][0].content
    # summaries + raw + 3 entities + topics
    assert state.wiki_pages_written == 6
    # Every namespace except the log-only pages carries the source doc.
    for page in grouped["summaries"] + grouped["entities"]:
        assert page.source_document_id == state.document_id


def test_write_wiki_appends_log_md_audit_entry():
    store = FakeStore()
    repo = FakeRepository(USER_A, store)
    asyncio.run(node_write_wiki(make_state(), repo))
    log = asyncio.run(repo.read_wiki_log(USER_A, "corpus"))
    assert "ingest" in log
    assert 'title="Doc One"' in log
    assert "source=doc.md" in log


def test_write_wiki_is_idempotent_upsert():
    store = FakeStore()
    repo = FakeRepository(USER_A, store)
    asyncio.run(node_write_wiki(make_state(), repo))
    count_first = len(store.wiki_pages)
    asyncio.run(node_write_wiki(make_state(), repo))
    assert len(store.wiki_pages) == count_first  # refreshed, not duplicated
    log = asyncio.run(repo.read_wiki_log(USER_A, "corpus"))
    assert log.count("ingest") == 2  # but both runs audited


def test_write_wiki_skips_deduplicated_or_error_states():
    store = FakeStore()
    repo = FakeRepository(USER_A, store)
    state = asyncio.run(node_write_wiki(make_state(deduplicated=True), repo))
    assert store.wiki_pages == {}
    assert state.wiki_pages_written == 0
    state = asyncio.run(node_write_wiki(make_state(errors=["boom"]), repo))
    assert store.wiki_pages == {}


def test_write_wiki_without_concepts_skips_entities_and_topics():
    store = FakeStore()
    repo = FakeRepository(USER_A, store)
    state = make_state(wiki_content="Title: Bare\nSummary: no concepts line.")
    asyncio.run(node_write_wiki(state, repo))
    grouped = pages_by_namespace(store)
    assert "entities" not in grouped
    assert "topics" not in grouped
    assert state.wiki_pages_written == 2  # summaries + raw


# ── FakeRepository wiki log semantics ───────────────────────────────────────

def test_read_wiki_log_default_when_empty():
    repo = FakeRepository(USER_A, FakeStore())
    assert asyncio.run(repo.read_wiki_log(USER_A, "corpus")) == WIKI_LOG_EMPTY


def test_append_wiki_log_accumulates_lines():
    repo = FakeRepository(USER_A, FakeStore())
    asyncio.run(repo.append_wiki_log(USER_A, "corpus", "- first\n"))
    page_id = asyncio.run(repo.append_wiki_log(USER_A, "corpus", "- second\n"))
    log = asyncio.run(repo.read_wiki_log(USER_A, "corpus"))
    assert "- first\n" in log and "- second\n" in log
    assert log.index("first") < log.index("second")  # append-only order
    # Other projects stay isolated.
    assert asyncio.run(repo.read_wiki_log(USER_A, "other")) == WIKI_LOG_EMPTY
    assert page_id


# ── GET /api/v1/wiki/index + /wiki/log ──────────────────────────────────────

def test_wiki_index_endpoint_renders_markdown():
    from app.api.router import wiki_index

    store = FakeStore()
    repo = FakeRepository(USER_A, store)
    asyncio.run(node_write_wiki(make_state(), repo))
    response = asyncio.run(wiki_index(project="corpus", repo=repo))
    body = response.body.decode("utf-8")
    assert response.media_type.startswith("text/markdown")
    assert "## summaries" in body
    assert "alpha" in body
    assert "log.md" not in body  # meta artefact hidden from the catalogue


def test_wiki_log_endpoint_returns_audit_trail():
    from app.api.router import wiki_log

    store = FakeStore()
    repo = FakeRepository(USER_A, store)
    asyncio.run(node_write_wiki(make_state(), repo))
    response = asyncio.run(wiki_log(project="corpus", repo=repo))
    body = response.body.decode("utf-8")
    assert response.media_type.startswith("text/markdown")
    assert 'title="Doc One"' in body


def test_wiki_endpoints_reject_invalid_project():
    from fastapi import HTTPException

    from app.api.router import wiki_index, wiki_log

    repo = FakeRepository(USER_A, FakeStore())
    with pytest.raises(HTTPException):
        asyncio.run(wiki_index(project="../evil", repo=repo))
    with pytest.raises(HTTPException):
        asyncio.run(wiki_log(project="..", repo=repo))
