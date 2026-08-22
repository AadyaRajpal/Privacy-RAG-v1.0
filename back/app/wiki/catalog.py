"""Wiki catalogue helpers — V3 Layer 11.

Pure functions behind the wiki file-store restructure:

* **Namespaces** — wiki pages are partitioned into ``summaries`` (LLM
  document summaries), ``entities`` (one stub page per extracted key
  concept), ``topics`` (per-document topic maps) and ``raw`` (verbatim
  parsed text, plus the reserved meta artefacts).
* **index.md** — catalogue of every wiki page, grouped by namespace and
  rendered on demand (never stored, so it cannot go stale).
* **log.md** — append-only audit trail of wiki changes; each ingestion
  appends one dated line via the repository's atomic SQL append.

No I/O here — the repository and the API layer call into these helpers.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

#: The four L11 wiki namespaces, in catalogue display order.
NAMESPACES = ("summaries", "entities", "topics", "raw")

#: Reserved meta artefacts living in the ``raw`` namespace — excluded
#: from the index catalogue so it only lists content pages.
META_TITLES = frozenset({"index.md", "log.md"})

#: Hard cap on entity pages written per document (bounded write fan-out).
MAX_ENTITY_PAGES = 8
#: Entity titles are bounded so a runaway concept cannot blow up the
#: 200-char title column.
MAX_CONCEPT_LENGTH = 80

#: Header written when a log.md page is first created.
WIKI_LOG_HEADER = "# Wiki change log (log.md)\n\n"
#: Returned by read paths when a project has no log yet.
WIKI_LOG_EMPTY = WIKI_LOG_HEADER + "_No changes recorded yet._\n"

_CONCEPTS_RE = re.compile(r"^Key concepts:\s*(.+)$", re.IGNORECASE | re.MULTILINE)


def parse_key_concepts(wiki_content: str | None) -> list[str]:
    """Extract the 'Key concepts:' comma list from an LLM wiki summary.

    Case-insensitive deduplication preserves first-seen order; list is
    capped at :data:`MAX_ENTITY_PAGES` and each entry at
    :data:`MAX_CONCEPT_LENGTH` chars. Empty result when the summary has
    no concepts line (degraded placeholder extractions still carry one).
    """
    if not wiki_content:
        return []
    match = _CONCEPTS_RE.search(wiki_content)
    if match is None:
        return []
    seen: set[str] = set()
    concepts: list[str] = []
    for part in re.split(r"[,;]", match.group(1)):
        concept = part.strip().strip("*-•").strip()
        if not concept or concept.lower() in seen:
            continue
        seen.add(concept.lower())
        concepts.append(concept[:MAX_CONCEPT_LENGTH])
        if len(concepts) >= MAX_ENTITY_PAGES:
            break
    return concepts


def format_log_entry(action: str, detail: str, now: datetime | None = None) -> str:
    """One append-only log.md line: UTC timestamp, action, detail.

    ``now`` is injectable for deterministic tests; production callers
    leave it None for the real clock.
    """
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    return f"- {stamp} {action} {detail}\n"


def render_wiki_index(project: str | None, pages) -> str:
    """index.md — the caller's wiki pages grouped by namespace.

    ``pages`` are repository WikiPage models (duck-typed: ``namespace``,
    ``title``, ``page_id``). Meta artefacts (log.md/index.md) are
    excluded; an empty store renders an explicit placeholder.
    """
    header = f"# Wiki index — {project}" if project else "# Wiki index"
    lines: list[str] = [header, ""]
    total = 0
    for namespace in NAMESPACES:
        ns_pages = [
            p
            for p in pages
            if getattr(p, "namespace", "summaries") == namespace
            and p.title not in META_TITLES
        ]
        if not ns_pages:
            continue
        lines.append(f"## {namespace} ({len(ns_pages)})")
        lines.extend(
            f"- {p.title} (`{p.page_id}`)"
            for p in sorted(ns_pages, key=lambda p: p.title.lower())
        )
        lines.append("")
        total += len(ns_pages)
    if total == 0:
        lines.append("_No wiki pages yet._")
    return "\n".join(lines) + "\n"
