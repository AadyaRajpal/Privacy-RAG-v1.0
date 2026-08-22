"""LangGraph IngestionAgent (V3 Layer 7).

Wraps the four ingestion node functions from ``app.ingestion.pipeline`` in a
compiled ``StateGraph``:

    START -> parse -> extract_entities -> embed_and_write -> write_wiki -> END

Node logic is unchanged — the graph only fixes the topology. The mutable
:class:`IngestionState` travels through a single ``state`` channel because
the nodes mutate-and-return rather than emitting partial dicts.
"""

from __future__ import annotations

from typing import Any, TypedDict

from app.database.repository import Repository
from app.ingestion.pipeline import (
    EmbeddingService,
    IngestionState,
    node_embed_and_write,
    node_extract_entities,
    node_parse,
    node_write_wiki,
)


class IngestionGraphState(TypedDict):
    """Single-channel wrapper around the mutable pipeline state."""

    state: Any


def build_ingestion_graph(repo: Repository, embedder: EmbeddingService):
    """Compile the 4-node ingestion graph with repo/embedder bound."""
    from langgraph.graph import END, START, StateGraph

    async def parse(gs: IngestionGraphState) -> dict:
        return {"state": await node_parse(gs["state"], repo)}

    async def extract_entities(gs: IngestionGraphState) -> dict:
        return {"state": await node_extract_entities(gs["state"], repo)}

    async def embed_and_write(gs: IngestionGraphState) -> dict:
        return {"state": await node_embed_and_write(gs["state"], repo, embedder)}

    async def write_wiki(gs: IngestionGraphState) -> dict:
        return {"state": await node_write_wiki(gs["state"], repo)}

    graph = StateGraph(IngestionGraphState)
    graph.add_node("parse", parse)
    graph.add_node("extract_entities", extract_entities)
    graph.add_node("embed_and_write", embed_and_write)
    graph.add_node("write_wiki", write_wiki)
    graph.add_edge(START, "parse")
    graph.add_edge("parse", "extract_entities")
    graph.add_edge("extract_entities", "embed_and_write")
    graph.add_edge("embed_and_write", "write_wiki")
    graph.add_edge("write_wiki", END)
    return graph.compile()


async def run_ingestion_graph(
    state: IngestionState, repo: Repository, embedder: EmbeddingService
) -> IngestionState:
    """Execute the compiled graph over one file and return the final state."""
    compiled = build_ingestion_graph(repo, embedder)
    result = await compiled.ainvoke({"state": state})
    return result["state"]


class IngestionAgent:
    """LangGraph facade matching the pipeline's public surface.

    Falls back to the linear node chain when langgraph is not installed so
    the agent keeps working in minimal environments.
    """

    def __init__(self, repo: Repository, embedder: EmbeddingService | None = None) -> None:
        self.repo = repo
        self.embedder = embedder or EmbeddingService()

    async def run(
        self, file_path: str, project: str, user_id: str, force: bool = False
    ) -> IngestionState:
        state = IngestionState(
            file_path=file_path, project=project, user_id=user_id, force=force
        )
        try:
            return await run_ingestion_graph(state, self.repo, self.embedder)
        except ImportError:  # langgraph absent — linear fallback
            state = await node_parse(state, self.repo)
            state = await node_extract_entities(state, self.repo)
            state = await node_embed_and_write(state, self.repo, self.embedder)
            state = await node_write_wiki(state, self.repo)
            return state
