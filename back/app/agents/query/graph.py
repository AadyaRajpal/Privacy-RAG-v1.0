"""LangGraph QueryAgent (V3 Layer 7).

Wraps the five query node functions from ``app.query.agent`` in a compiled
``StateGraph``:

    START -> resolve_session -> retrieve -> generate -> eval -> persist -> END
                               |--> replay_cached ------|

``resolve_session`` performs the hot-question cache lookup; the conditional
edge replays passing cached answers straight to persistence (their history
stays complete) without re-running retrieval/generation/eval.
"""

from __future__ import annotations

from typing import Any, TypedDict

from app.database.repository import Repository
from app.query.agent import (
    QueryState,
    node_eval,
    node_generate,
    node_persist,
    node_replay_cached,
    node_resolve_session,
    node_retrieve,
)
from app.query.cache import query_cache


class QueryGraphState(TypedDict):
    """Channels: the mutable QueryState + the resolved cache entry."""

    state: Any
    cache_entry: Any


def build_query_graph(
    repo: Repository,
    retrieval_svc,
    generation_svc,
    eval_service,
):
    """Compile the 5-node query graph (+ cache-replay edge) with services bound."""
    from langgraph.graph import END, START, StateGraph

    async def resolve_session(gs: QueryGraphState) -> dict:
        state = await node_resolve_session(gs["state"], repo)
        entry = await query_cache.get(
            query=state.query, user_id=state.user_id, project=state.project
        )
        return {"state": state, "cache_entry": entry}

    def route_after_resolve(gs: QueryGraphState) -> str:
        return "replay_cached" if gs.get("cache_entry") is not None else "retrieve"

    async def replay_cached(gs: QueryGraphState) -> dict:
        state = await node_replay_cached(gs["state"], gs["cache_entry"])
        return {"state": state}

    async def retrieve(gs: QueryGraphState) -> dict:
        return {"state": await node_retrieve(gs["state"], repo, retrieval_svc)}

    async def generate(gs: QueryGraphState) -> dict:
        return {"state": await node_generate(gs["state"], generation_svc)}

    async def evaluate(gs: QueryGraphState) -> dict:
        return {"state": await node_eval(gs["state"], eval_service)}

    async def persist(gs: QueryGraphState) -> dict:
        return {"state": await node_persist(gs["state"], repo)}

    graph = StateGraph(QueryGraphState)
    graph.add_node("resolve_session", resolve_session)
    graph.add_node("replay_cached", replay_cached)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("eval", evaluate)
    graph.add_node("persist", persist)
    graph.add_edge(START, "resolve_session")
    graph.add_conditional_edges(
        "resolve_session", route_after_resolve,
        {"replay_cached": "replay_cached", "retrieve": "retrieve"},
    )
    graph.add_edge("replay_cached", "persist")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "eval")
    graph.add_edge("eval", "persist")
    graph.add_edge("persist", END)
    return graph.compile()


async def run_query_graph(
    state: QueryState,
    repo: Repository,
    retrieval_svc,
    generation_svc,
    eval_service,
) -> QueryState:
    """Execute the compiled query graph and return the final QueryState."""
    compiled = build_query_graph(repo, retrieval_svc, generation_svc, eval_service)
    result = await compiled.ainvoke({"state": state, "cache_entry": None})
    return result["state"]
