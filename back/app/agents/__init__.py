"""LangGraph agent workflows (V3 Layer 7).

Three compiled StateGraph agents wrap the existing node functions:
    * ingestion — parse -> extract_entities -> embed_and_write -> write_wiki
    * query     — resolve_session -> retrieve -> generate -> eval -> persist
                  (+ conditional replay_cached edge for hot questions)
    * lint      — walk_pages -> contradiction_scan -> gap_scan -> report
"""
