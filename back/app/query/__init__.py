"""Query / RAG package — ACCT-05 (Day 2, Task 3).

Hybrid retrieval (vector + full-text, query expansion, RRF re-ranking) lives
in :mod:`app.query.retriever`; the 5-node query agent, streaming generation
and SSE plumbing live in :mod:`app.query.agent`. All DB access goes through
:mod:`app.database.repository` — no raw SQL is issued from this package, and
the only network target is the local Ollama endpoint (zero external AI calls).
"""
