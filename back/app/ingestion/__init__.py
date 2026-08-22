"""Ingestion package — ACCT-04 (Day 1, Task 2).

Document parsers + chunking strategies live in :mod:`app.ingestion.parsers`;
the embedding service and the 4-node ingestion pipeline live in
:mod:`app.ingestion.pipeline`. All DB writes go through
:mod:`app.database.repository` — no raw SQL is issued from this package.
"""
