# Pre-Restart Preservation Checkpoint — Privacy RAG Phase 4

**Timestamp (UTC):** 2026-10-14 ~16:15 UTC (IST ~21:45)
**Project:** `C:\Users\AADYA\Desktop\Privacy RAG v1.0`
**Branch:** `research/benchmarking`
**HEAD:** `df469628ee288c69341280fd93f5abd6bcb8ba25`
**Checkpoint type:** preservation-only audit. No ingestion, repairs, commits, or config changes performed.

> ⚠️ **WARNING:** This note records *last-known* state, **not** proof of current container or database health. Docker CLI/database observability was NOT restored before the restart.

## 1. Git preservation summary

`git status --short` at checkpoint time:

**Modified (tracked, 15 files — preserved, untouched):**
- `M .gitignore`
- `M back/app/api/router.py` (strict_embeddings request flag)
- `M back/app/core/dependencies.py`
- `M back/app/database/repository.py` (benchmark work)
- `M back/app/ingestion/parsers.py`
- `M back/app/ingestion/pipeline.py` (strict-embedding implementation)
- `M back/app/query/retriever.py` (benchmark work)
- `M back/requirements.txt`
- `M back/tests/fakes.py` (strict fake)
- `M back/tests/unit/test_parsers.py`
- `M back/tests/unit/test_pipeline.py` (6 strict regression tests)
- `M back/tests/unit/test_repository.py`
- `M back/tests/unit/test_retriever.py`
- `M docker-compose.yml`
- `M docs/RESEARCH_BENCHMARK_PLAN.md`

**Untracked (preserved, untouched):** `back/tests/unit/test_benchmark_runner.py`, `back/tests/unit/test_ingest_dependency.py`, `benchmark_debug*.py`, `benchmarks/`, `conncheck_probe_20261011-174107.md`, `db_documents.txt`, `fix_sql_constants.py`, `move_sql_constants.py`, `phase4/` (ledger, all logs, all CSV reports), `phase4_db_docs.txt`, `phase4_db_verify.txt`, `scripts/` (phase4_ingest.py, repair/verify helpers), plus two stray files (`"back/app/ingestion/pipeline.py "` with trailing space, `"tatus --short"`) left exactly as found.

**Actions explicitly NOT taken:** no reset, checkout, clean, stash, revert, amend, commit, push, or delete. No artifacts overwritten; no reports regenerated.

## 2. Phase 4 state (last reported values — NOT fresh DB verification)

**Ledger totals (`phase4/ledger.json`):** verified **114** · pending **170** · failed **0** · unresolved **0** · skipped_pending_retry **1** (= 285).

**Batch 16 (`phase4/batch16.log` / `phase4/batch16.err` — verified present, 14 log lines / 28 err lines):**
- File 1: `Bio/Artificial intelligence in diagnostic pathology.pdf` — ledger `verified`; doc `40f64909-f479-4e65-a19a-33af40e2983c`; log line `OK chunks=55 (145.6s)`.
- File 2: `Bio/Artificial intelligence in routine  blood tests.pdf` — ledger `verified`; doc `f161dd16-e9aa-4922-b435-8a4f92d8a934`; log line `OK chunks=120 (186.4s)`.
- File 3: `Bio/Assessing Adolescent and Adult Intelligence 3rd ed - A. Kaufman, E. Lichtenberger (Wiley, 2006) WW.pdf` — **UNCERTAIN, pending, unverified**. API returned doc `4ee31f3e-b281-4ac2-b311-4f5dc51b6f1f`, then the runner crashed: `subprocess.TimeoutExpired: docker exec rag-db psql … timed out after 120 seconds` during `_verify_fresh_document`. DB/API agreement, embedding norms, orphans all **unproven**.
- Files 4–5 (`Attention Deficit Disorder - T. Brown…`, `Automatic Multi-View X-Ray_CT Registration…`) — **not started**.
- Skipped neurology PDF (`Bio/Adams and Victor - Principles Of Neurology 7th ed.pdf`) — `skipped_pending_retry`; must NOT be retried automatically.
- **Batch 17 has not started.**

**Strict-embedding work preserved:** request-scoped `strict_embeddings` flag (default false), runner sends `true`, bounded transient-only retries, `repr(exc)` diagnostics, strict zero-vector guard with rollback. Full unit suite last reported **299 passed**.

## 3. Docker Desktop failure symptoms

- `docker ps`, `docker exec`, `docker logs`, and `docker desktop restart` all **hung with zero output** (bounded 25–150s background jobs, cleaned up).
- 9 orphaned `docker.exe` clients found and cleared (client PIDs only); `docker ps` still hung afterwards.
- Approved `docker desktop restart` via CLI could not be delivered over the stalled pipe (150s timeout, no process cycle).
- A manual tray-menu restart was attempted but **did not take effect** — `Docker Desktop` + `com.docker.backend` PIDs still showed **02-10-2026 start times** across two post-restart checks.
- Docker Desktop then **stopped opening**.
- Backend `GET /healthz` last reported **`{"status":"ok"}`** — app stack alive at last check, but Docker CLI/database observability is NOT restored.
- No container restarts, `compose down`, prune, reset, uninstall, volume deletion, or config changes performed.

## 4. Database / runtime notes

- The 15 pre-existing out-of-corpus `/app/data/corpus/research/` rows remain **untouched** (informational, outside the 285-file target).
- No ingestion, repairs, migrations, cleanup, pruning, or DB writes ran during this checkpoint.
- No processes killed except my own wedged `docker.exe` probe clients.

## 5. Next steps after Windows restarts

1. Wait for Docker Desktop to start (whale icon settled; fresh process start times).
2. `docker ps` — confirm expected containers + health.
3. Bounded read-only `SELECT 1` against PostgreSQL.
4. Backend `GET /healthz` — require `{"status":"ok"}`.
5. Reconcile file 3 (`4ee31f3e…`): ownership/project/path/SHA-256, chunk counts, non-null 768-dim embeddings, zero zero-vectors, duplicates/orphans.
6. Independently re-check files 1–2 (`40f64909…`, `f161dd16…`).
7. Only then decide on Batch 16 files 4–5. Do NOT mark file 3 verified without complete evidence; do NOT retry/repair automatically.
