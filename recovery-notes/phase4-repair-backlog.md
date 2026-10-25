# Phase 4 Document Repair Backlog

**Project:** `C:\Users\AADYA\Desktop\Privacy RAG v1.0` · Branch `research/benchmarking`
**Created:** 2026-10-15 (post-Windows-restart). Single persistent record of Phase 4 documents skipped, deferred, or flagged for later repair.
**Maintenance rule:** add/update an entry (with fresh evidence) before proceeding past any strict-embedding failure, zero-vector finding, partial ingestion, or uncertain DB state. Never mark repaired/verified without independent DB verification. Match entries by source path + hash + document ID. Keep consistent with `phase4/ledger.json` without treating unresolved entries as ingested.

## Section 1 — Repair backlog (integrity defects)

### RB-001 — Kaufman intelligence textbook (REPAIRED → VERIFIED; ledger updated)
- **Source file:** `Bio/Assessing Adolescent and Adult Intelligence 3rd ed - A. Kaufman, E. Lichtenberger (Wiley, 2006) WW.pdf`
- **Document ID:** `4ee31f3e-b281-4ac2-b311-4f5dc51b6f1f`
- **Reason:** embedding-integrity failure during the pre-strict ingestion run (Batch 16 file 3).
- **Original evidence:** 2,661 chunks, 2,661 non-null, **324 zero-vectors**, min L2 norm 0; 0 orphans; single doc for hash/path. Verified 2026-10-15 via read-only DB queries. Source SHA `f4d5ffb9…` = stored hash. Runner crashed verifying it (`phase4/batch16.err`: psql timed out after 120s).
- **Repair (2026-10-19):** transactional in-place repair — scoped `DELETE` of the 324 affected rows (chunk_index 2337–2660) + re-`INSERT` with regenerated embeddings, all inside ONE explicit transaction with pre-commit validation. All other columns (`chunk_id`, `content`, `content_hash`, `user_id`, `project`, `created_at`) preserved verbatim; `tsv` is a GENERATED column and was re-derived by Postgres.
- **Embeddings regenerated** with the same production path as the original ingestion: local `nomic-embed-text` (digest `0a109f422b47`), `POST /api/embeddings` with `{"model","prompt"}` and the 2,000-char `PROMPT_CHAR_LIMIT` truncation that `EmbeddingService._embed` applies (`back/app/ingestion/pipeline.py:196`). The router path truncates identically (`pipeline.py:188`).
- **Provenance validation:** re-embedding live DB content reproduces the artifact at cosine `1.000000`; re-embedding the *unaffected* chunks (0–2336) reproduces their *stored* vectors at cosine `0.9999999`, proving the artifact uses the identical method as the document's healthy rows.
- **Post-commit verification (independent connection):** 2,661 chunks, indices contiguous 0–2660, **0 zero-vectors** (SQL-verified: 2,661 non-zero of 2,661), all 2,661 satisfy `sha256(content) == content_hash`, cosine(stored, artifact) min/max/mean = `1.00000000`, 2,337 unaffected rows byte-identical (embeddings included), 324 repaired rows identical to the pre-repair backup on every preserved column. Document row, 6 wiki pages, 1 `ingest_log` eval row (chunk_count 2,661) and 93 `session_turns` all intact. Semantic retrieval now returns repaired chunks in top-5 for queries whose answer lives only in 2337–2660.
- **Database state:** present, healthy (2,661 / 2,661 / 0). **Action required:** none — `phase4/ledger.json` status flipped `unresolved` → `verified` on 2026-10-20 (reason `db-verified (no API record this session)`, `zero_vectors` 324 → 0, one `repair-verified` history record appended). **Status:** repaired → verified. **Batch:** 16.
- **Notes:** ledger now `verified` (was `unresolved` with reason "324 zero-vector embeddings" until 2026-10-20); original history preserved and the `repair-verified` record appended. Source hash `2e3e25d4…` n/a; source SHA `f4d5ffb9…` matches stored `content_hash`. **Note:** the earlier 324-row CSV export `chunks_backup_4ee31f3e_2337_2660.csv` has a mojibake-corrupted `content` column — it is NOT a faithful content backup (sha256 of its content matches 0/324 stored hashes). The authoritative pre-repair backup is `/tmp/full_backup_4ee31f3e_all.jsonl` (all 2,661 rows, UTF-8 clean), mirrored to `C:\Users\AADYA\AppData\Local\Temp\phase_c_repair_artifacts\`.

### RB-002 — 131 trading strategies (REPAIRED → VERIFIED)
- **Source file:** `AI/131 trading strategies.pdf`
- **Document ID:** `4f08eff8-7b97-41cb-890f-ab6ca2bc4917` (post-repair; pre-repair `519dd517…` had 1 zero-vector of 71).
- **Reason:** historical zero-vector anomaly (1/71).
- **Evidence:** `phase4/repair1.log`: cleanup (eval_logs=1, wiki_pages=9, 0 orphans), re-ingest, `REPAIR VERIFIED — 71 chunks, 0 zero-vectors`. Fresh DB check 2026-10-15: 71/71/0. Ledger `verified`.
- **Database state:** present, healthy. **Action:** none. **Status:** repaired → verified. **Batch:** historical.
- **Notes:** source hash `2e3e25d4…`. Original failure evidence preserved above.

### RB-003 — MobiEdit paper (REPAIRED → VERIFIED)
- **Source file:** `AI/2506.13772v1.MobiEdit- Resource-efficient Knowledge Editing for Personalized On-device LLMs.pdf` (exact name from ledger; not the truncated `MobiEdit…`).
- **Document ID:** `eaeae3c8-f974-4ad0-9c4a-4c66d5b54ad2` (post-repair; pre-repair `40c1ed92…` had 3 zero-vectors of 35).
- **Reason:** historical zero-vector anomaly (3/35).
- **Evidence:** `phase4/repair2.log`: cleanup (eval_logs=1, wiki_pages=8, 0 orphans), re-ingest, `REPAIR VERIFIED — 35 chunks, 0 zero-vectors`. Fresh DB check 2026-10-15: 35/35/0. Ledger `verified`.
- **Database state:** present, healthy. **Action:** none. **Status:** repaired → verified. **Batch:** historical.
- **Notes:** source hash `a429eaa7…`. Original failure evidence preserved above.

### RB-004 — Adverse Drug Reactions (REPAIRED → VERIFIED, reference only)
- **Source file:** `Bio/Adverse Drug Reactions (Michael Holt, Cynthia Ju (auth.) etc.) (Z-Library).pdf`
- **Document ID:** `157a2df6-ffb7-4ace-bd9b-f2e41d444b2f` (post-repair; pre-repair `3cb1e1d5…` had 3 zero-vectors of 1474).
- **Reason:** embedding-integrity failure (3/1474) in Batch 13 pre-strict window.
- **Evidence:** `phase4/repair_adr.log`: cleanup (eval_logs=1, wiki_pages=9, 0 orphans), strict re-ingest, `REPAIR VERIFIED — 1474 chunks, 0 zero-vectors`. Ledger verified.
- **Database state:** present, healthy (per repair verification; not re-queried in this task). **Action:** none. **Status:** repaired → verified. **Batch:** 13.
- **Notes:** reference precedent for the RB-001 repair procedure.

## Section 2 — Deferred ingestion / retry (NOT integrity defects)

### DI-001 — Neurology textbook (DEFERRED; no defect established)
- **Source file:** `Bio/Adams and Victor - Principles Of Neurology 7th ed.pdf`
- **Document ID:** none (no document committed; client timeout, no DB row at last check).
- **Reason:** deferred — Batch 12 client timeout with `embed_failed` events in the backend window; never retried/repaired/deleted per instruction.
- **Evidence:** `phase4/batch12.log` timeout entry; ledger `skipped_pending_retry`, sha `c5783f57…`. No defect proven (no committed document).
- **Database state:** absent (at last check). **Action:** retry-after-verification in a later run (NOT transactional repair). **Status:** deferred. **Batch:** 12.
- **Notes:** must NOT be retried automatically; must NOT be labeled corrupted.

## Open-item summary
- Open repair items: **0** — RB-001 repaired, DB-verified and ledger-`verified` (2,661 chunks / 0 zero-vectors; ledger flipped 2026-10-20).
- Repaired/verified (history preserved): **4** (RB-001, RB-002, RB-003, RB-004).
- Deferred ingestion/retry (not repairs): **1** (DI-001).
- Historical entries still uncertain: **none** — RB-001 re-verified healthy on 2026-10-19 (0 zero-vectors); RB-002 and RB-003 re-verified healthy on 2026-10-15 (0 zero-vectors each).

