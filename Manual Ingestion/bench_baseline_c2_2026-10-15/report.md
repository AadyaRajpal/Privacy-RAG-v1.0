# Phase 4 Baseline Benchmark — concurrency 2 (bench_baseline_c2)
Date: 2026-10-15 · Machine: i5-1235U (10C/12T), 7.86 GiB RAM, NO GPU (CPU-only Ollama, host-side localhost:11434)
Model: nomic-embed-text (768-dim) served by HOST Ollama (not the rag-ollaga container)
Runner: scripts/phase4_ingest_one.py — one container path, force=false, strict_embeddings=true, no queue
File: planetary/Ralph Pudritz et al (eds.) - Planetary Systems and Origins Life.pdf (4.58 MB — exact
      median by size of the 157 pending files at run time; sha256 2534bb7f99aa6dab…, DB-verified before run: 0 rows, 0 hash dupes)

## Headline numbers
| Metric                          | Value |
|---------------------------------|-------|
| API-reported duration           | 829.8 s |
| Chunks                          | 765 (all 768-dim, 0 null, 0 zero-vectors — verified) |
| **Whole-file throughput**       | **55.3 chunks/min** (0.92 chunks/s) |
| Embed-phase span (first→last POST /api/embeddings) | 752.2 s (05:46:52Z → 05:59:24Z, exactly 765 POSTs) |
| **Embed-only throughput**       | **61.0 chunks/min** (1.02 chunks/s) |
| Non-embed overhead (parse+wiki+verify+ledger) | ~77.6 s |
| Model cold-load (empty /api/ps at start → first observed resident) | bracketed 200 s into run (incl. thrash window; see below) |

Comparison to Batch 18 (5 files, strict): 68.7 chunks/min whole-file on much larger books.
This mid-size file's whole-file rate is lower mainly because per-file fixed costs (cold model load,
parse, wiki-gen) amortize over fewer chunks. Embed-only rate is the stable per-chunk floor.

## Memory profile (sampler: 178 samples @5 s, ram_sampler.csv)
- Start free: 890 MB / 7863 MB. End: ~887 MB. Run average free: 731 MB.
- **Thrash episode, 11:15:57–11:20:38 local (~4.7 min, 35 samples below the 300 MB HALT floor,
  min 3.9 MB free)**: coincided with wiki-gen (llama3.2:3b) load + nomic-embed-text cold load.
  System survived: no container restarts, no OOM kill, DB/backend stayed healthy ("Up 2 hours" continuous).
  The in-flight POST was NOT killed — client abort cannot stop server-side work and would have created
  a transport-timeout "server may have committed" state; thrash resolved on its own.
- Embed phase itself ran thrash-free (free RAM 600–1480 MB after ~11:21).
- Docker VM stayed within its 5.786 GiB budget: rag-backend peaked ~415 MiB, rag-db ~336 MiB, rag-ollaga ~122 MiB.
- Ollama (host) RSS reported low (5–19 MB) via process view; model pages live in file-backed/standby memory.

## Throughput decomposition (what an optimization must attack)
- 765 chunks / 752 s embed window = **1.018 chunks/s ≈ 0.982 s per chunk**.
- Backend logged exactly one POST /api/embeddings per chunk (765 posts = 765 chunks) — confirms the
  one-text-per-request bottleneck; OLLAMA_NUM_PARALLEL=2 allows 2 concurrent texts/request, so the
  client is leaving ~2× on the table at the request level (server processes 2 texts per request,
  pipeline sends 1).
- Wiki-gen is serial and precedes embedding per file (~90 s class cost; here parse+wiki+verify totaled ~78 s).

## Integrity verdict
ALL GATES PASS (see integrity_gate.txt): exact path/user/project, content_hash match, API==DB chunk
count 765, non-null 765/765, zero-vectors 0, dims 768, orphan chunks 0, no defect log hits,
ledger entry verified with history. Documents table +1 (167→168) — benchmark doubled as real
Phase 4 progress; ledger_pre.json preserves pre-run state for audit.

## Implications for the optimization decision
1. Embed-only floor is ~61 chunks/min at concurrency 2 with ONE text per request.
2. The highest-leverage, lowest-risk change remains the batched /api/embed endpoint (server already
   supports a prompt list with OLLAMA_NUM_PARALLEL=2; client currently doesn't use it) — potential
   ~2× request-efficiency with zero additional RAM footprint.
3. Raising EMBED_MAX_CONCURRENT above 2 is NOT justified: the 4.7-minute sub-300 MB thrash episode
   during model load shows there is effectively no spare RAM headroom for more concurrent model
   inference; any throughput gain would come at thrash cost and risk OOM-killing the DB.
4. Serial wiki-gen (~78 s non-embed overhead here) is the second target for larger books it matters less;
   for mid-size files it is ~9–13% of wall time.

## Artifacts
run.log (runner stdout), run.err (empty), ram_sampler.csv (178 samples), HALT.txt (35 thrash entries),
backend_log_window.txt (3000 lines), integrity_gate.txt, ledger_pre.json (pre-run ledger snapshot),
sampler.ps1, sampler.pid, runner.pid, run_started.txt, status_now.txt
