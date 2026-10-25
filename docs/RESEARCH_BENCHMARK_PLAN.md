# Research Benchmark Plan — Privacy RAG Research Project

> **Status:** Plan (no benchmark has been executed). Created 2026-08-28 in the V0.1 workspace as part of the handoff package.
> **Companion docs:** `docs/GIT_IDENTITY_AUDIT.md` (repository identity) and `docs/CLINE_HANDOFF.md` (START HERE).
> **IMPORTANT:** This document is a **planning artifact**. **No benchmark results exist yet** and none are claimed. Any future runner must never fabricate missing measurements.

---

## 1. Research paper direction

**Paper title (working):**

> Building Production-Grade RAG on Commodity Hardware: Lessons from a Fully Local Privacy-First System

**Core thesis:**

> Can a fully-local, privacy-first RAG system be production-grade on commodity hardware?

The research is a **systems/engineering benchmark**. It measures the existing V1.0/V3 RAG stack under controlled, reproducible workloads — it does **not** depend on a large human-labelled Q&A dataset as its primary contribution (that limitation is documented in §6).

**Target system:** the complete V1.0/V3 system in `C:\Users\AADYA\Desktop\Privacy RAG v1.0` (GitHub `AadyaRajpal/Privacy-RAG-v1.0`). This is the system that was recently debugged and is the basis of the paper.

---

## 2. Research questions (RQ1–RQ9)

| # | Question |
|---|---|
| RQ1 | What are TTFT and end-to-end **p50 / p95 / p99** latencies on commodity hardware (single user)? |
| RQ2 | Which pipeline stages dominate query latency (embedding, ANN, BM25, fusion, rerank, prompt, LLM TTFT, generation)? |
| RQ3 | What sustained **QPS** and **tokens/second** can the local stack achieve? |
| RQ4 | What **CPU / RAM / disk** resources are consumed during steady-state querying and ingestion? |
| RQ5 | How do latency and QPS change across concurrency levels **1, 2, 5, 10**? |
| RQ6 | What are the **document / page / chunk** processing rates and ingestion costs? |
| RQ7 | How do **vector-only, keyword/BM25-only, hybrid, and hybrid+rerank** compare (using the existing components)? |
| RQ8 | Does **tenant isolation / privacy** remain correct under concurrent use? |
| RQ9 | What do the **existing evaluation mechanisms** report (with limitations clearly documented)? |

---

## 3. Experiments (E1–E9)

### E1 — Single-user latency distribution
- TTFT, end-to-end latency, token streaming; report p50, p95, p99.

### E2 — Pipeline latency breakdown
- Measure the **existing** stages: query embedding, vector (ANN) retrieval, keyword (BM25) retrieval, hybrid fusion, reranking, prompt construction, LLM TTFT, generation, and total latency.

### E3 — Throughput staircase
- Concurrency / workers: **1, 2, 5, 10**.
- Measure: QPS, tokens/sec, successful requests, failed requests.

### E4 — Resource profile
- CPU, RAM, disk during query and ingestion workloads (steady-state, not just peak).

### E5 — Concurrency scaling
- Repeat latency measurements at 1, 2, 5 and 10 concurrent users.

### E6 — Ingestion benchmark
- Document count, page count, chunk count, total ingestion time, embedding time, chunks/min, pages/min.

### E7 — Retrieval ablation
- Compare **vector, keyword/BM25, hybrid, hybrid+rerank**.
- Candidate metrics: recall@k, MRR, hit-rate.
- **IMPORTANT constraint:** the existing HTTP API exposes hybrid retrieval and does **not** expose every retrieval mode as a simple API parameter. Retrieval ablation MUST be implemented carefully using the **existing** retrieval components (e.g. `back/app/query/retriever.py`, RRF, `Repository` search) — **never** by building a second retrieval implementation.
---

## 5. Benchmark metrics catalogue

- **Latency:** TTFT, end-to-end latency, p50, p95, p99.
- **Pipeline:** embedding latency, retrieval latency, ANN latency, BM25 latency, fusion latency, reranking latency, prompt construction latency, LLM TTFT, generation latency.
- **Throughput:** QPS, tokens/sec, chunks/min, pages/min.
- **Resources:** CPU, RAM, disk usage / delta.
- **Retrieval (E7):** recall@k, MRR, hit-rate.
- **Evaluation (E9):** faithfulness, relevance, context precision, and other metrics produced by the V1.0 evaluation implementation.
- **Privacy (E8):** cross-tenant leakage, cross-project leakage, citation leakage.

---

## 6. Dataset requirements and the missing golden-set limitation

- **Document corpus:** reuse the existing corpus/data in the V1.0 workspace (e.g. `data/corpus` test PDFs, sample markdown files, `perf/seed.txt`). The exact set must be **pinned per run** and its hash recorded so ingestion is repeatable.
- **Query set:** a fixed list of real, answerable topical queries authored from the corpus (tagged with expected source doc/chunk where used for retrieval metrics). No invented ground-truth answers.
- **MISSING PREREQUISITE (documented limitation):** there is **no confirmed labelled golden Q&A dataset** committed to the repository (the V0.1 `Skills/SKILL_GOLDEN_SET_AND_RUNBOOKS.md` only documents how to build one — 100 Q&A pairs — but no dataset file exists). The benchmark must **not fabricate ground truth**. E7 recall/MRR metrics and E9 semantic judgement are limited by this until a labelled set is produced. The systems/engineering focus (latency, throughput, resources, privacy) does **not** depend on it.

### E8 — Privacy / tenant isolation
- Same-user retrieval, cross-user isolation, cross-project isolation, citation leakage, concurrent isolation.
- Reuse existing E2E assertions (the V1.0 `back/tests`) where appropriate.

### E9 — Evaluation capture
- Capture outputs of the **existing evaluation service** (`back/app/eval/`).
- **IMPORTANT:** the V0.1 audit found `MockEvalService` constant scores — that limitation applies to the OLD V0.1 system only. The V1.0/V3 system contains a **real evaluation implementation** under `back/app/eval/` (`service.py`, `judge.py`, `metrics.py`). Do **not** assume the old V0.1 limitation applies to V1.0 without inspecting the V1.0 code.

---

## 7. Benchmark methodology

- A **runner script** drives every experiment. Per experiment the runner:
  1. Validates the system is running (`/healthz`, `/readyz`).
  2. Validates configuration (models, top-k, concurrency, dataset).
  3. Records hardware/software/model/config metadata.
  4. Prepares or verifies the dataset (pinned copy + hash).
  5. Warms up the system.
  6. Executes the controlled, repeated measurements.
  7. Collects raw samples.
  8. Computes aggregates.
  9. Saves raw + summary outputs under `benchmarks/results/<run_id>/`.
  10. Never fabricates missing measurements (failed requests are recorded as failures, not silently dropped).
  11. Never overwrites a previous run (unique `run_id` per run).
- End-to-end latency measures the **real HTTP + real Ollama** path via the existing API (`POST /api/v1/query`, SSE).
- Pipeline breakdown and retrieval ablation call the **existing** Python components in-process (embedding, retrieval, generation, eval) and time each real method — no second implementation of the pipeline.

### Warm-up procedure
- Run the same workload **N non-recorded warm-up rounds** before measurement (loads models into Ollama, warms the DB pool, primes JIT).
- Control **cache state** explicitly and record it: the hot-question cache (TTL 300s, pass-only) materially changes latency. Either flush between measured samples or intentionally exercise the warm path — record which.

### Number of repetitions
- Default `REPS = 10` recorded samples per (experiment, concurrency); use `REPS = 20` at 5/10 workers for p99 stability. Configurable.

### Concurrency methodology
- `asyncio` workers (or a thread pool for a sync client), one distinct dev identity per worker (`X-Dev-User: bench-<run_id>-<worker>@test.local`) to avoid cross-tenant cache collisions and the per-user rate limit.
- Ramp: warm-up at the level, then a steady measurement window (e.g. 30s), sampling TTFT per request.
- Record `OLLAMA_NUM_PARALLEL` — it caps real concurrency.
- Report per-level p50/p95/p99 and aggregate QPS.

---

## 8. Result schema and reproducibility

### Result structure (one directory per run)
A unique run ID (`UTC timestamp + uuid`), and inside it:
- `run_meta.json` — everything needed to reproduce: run ID, timestamps, OS, CPU, RAM, Python version, package versions, Docker version, model names, embedding model, chunking configuration, top_k, concurrency, dataset identity/hash, cache state, warm-up procedure, Ollama config (`OLLAMA_NUM_PARALLEL`).
- `raw.jsonl` — every raw sample (timestamp, phase, worker, request ID, query ID, stage times, token count, pass/fail).
- `summary.json` — aggregates per experiment/level: p50/p95/p99, QPS, tokens/sec, resources, quality metrics.
- `summary.csv` — flattened aggregate rows.

### Reproducibility requirements
- Monotonic clock for all latency measurements.
- No fabricated missing measurements.
- Raw samples retained; aggregates derived from raw.
- Pinned dataset (hash recorded).
- Pinned dependency versions (`requirements.txt` / `package-lock.json`), pinned models.
- Deterministic seeds where any randomness exists.
---

## 4. Independent vs dependent variables

---

## 9. Expected benchmark directory structure

```
benchmarks/
    README.md            # how to run the benchmark suite
    datasets/            # pinned corpus + query sets (with manifest)
    configs/             # experiment configs (JSON), e.g. research.json
    scripts/
        run_benchmark.py # reproducible runner (see below)
    results/             # one subdirectory per run_id; never overwritten
```

### Proposed runner contract — `benchmarks/scripts/run_benchmark.py`
The runner (future work) must:
1. Validate that the system is running.
2. Validate configuration.
3. Record hardware/software/model information.
4. Prepare or verify the dataset.
5. Warm up the system.
6. Execute controlled experiments.
7. Collect raw measurements.
8. Calculate aggregates.
9. Save raw and summary results.
10. Never fabricate missing measurements.
11. Preserve every run under a unique run ID.

---

## 10. EXISTING SYSTEM COMPONENTS (reusable) vs NEW BENCHMARK INFRASTRUCTURE (to create)

### EXISTING SYSTEM COMPONENTS — reuse, do not reimplement
- **FastAPI endpoints** — `POST /api/v1/ingest` (ingestion), `POST /api/v1/query` (SSE query), `/api/v1/eval/*` (eval capture), `/api/v1/wiki/*`.
- **Retrieval** — `back/app/query/retriever.py` (hybrid retrieval, query expansion, RRF `RRF_K = 60`), `back/app/agents/query/`.
- **Embedding service** — local Ollama `nomic-embed-text` (768-dim), wrapper in the ingestion pipeline.
- **Generation service** — local Ollama generation with streaming.
- **Evaluation service** — `back/app/eval/` (`service.py`, `judge.py`, `metrics.py`) — real LLM judge.
- **Ingestion pipeline** — `back/app/ingestion/pipeline.py` + `parsers.py`.
- **Privacy / E2E assertions** — existing `back/tests` (e.g. tenant-isolation tests) as harness for E8.
- **Docker Compose** — full stack with `db`, `ollama`, `db-migrate`, `backend`, `frontend`, `prometheus`, `grafana`.
- **Observability** — Prometheus/Grafana (V3 L14) for resource capture where useful.
- **Reference profiles** — old `quick_ttft_sample.py` / `profile_throughput.py` (from the V0.1 planning folder) as implementation references only, **not** the final benchmark.

### NEW BENCHMARK INFRASTRUCTURE THAT MUST BE CREATED
- `benchmarks/` skeleton (README, datasets, configs, scripts, results).
- `benchmarks/scripts/run_benchmark.py` runner (per the contract above).
- **Instrumentation adapter** — thin wrapper that times the existing retrieval/embedding/generation/eval methods in-process (no pipeline rewrite).
- **Retrieval-mode toggle harness** for E7 (vector / keyword / hybrid, where hybrid IS the existing RRF fusion; there is no fourth mode and hybrid_rerank is UNAVAILABLE - V1.0 ships no reranker) built on the existing components.
- **Resource monitor** — psutil (local) or Docker stats (container) capture for E4.
- **Dataset utility** — pin/copy the corpus to `benchmarks/datasets/` and record hashes.
- **Result schema writers** — `run_meta.json` / `raw.jsonl` / `summary.json` / `summary.csv`.
- **Hardware/software fingerprint** capture.
- (Optionally) a labelled golden Q&A set for E7/E9 — flagged as a missing prerequisite, requires explicit human content work.

---

## 11. Status assertion

- **No benchmark has been executed** for this plan.
- **No benchmark results exist**; none should be claimed or fabricated.
- The environment must be re-verified in the V1.0 workspace before any run (Docker Desktop availability, backend, DB, Ollama models and `.env`).
### Independent variables (controlled / recorded)
- Concurrency level `C ∈ {1, 2, 5, 10}` (bounded by `OLLAMA_NUM_PARALLEL`).
- Retrieval mode `M ∈ {vector, keyword, hybrid}` (E7 only, in-process toggle over existing components; hybrid IS the existing RRF fusion; `hybrid_rerank` is UNAVAILABLE - V1.0 ships no reranker component).
- Dataset / query set (pinned file set; dataset hash recorded).
- `top_k` (fixed; recorded).
- Chunking configuration (recorded).
- Model + embedding model (recorded).
- Cache state (hot-query cache TTL 300s — controlled and recorded).
- Hardware identity (recorded).

### Dependent variables (measured, never fabricated)
- Latency: TTFT, end-to-end, percentile ladder (p50/p95/p99), per-stage times.
- Throughput: queries/sec, tokens/sec, chunks/min, pages/min.
- Resources: CPU %, RAM (peak/resident), disk delta.
- Retrieval (E7): answer_overlap_hit_rate_at_k, answer_overlap_recall_at_k, answer_overlap_mrr_at_k - AUTOMATED SILVER-LABEL proxies (lexical overlap of authored reference answers vs retrieved chunk content), NOT human-annotated gold labels; null when no positive silver label exists, never zero.
- Evaluation (E9): faithfulness, relevance, context precision, hallucination guard result, and any other metrics the V1.0 eval service actually produces.
- Privacy (E8): cross-tenant / cross-project leakage, citation leakage.