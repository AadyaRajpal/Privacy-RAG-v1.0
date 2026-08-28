```markdown
# CLINE HANDOFF — START HERE

> **Handoff created:** 2026-08-28
> **Handoff location (workspace where this was written):** `C:\Users\AADYA\Desktop\Privacy RAG` — **this folder is the BASIC V0.1 / Lineage-A repository.** Documentation only was created here; no application code or Git history was modified.
> **Future research workspace:** `C:\Users\AADYA\Desktop\Privacy RAG v1.0`

---

## 0. You are continuing the Privacy RAG research project

Before making any changes, read **all three** handoff documents:

1. `docs/CLINE_HANDOFF.md` (this file)
2. `docs/GIT_IDENTITY_AUDIT.md`
3. `docs/RESEARCH_BENCHMARK_PLAN.md`

These documents preserve the conclusions, decisions, safety constraints, and the research benchmark plan from the prior investigation.

---

## 1. Repository identity (the short version)

There are **two separate Git lineages** in this project. They must not be mixed.

| | LINEAGE A | LINEAGE B (RESEARCH) |
|---|---|---|
| Folder | `C:\Users\AADYA\Desktop\Privacy RAG` | `C:\Users\AADYA\Desktop\Privacy RAG v1.0` |
| Identity | Privacy-Optimised RAG System — Basic Version (v0.1) | Privacy RAG v1.0 / V3 15-layer production system |
| HEAD | `52551f6` — "working state before Cline debugging" | `31512b0` — "feat: v1.0 release - privacy RAG with local Ollama, eval service, and streamlined UI" |
| History | `3aceb6c` → `52551f6` (2 commits) | Phase 0 → Phase 11 → v1.0 release (13 commits) |
| GitHub remote | `AadyaRajpal/Privacy-RAG-v0.1` *(currently contains Lineage B - not the v0.1 home)* | `AadyaRajpal/Privacy-RAG-v1.0` ✅ correct |
| Role | **Preserve as V0.1 archive** | **USE FOR RESEARCH AND BENCHMARKING** |

The correct research workspace is **`C:\Users\AADYA\Desktop\Privacy RAG v1.0`** and the correct GitHub repository is **`AadyaRajpal/Privacy-RAG-v1.0`**. The audit verified that Folder's HEAD `31512b0` exactly matches GitHub `Privacy-RAG-v1.0` `main`.

---

## 2. CURRENT STATUS

- **This handoff workspace is V0.1 (Lineage A)** — do not do research work here; preserve it as the v0.1 archive.
- **The research system is V1.0/V3 (Lineage B) in `C:\Users\AADYA\Desktop\Privacy RAG v1.0`.**
- **Benchmark infrastructure does not exist yet** as a complete committed runner. `tests/` are correctness tests, and the old `quick_ttft_sample.py` / `profile_throughput.py` are earlier profiling scripts — none is the final research benchmark. A new `benchmarks/` structure and `benchmarks/scripts/run_benchmark.py` runner are planned (see `docs/RESEARCH_BENCHMARK_PLAN.md`).
- **No benchmark results exist** — nothing has been measured for the paper. Do not fabricate any.
- **No labelled golden Q&A dataset is confirmed committed** to the repo — flagged as a missing prerequisite for E7/E9.
- Environment was previously observed (from the audit): Docker Desktop was stopped, backend/DB were down, and a local Ollama was up with `llama3.2:3b`, `nomic-embed-text:latest`, `qwen2.5-coder:7b`. **All of this MUST be re-verified in the V1.0 workspace** — do not rely on it as current.

---

## 3. DO NOT DO (safety critical)

- **Do NOT** force push.
- **Do NOT** overwrite `Privacy-RAG-v0.1` (GitHub or the `RAG\Privacy-RAG-v0.1` clone).
- **Do NOT** merge, reset, or rebase the V0.1 and V1.0 histories.
- **Do NOT** reset/merge/rebase the research repository without explicit approval.
- **Do NOT** rename repositories without explicit approval.
- **Do NOT** delete the V0.1 repository/folder.
- **Do NOT** assume similarly named repositories contain the same lineage (e.g. GitHub `-v0.1` currently holds V3 code).
- **Do NOT** run `git clean -fdx` in the V1.0 folder — it would delete ignored-but-valuable `.env`, `data/`, the benchmark/test corpus, and `front/node_modules`. **Ignored files are NOT disposable.**
- **Do NOT** delete `.env`, `data/`, or the corpus.
- **Do NOT** fabricate benchmark results, and **do NOT** claim the system is running or that benchmarks are complete unless verified live in that session.
- **Do NOT** commit, push, or modify application code from this handoff workspace.
- **Do NOT** run the benchmark pipeline against the V0.1 system as if it were the research system.

---

## 4. NEXT PHASE (the plan to execute in the V1.0 workspace)

Proceed in this exact order after opening `C:\Users\AADYA\Desktop\Privacy RAG v1.0`:

### PHASE 1 — Open the correct workspace
Open `C:\Users\AADYA\Desktop\Privacy RAG v1.0` as the working directory.

### PHASE 2 — Read-only Git + environment verification
Run read-only checks only. Do not mutate anything.

### PHASE 3 — Confirm the baseline
Verify all of the following and record the results:
- HEAD = `31512b0` (`git rev-parse HEAD`)
- remote = `https://github.com/AadyaRajpal/Privacy-RAG-v1.0.git` (`git remote -v`)
- working tree status (`git status --short --branch`)
- upstream tracking (`git branch -vv`, `git rev-parse --abbrev-ref @{upstream}`)
- Docker availability (`docker info` / `docker compose ps`)
- `.env` presence (do not print secret values)
- `data/corpus` presence
- Ollama availability and models (`/api/tags` on the configured Ollama)
- database availability (backend `/readyz`)

### PHASE 4 — Create a research branch
Only after verification passes, create the research/benchmark branch, e.g.:
```

research/benchmarking

```javascript

or
```

feature/research-benchmark

```javascript

**Keep `main` as the stable baseline** — do research work on the feature branch, not directly on `main`.

### PHASE 5 — Implement the benchmark infrastructure
Implement exactly what `docs/RESEARCH_BENCHMARK_PLAN.md` describes:
- `benchmarks/` structure (README, datasets, configs, scripts, results).
- `benchmarks/scripts/run_benchmark.py` runner (unique run ID, raw + aggregate outputs, never overwrite, never fabricate).
- Instrumentation adapter over the existing retrieval/embedding/generation/eval components.
- Retrieval-ablation harness (vector / BM25 / hybrid / hybrid+rerank) using the EXISTING components.
- Resource monitor, dataset pinning, run metadata, result schema writers.

### PHASE 6 — Fix application/environment blockers
Fix only the minimum necessary application/environment blockers discovered during actual execution (e.g. Docker up, DB reachable, Ollama models pulled, `.env` correct). Record every fix.

### PHASE 7 — Run the benchmarks
Run the suite and save real raw measurements (`run_meta.json`, `raw.jsonl`, `summary.json`, `summary.csv`). No fabricated numbers.

## PHASE 8 — Analyze results

Analyze results for the research paper per RQ1–RQ9 / E1–E9.

For every experiment:
- Preserve the raw measurements.
- Report sample count.
- Report p50, p95, and p99 where applicable.
- Report mean only as a supplementary statistic.
- Report min/max where useful.
- Clearly distinguish measured values from calculated values.
- Do not remove outliers silently.
- Explain any failed/skipped samples.
- Record the exact hardware, model, configuration, dataset, and concurrency used.
- Generate publication-ready CSV/JSON tables where possible.
- Do not manufacture missing measurements.

---

## PHASE 9 — Research-paper tables and figures

Create a separate research-results directory:

`docs/research_results/`

Generate tables/figures from the actual benchmark output.

Expected tables:

### Table 1 — Hardware and software environment
Include:
- CPU
- RAM
- GPU, if applicable
- OS
- Docker version
- Python version
- PostgreSQL version
- Ollama version
- generation model
- embedding model
- chunk size
- chunk overlap
- top-k
- retrieval configuration
- concurrency configuration

### Table 2 — End-to-end latency
Columns should include:

`Concurrency | Samples | p50 TTFT | p95 TTFT | p99 TTFT | p50 E2E | p95 E2E | p99 E2E`

### Table 3 — Pipeline latency breakdown
Include:

`Stage | Mean ms | p50 ms | p95 ms | p99 ms | Percentage of total`

Possible stages:
- query embedding
- vector retrieval
- BM25 retrieval
- fusion/RRF
- reranking
- prompt construction
- LLM TTFT
- generation
- total

Only include stages that are actually measurable in the implemented system.

### Table 4 — Throughput
Include:

`Concurrency | QPS | Tokens/sec | Requests completed | Error rate`

### Table 5 — Ingestion performance
Include:

`Documents | Pages | Chunks | Total time | Embedding time | Pages/min | Chunks/min`

### Table 6 — Resource utilization
Include:

`Experiment | CPU | RAM | Peak RAM | Disk usage/delta`

### Table 7 — Retrieval ablation
If the retrieval experiment is successfully implemented and has valid ground truth:

`Retrieval Mode | Recall@k | MRR | Hit Rate`

Modes:

- Vector-only
- BM25/keyword-only
- Hybrid
- Hybrid + rerank

If a mode cannot be implemented faithfully using the existing architecture, mark it as unavailable rather than inventing a result.

### Table 8 — Concurrency scaling

`Concurrency | QPS | p50 | p95 | p99 | Error rate | CPU | RAM`

### Table 9 — Privacy / tenant isolation

Record:
- same-user retrieval success
- cross-user isolation
- cross-project isolation
- citation leakage
- unauthorized document access
- failures, if any

### Table 10 — Evaluation metrics

Record the actual `/api/v1/eval/*` outputs.

If the evaluation service is mock/constant, explicitly label the results:

`LIMITATION: MOCK / NON-DISCRIMINATING EVALUATION`

Do not present constant mock values as evidence of RAG quality.

---

## PHASE 10 — Generate figures

Generate figures only from actual benchmark result files.

Potential figures:

1. **Latency vs concurrency**
   - x-axis: concurrency
   - y-axis: latency in ms
   - show p50/p95 where useful

2. **Throughput vs concurrency**
   - x-axis: concurrency
   - y-axis: queries/sec

3. **Pipeline latency breakdown**
   - stages vs milliseconds

4. **Resource utilization**
   - CPU/RAM during benchmark

5. **Ingestion throughput**
   - pages/min or chunks/min

6. **Retrieval ablation**
   - only if valid labeled ground truth exists

7. **Latency distribution**
   - histogram or percentile curve using raw samples

All figures must be generated from saved raw/aggregate benchmark data.

Do not manually type measured values into plotting code.

---

## PHASE 11 — Validate benchmark integrity

Before considering the benchmark complete, perform a separate validation pass.

Check:

### Git
- Correct repository:
  `C:\Users\AADYA\Desktop\Privacy RAG v1.0`
- Correct remote:
  `https://github.com/AadyaRajpal/Privacy-RAG-v1.0.git`
- Correct branch:
  `research/benchmarking` (or the explicitly approved branch name)
- No accidental work in V0.1 repository.
- No force push.
- No history rewriting.

### Application
- Backend health endpoint succeeds.
- Backend readiness endpoint succeeds.
- PostgreSQL is reachable.
- Ollama is reachable.
- Required models are available.
- Frontend is not required for benchmark execution unless specifically tested.
- Docker services are healthy.

### Dataset
- Dataset exists.
- Dataset hash is recorded.
- Query set is fixed.
- Corpus is not silently changed between runs.

### Benchmark
- At least one successful baseline run exists.
- Raw samples exist.
- Aggregate results exist.
- Run metadata exists.
- Results have a unique run ID.
- No benchmark result was manually fabricated.
- Failed requests are recorded.
- Errors are not silently discarded.

### Reproducibility
A second run using the same configuration should be possible from the documented commands.

---

## PHASE 12 — Git safety and commit strategy

Do NOT work directly on `main`.

The intended branch structure is:

```text
main
│
├── stable v1.0 baseline
│
└── research/benchmarking
      ├── benchmark infrastructure
      ├── benchmark configs
      ├── benchmark datasets/query definitions
      ├── instrumentation
      ├── benchmark results
      └── research analysis
