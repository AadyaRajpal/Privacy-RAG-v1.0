# Research Benchmark Suite — Privacy RAG v1.0

> **Purpose:** Reproducible performance and quality benchmarks for the Privacy RAG v1.0 research paper.
> **System:** Privacy RAG v1.0 (V3 production architecture)
> **Hardware target:** Commodity/local hardware (no cloud dependencies beyond local Ollama)

---

## Directory Structure

```
benchmarks/
├── README.md                      ← This file
├── datasets/
│   └── manifest.json              ← Corpus & query set definitions
├── configs/
│   └── research.json              ← Experiment configurations (E1–E9)
├── scripts/
│   ├── hardware_profile.py        ← Hardware/software fingerprint capture
│   ├── corpus_prep.py             ← Corpus hashing and preparation
│   ├── retrieval_metrics.py       ← Silver-label labels + hit/recall/MRR metrics
│   └── run_benchmark.py           ← Main benchmark runner (Phase 3)
├── results/                        ← Benchmark output (git-ignored)
│   ├── <run_id>/
│   │   ├── run_metadata.json      ← Run metadata (timestamp, config, hardware)
│   │   ├── raw.jsonl              ← Per-query + per-ablation raw samples
│   │   ├── summary.json           ← Aggregate statistics + grouping buckets
│   │   └── summary.csv            ← Tabular summary for analysis
│   └── .gitkeep
└── ANALYSIS.md                    ← Research paper analysis notes
```

---

## Ground truth

`datasets/manifest.json` contains **150 authored research questions**
(15 papers × 10 questions). Every question carries:

`question_id`, `query`, `answer` (authored reference answer),
`evidence_section`, `expected_topic`, `paper`, `category`, `source_file`.

- Ground truth is **authored reference material**, written by the project
  owner against the papers. It is **not tool-verified** against the
  corpus PDFs and **not human-annotated at chunk level**.
- The runner preserves all of these fields on every result record
  (`answer` is exposed as `reference_answer`; the manifest itself is
  never modified).
- `query_sets.ablation_queries` is **EMPTY** (status `PENDING_AUTHORING`)
  and is not claimed to be populated. **E7 reuses `research_queries`**;
  no ablation queries are invented.

---

## Experiments (E1–E9) and what the runner actually measures

| ID | Description | Key Metrics | Status in `run_benchmark.py` |
|----|-------------|-------------|------------------------------|
| E1 | Single-user latency distribution | TTFT p50/p95, E2E p50/p95 | measured (HTTP pipeline) |
| E2 | Pipeline latency breakdown | Per-stage timings from the terminal SSE frame | measured when backend reports them (`n > 0`) |
| E3 | Throughput staircase | QPS, tokens/sec at concurrency 1/2/5/10 | **not yet wired** |
| E4 | Resource profiling | CPU%, RAM, disk | **not yet wired** |
| E5 | Concurrency scaling | Latency + QPS at concurrency 1/2/5/10 | **not yet wired** |
| E6 | Ingestion benchmark | chunks/min, pages/min | **not yet wired** |
| E7 | Retrieval ablation | vector vs keyword vs **hybrid (existing RRF)**, retrieval latency, silver-label hit/recall/MRR | measured (in-process) |
| E8 | Tenant isolation | Cross-user/cross-project privacy verification | **not yet wired** |
| E9 | Evaluation quality | faithfulness, relevance, context_precision, guard verdict, answer_correctness | measured (HTTP + eval drilldown) |

### E7 — retrieval ablation (in-process)

- The HTTP API has **no retrieval-mode parameter** and none is invented.
  E7 calls the **existing `RetrievalService` in-process** with
  `mode = vector | keyword | hybrid`.
- **`hybrid` IS the existing RRF fusion** (k = 60). There is no fourth
  “Hybrid+RRF” mode. **`hybrid_rerank` does not exist in V1.0** —
  requesting it raises `ValueError`, and it is never requested.
- Caveat (also recorded in `research.json`): all three modes still execute
  the same single SQL round-trip; the ablation changes **which ranking is
  used**, so per-mode latency reflects fusion/post-processing, not the
  cost of a skipped signal.
- In-process runs need DB + Ollama. Set `benchmark.user` in
  `research.json` to the **same `X-Dev-User` identity the corpus was
  ingested under** (RLS + per-user scoping means any other identity
  retrieves zero chunks).

### Retrieval metrics — silver labels, not gold labels

The metrics `answer_overlap_hit_rate_at_k`, `answer_overlap_recall_at_k`
and `answer_overlap_mrr_at_k` are:

> **Automated silver-label retrieval metrics derived from lexical overlap
> between authored reference answers and retrieved chunk content.
> They are not human-annotated gold relevance labels.**

Method (`retrieval.labeling` in `research.json`): a candidate-pool chunk
is labelled relevant when it shares with the authored reference answer
both at least `min_overlap_tokens` (default 5) content tokens and at
least `min_answer_coverage` (default 0.15) of the answer’s content
tokens. Thresholds are recorded in every result record.

Rules the runner enforces:

- If **no positive silver label** exists for a query, all three metrics
  are **`null`** with `labels_available = false`. Unavailable metrics are
  **never converted to zero**.
- Recall is **pool-relative** (union of the three modes’ candidate
  pools), not corpus-relative.
- `evidence_section` is **not** used as chunk-level ground truth: chunks
  persist **no PDF page/section metadata**, so it cannot be resolved to
  chunk labels.
- A failed retrieval records an `error` and `null` metrics — never a 0.0.

### Answer-quality metrics (E9)

- `faithfulness`, `relevance`, `context_precision` come from the
  **existing EvalService** and are read back per scored turn via the
  existing `GET /api/v1/eval/query/{turn_id}` endpoint (`null` if the
  backend has no scored record).
- `eval_result` / `hallucination_blocked` are the **real guard verdicts**
  from the terminal SSE frame / drilldown. The **hallucination guard is
  ENABLED**: an explicit judge `hallucination: true` flag blocks the
  answer (`result = block`); the lexical fallback can only warn/pass and
  never blocks.
- `answer_correctness` compares the generated answer with the authored
  reference answer using the **existing local LLM judge**
  (`app.llm_router`, temperature 0.0, judge model recorded in
  `models.judge`) **after** latency measurement, so judging never alters
  the measured retrieval/latency workload. If the router/judge is
  unavailable the field is `null` with an `unavailable:*` reason — it is
  **never replaced by an invented lexical score**.

### Metrics that CANNOT currently be computed

- **Chunk/page-level precision-recall from `evidence_section`** — chunks
  carry no page/section metadata.
- **Human gold-standard Recall@K / MRR / Hit Rate** — no annotated chunk
  relevance exists; only the silver-label proxies above are reported,
  and they are named `answer_overlap_*` everywhere.
- **`hybrid_rerank` results** — no reranker exists in V1.0.
- **E3/E4/E5/E6/E8 aggregates** — not yet wired into the runner.

---

## Usage

### Prerequisites

1. Docker Desktop running with `docker compose up -d`
2. Ollama with models: `llama3.2:3b`, `nomic-embed-text`
3. Corpus ingested under the identity in `benchmark.user`
   (`research.json`)
4. Hardware profile captured: `python benchmarks/scripts/hardware_profile.py`

### Full run (from the repository root)

```bash
python benchmarks/scripts/run_benchmark.py --config benchmarks/configs/research.json
```

### Partial runs

```bash
# Validate setup without sending any queries
python benchmarks/scripts/run_benchmark.py --dry-run

# HTTP pipeline only (E1/E2/E9 inputs)
python benchmarks/scripts/run_benchmark.py --experiment query_pipeline

# E7 retrieval ablation only (in-process, needs DB + Ollama)
python benchmarks/scripts/run_benchmark.py --experiment E7

# Smoke test on the first 10 questions
python benchmarks/scripts/run_benchmark.py --limit 10
```

### Inspect Results

```bash
# List all runs
ls benchmarks/results/

# View a specific run
cat benchmarks/results/<run_id>/summary.json
```

`summary.json` contains `groups` keyed by `experiment`, `paper`,
`category` and `retrieval_mode`; `summary.csv` carries one row per
query/mode with retrieval and QA metrics where actually measured.

---

## Known Limitations

- **Hallucination guard is ENABLED** (`back/app/eval/metrics.py`:
  `decide_result` blocks only on an explicit judge hallucination flag).
  Results can be `pass`, `warn` or `block`; the lexical fallback never
  blocks.
- **Ground truth is authored, not tool-verified**: 150 authored question/
  answer pairs with authored `evidence_section` prose — not chunk- or
  page-annotated.
- **Retrieval metrics are silver-label proxies** (`answer_overlap_*`) —
  see above. They must not be reported as gold-standard Recall@K/MRR.
- **`answer_correctness` depends on the local judge**; unavailable judge
  yields `null`, so per-run coverage varies and must be reported with
  each result.
- **E3/E4/E5/E6/E8 are not automated** by the runner yet.
- **Local Ollama CPU inference** is slow; TTFT p95 on CPU may exceed the
  1.5s SLO.

---

## Safety Rules

- Do NOT run benchmarks on `main` — use `research/benchmarking` branch
- Do NOT commit results — they are git-ignored
- Do NOT fabricate missing measurements — record what actually failed
- Do NOT modify the manifest QA data, the DB schema, the ingestion/
  parser fixes or the hallucination-guard implementation
- Do NOT describe `answer_overlap_*` values as gold-standard metrics

---

## References

- Research plan: `docs/RESEARCH_BENCHMARK_PLAN.md`
- Handoff docs: `docs/CLINE_HANDOFF.md`, `docs/GIT_IDENITY_AUDIT.md`
- System docs: `back/app/query/retriever.py`, `back/app/eval/`,
  `back/app/ingestion/pipeline.py`