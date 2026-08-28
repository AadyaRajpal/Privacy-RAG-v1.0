 Git Identity Audit — Privacy RAG Project

> **Status:** Read-only investigation — completed 2026-08-28.
> **Scope:** Records the two-lineage identity audit, the folder/repository topology, and the safe recovery rules for the Privacy RAG research project.
> **No Git mutation was performed during this audit.** This file is documentation only.

---

## 1. Executive summary

The Privacy RAG project exists as **two separate Git lineages** that share a common project name but contain different code bases:

- **Lineage A** — the *basic v0.1* system.
- **Lineage B** — the *V3 / v1.0 production system* (the research system).

The GitHub remotes of the two lineages are **self-consistent within each lineage**, but the GitHub repository **name, description, and current `main` content** do not align with what their names suggest. Specifically:

- `AadyaRajpal/Privacy-RAG-v0.1` (GitHub) currently contains **Lineage B** content at the **Phase 11** commit (`7bb543a`), **not** the basic v0.1 code.
- `AadyaRajpal/Privacy-RAG-v1.0` (GitHub) contains **Lineage B** content at the **v1.0 release** commit (`31512b0`).
- The local folder `C:\Users\AADYA\Desktop\Privacy RAG` (used to create this document) is **Lineage A** (basic v0.1), but its `origin` points to `Privacy-RAG-v0.1.git`, which now holds Lineage B — the historical mapping is stale.

**The repo that must be used for all future research and benchmarking is Lineage B in `C:\Users\AADYA\Desktop\Privacy RAG v1.0`, tracked to GitHub `AadyaRajpal/Privacy-RAG-v1.0`.**

---

## 2. The two lineages

### Lineage A — Privacy-Optimised RAG System, basic v0.1

| Attribute | Value |
|---|---|
| Local folder | `C:\Users\AADYA\Desktop\Privacy RAG` |
| README identity | "Privacy-Optimised RAG System — Basic Version (v0.1)" |
| HEAD | `52551f611f66b66f5bf56c7e8b29ce3a40109bd6` — "working state before Cline debugging" |
| History | `3aceb6c` (initial commit) → `52551f6` (2 commits total) |
| Branch | `main` |
| Remote (configured) | `origin` → `https://github.com/AadyaRajpal/Privacy-RAG-v0.1.git` |
| Code layout | `backend/`, `frontend/`, `infra/`, `shared/`, `data/`, `Phase 1/`, `Phase 2 — Planning & Account Prompts/`, `Phase 3 — …/`, `Skills/` |
| Backend app | `backend/app` → `api, auth, core, database, ingestion, query` |
| Evaluation | `MockEvalService` — **constant** scores (0.85/0.82/0.78, `pass`) |
| Docker Compose | `db, ollama, db-migrate, backend, frontend` — **no Prometheus / Grafana** |
| Role | **Preserve as V0.1 archive** — **do NOT use as the research repository** |

### Lineage B — Privacy RAG v1.0 / V3 production system (the research system)

| Attribute | Value |
|---|---|
| Local folder | `C:\Users\AADYA\Desktop\Privacy RAG v1.0` |
| README identity | "Privacy RAG v1.0" (and "Privacy RAG v1.0 — V3 Production Architecture" in one clone) |
| HEAD | `31512b06d3bf8185ecfb3890222b521b24b15a42` — "feat: v1.0 release - privacy RAG with local Ollama, eval service, and streamlined UI" |
| History | **13 commits** — `d61f3564` (Phase 0) → … → `7bb543a` (Phase 11) → `31512b0` (v1.0 release) |
| Branch | `main` |
| Remote (configured) | `origin` → `https://github.com/AadyaRajpal/Privacy-RAG-v1.0.git` |
| Code layout | `back/`, `front/`, `infra/`, `shared/`, `.github/`, `data/` |
| Backend app | `back/app` → `agents, api, auth, cli, core, database, eval, ingestion, llm_router, middleware, query, wiki` |
| Evaluation | Real LLM-judge eval service under `back/app/eval/` (`service.py`, `judge.py`, `metrics.py`) |
---

## 3. Folder / repository inventory (read-only investigation)

| Folder | Git repo? | Lineage | Branch | HEAD | Remote | GitHub match |
|---|---|---|---|---|---|---|
| `C:\Users\AADYA\Desktop\Privacy RAG` | Yes | A (v0.1) | `main` | `52551f6` | `Privacy-RAG-v0.1.git` | GitHub `-v0.1` does **not** contain this history (see §5) |
| `C:\Users\AADYA\Desktop\Privacy RAG v1.0` | Yes | B | `main` | `31512b0` | `Privacy-RAG-v1.0.git` | ✅ Matches GitHub `-v1.0` `main` (same SHA and tree) |
| `C:\Users\AADYA\Desktop\RAG\Privacy-RAG-v0.1` | Yes | B | `main` | `7bb543a` (Phase 11) | `Privacy-RAG-v0.1.git` | ✅ In sync with GitHub `-v0.1` |
| `C:\Users\AADYA\Desktop\RAG\Privacy-RAG-v1.0` | Yes | B | `main` | `31512b0` | `Privacy-RAG-v1.0.git` | ✅ In sync with GitHub `-v1.0` |
| `C:\Users\AADYA\Desktop\P-RAG` | Yes | — (empty) | `main` (no commits) | — | none | — |
| `C:\Users\AADYA\Desktop\Privacy RAG System` | **No** | — | — | — | — | Not a Git repo |

### GitHub repositories

| GitHub repository | Contains | Default branch | HEAD |
|---|---|---|---|
| `AadyaRajpal/Privacy-RAG-v0.1` | Lineage B — **Phase 11** (not basic v0.1) | `main` | `7bb543a` |
| `AadyaRajpal/Privacy-RAG-v1.0` | Lineage B — **v1.0 release** | `main` | `31512b0` |

---

## 4. Why the repositories were considered mixed up

The following observations, all from the read-only audit, explain the confusion:

1. **Stale tracking ref:** In the Lineage-A folder, `origin/main` (local tracking ref) was last set by a `push` of commit `3aceb6c` on **2026-08-22 11:19:48 UTC** (recorded in the reflog), while the actual GitHub `-v0.1` `main` is now `7bb543a` (Lineage B). `git fetch --dry-run` reports `3aceb6c...7bb543a main -> origin/main (forced update)`.
2. **GitHub repo name/description mismatch:** `Privacy-RAG-v0.1` has the **name** "v0.1" but its GitHub **description** reads "Privacy-first, self-hosted RAG system **v1.0**" and its README is titled "Privacy RAG v1.0 — V3 Production Architecture".
3. **Unreachable cross-lineage objects:** The Lineage-A `.git` object store contains the **entire unreachable Lineage-B history** (`d61f3564`, `0849d2c`, `7bb543a`, `724906ca`, `093b44cb`, `38ff0e12`, etc. — visible via `git fsck --no-reflogs --unreachable`), and the Lineage-B folder `Privacy RAG v1.0` contains an unreachable Lineage-A commit (`3aceb6c`). This proves the two histories physically coexisted inside the same repo database at different times (via fetch/`FETCH_HEAD`), even though no ref currently points across lineages.
4. **Results of the mix-up:** a `git pull`/`git push` issued from the wrong folder could fold one lineage into another or overwrite GitHub history. None of these actions were performed.

**The folders are not corrupt.** Each is internally a valid, self-consistent Git repository; the issue is **remote/history mapping**, not repository corruption.
| Docker Compose | `db, ollama, db-migrate, backend, frontend, prometheus, grafana` |
| Role | **USE THIS as the research repository** |
---

## 5. Key verification results (read-only)

- `git ls-remote https://github.com/AadyaRajpal/Privacy-RAG-v1.0.git refs/heads/main` → `31512b06d3bf8185ecfb3890222b521b24b15a42` — exactly the HEAD of `C:\Users\AADYA\Desktop\Privacy RAG v1.0`.
- `git rev-parse HEAD^{tree}` of `C:\Users\AADYA\Desktop\Privacy RAG v1.0` and `C:\Users\AADYA\Desktop\RAG\Privacy-RAG-v1.0` → both `f2a12bf7ec9cc256f1a386a0661c61aa7c47dc0d` (identical committed trees).
- `C:\Users\AADYA\Desktop\RAG\Privacy-RAG-v0.1` and `C:\Users\AADYA\Desktop\RAG\Privacy-RAG-v1.0` both show `## main...origin/main` (fully in sync with their remotes).
- Code identity check for the V1.0/V3 system was confirmed via actual code (not folder names): complete `back/app` with `agents, llm_router, eval, middleware, wiki, cli`; hybrid retrieval with **RRF** (`RRF_K = 60`); real eval; Prometheus/Grafana services; `.github/workflows/ci.yml`.
- Recent-debugging fingerprints identify `C:\Users\AADYA\Desktop\Privacy RAG v1.0` as the actively used research workspace: benchmark/test corpus under `data/corpus` (`e2e-*`, `perf/seed.txt`, novel PDFs), `.env` with V3 keys (incl. `GRAFANA_ADMIN_PASSWORD`), installed `front/node_modules`, reflog resets, and a stray 0-byte `back/app/ingestion/pipeline.py ` (trailing-space filename) artifact.

---

## 6. Correct research repository

```
THE RESEARCH REPOSITORY IS:
C:\Users\AADYA\Desktop\Privacy RAG v1.0

THE RESEARCH GITHUB REMOTE IS:
https://github.com/AadyaRajpal/Privacy-RAG-v1.0.git
```

Why:
1. It is the complete current V1.0/V3 system (13 commits, full 15-layer architecture).
2. It is the system that was recently being debugged (benchmark corpus, `.env`, node_modules, live artifacts).
3. Its committed content exactly matches GitHub `Privacy-RAG-v1.0` `main` (same HEAD SHA and tree).
4. It has a working `.env` and a seeded performance corpus.
---

## 7. Preservation recommendations

Preserve **all** of the following before any future repair/mutation (copy; never delete):

1. `C:\Users\AADYA\Desktop\Privacy RAG` (incl. `.git`) → V0.1 basic archive (unique Lineage-A history + e2e artifacts).
2. `C:\Users\AADYA\Desktop\Privacy RAG v1.0` (incl. `.git`, `.env`, `data/`, `front/node_modules`) → the chosen research repo. Back up `.env` and `data/corpus` separately (they are git-ignored).
3. `C:\Users\AADYA\Desktop\RAG\Privacy-RAG-v0.1` → clean reference clone of `-v0.1`.
4. `C:\Users\AADYA\Desktop\RAG\Privacy-RAG-v1.0` → clean in-sync reference clone of `-v1.0` (verification baseline).
5. GitHub `AadyaRajpal/Privacy-RAG-v0.1` and `AadyaRajpal/Privacy-RAG-v1.0` — take read-only mirrors (`git clone --mirror`) before any future writes.
6. `C:\Users\AADYA\Desktop\P-RAG` (empty repo) and `C:\Users\AADYA\Desktop\Privacy RAG System` (not a repo) — leave untouched.

---

## 8. Git safety rules (CRITICAL — always apply)

For all research work:

- **Correct local repository:** `C:\Users\AADYA\Desktop\Privacy RAG v1.0`
- **Correct remote:** `https://github.com/AadyaRajpal/Privacy-RAG-v1.0.git`

**DO NOT:**
- Force push.
- Overwrite `Privacy-RAG-v0.1` (GitHub or the `RAG\Privacy-RAG-v0.1` clone).
- Merge the V0.1 and V1.0 histories.
- Rename repositories without explicit approval.
- `reset`/`merge`/`rebase` the research repository without explicit approval.
- Delete the V0.1 repository.
- Assume similarly named repositories contain the same lineage.
- Run `git clean -fdx` (would delete ignored-but-valuable `.env`, `data/`, corpus, `node_modules`).
- Treat ignored files as disposable.

**Before any Git mutation:**
1. Inspect the current branch.
2. Inspect HEAD.
3. Inspect the remote.
4. Inspect status.
5. Inspect upstream.
6. Compare local HEAD with `origin/main`.
7. Show the proposed mutation.
8. Ask for approval before destructive operations.

**Branching policy:** research development should happen on a dedicated feature/research branch (e.g. `research/benchmarking` or `feature/research-benchmark`), **not directly on `main`**. `main` stays the stable baseline.

---

## 9. Appended: this handoff document

This `docs/GIT_IDENTITY_AUDIT.md`, together with `docs/RESEARCH_BENCHMARK_PLAN.md` and `docs/CLINE_HANDOFF.md`, was created in the Lineage-A workspace `C:\Users\AADYA\Desktop\Privacy RAG` as a permanent, self-contained record so the research work can continue safely from the V1.0 workspace. See `docs/CLINE_HANDOFF.md` for the next-phase instructions.