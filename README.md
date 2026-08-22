# Privacy RAG v1.0 — V3 Production Architecture

Privacy-optimised Retrieval-Augmented Generation system implementing the
**V3 15-layer production architecture**.

## Architecture Layers

| Layer | Component | Location |
|-------|-----------|----------|
| L1 | React/Vite/TS frontend + CLI | `front/`, `back/app/cli/` |
| L2 | Cloudflare Pages CDN | `infra/cloudflare/` |
| L3 | GitHub Actions CI/CD | `.github/workflows/` |
| L4 | Cloudflare Access (SSO/JWT) | `back/app/auth/` |
| L5 | Fly.io backend deployment | `infra/fly/` |
| L6 | LLM Router (YAML policy, fallback chain) | `back/app/llm_router/` |
| L7 | LangGraph agent workflows | `back/app/agents/` |
| L8 | Ingestion pipeline | `back/app/agents/ingestion/` |
| L9 | Query pipeline | `back/app/agents/query/` |
| L10 | PostgreSQL + pgvector | `infra/postgres/` |
| L11 | Wiki file store (namespaces) | `back/app/database/` |
| L12 | Eval & quality gate | `back/app/eval/` |
| L13 | Activity tracking & chargeback | `back/app/middleware/` |
| L14 | Prometheus + Grafana monitoring | `infra/prometheus/`, `infra/grafana/` |
| L15 | Monorepo layout (`/front`, `/back`) | repo root |

## Repository Layout

```
├── .github/workflows/   # CI/CD pipelines
├── front/               # React/Vite/TypeScript frontend
├── back/                # FastAPI backend
│   ├── app/
│   │   ├── api/         # Route handlers
│   │   ├── auth/        # Cloudflare Access JWT validation
│   │   ├── core/        # Config, DB, logging, exceptions
│   │   ├── database/    # Repository, models
│   │   ├── llm_router/  # Policy-based LLM routing
│   │   ├── agents/      # LangGraph agents (ingestion/query/lint)
│   │   ├── eval/        # Eval & quality gate
│   │   ├── middleware/  # Activity tracking
│   │   ├── ingestion/   # Parsers, chunking
│   │   └── cli/         # llm-wiki CLI
│   └── tests/
├── infra/               # Docker, Fly.io, Prometheus, Grafana, Cloudflare
├── shared/contracts/    # Shared API/type contracts
├── llm_router_policy.yaml
└── docker-compose.yml
```

## Quickstart (local dev)

```bash
cp .env.example .env   # set POSTGRES_PASSWORD
docker compose up -d --build
```

- Frontend: http://localhost:3000
- Backend:  http://localhost:8000 (`/healthz`, `/readyz`, `/docs` in dev)
- Grafana:  http://localhost:3001
- Prometheus: http://localhost:9090

## Status

V3 migration in progress — see phase commits for layer-by-layer rollout.
