# Privacy RAG v1.0

A privacy-optimised Retrieval-Augmented Generation (RAG) system that keeps all data local. Query your documents with natural language — no data leaves your machine.

## Features

- **Local-first LLM** — Uses Ollama (llama3.2:3b) running on your machine
- **Privacy guarantees** — Zero external HTTP calls, all processing stays local
- **Document ingestion** — Upload PDFs, Markdown, text files, and more
- **Semantic search** — pgvector-powered hybrid retrieval (BM25 + cosine similarity)
- **Streaming responses** — Real-time token streaming via Server-Sent Events
- **Quality gate** — LLM-as-judge eval service for faithfulness checking
- **Multi-project isolation** — Documents scoped per project with tenant separation
- **Operator CLI** — `llm-wiki ingest` command for batch document uploads

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | FastAPI (Python 3.11) |
| Frontend | React 18 + TypeScript + Vite |
| Database | PostgreSQL 16 + pgvector |
| LLM | Ollama (llama3.2:3b, nomic-embed-text) |
| Cache | Redis 7 |
| Proxy | nginx |
| Monitoring | Prometheus + Grafana |
| Containerisation | Docker Compose |

## Quick Start

### Prerequisites

- Docker Desktop
- Ollama running locally on port 11434
- Required Ollama models:
  ```bash
  ollama pull llama3.2:3b
  ollama pull nomic-embed-text
  ```

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/AadyaRajpal/Privacy-RAG-v0.1.git
   cd "Privacy RAG v1.0"
   ```

2. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env if needed (defaults work for local dev)
   ```

3. **Start the stack**
   ```bash
   docker compose up -d
   ```

4. **Access the services**
   - Frontend: http://localhost:3000
   - Backend API: http://localhost:8000
   - Grafana: http://localhost:3001 (admin/changeme-grafana-admin)
   - Prometheus: http://localhost:9090

### First Query

1. Open http://localhost:3000
2. Create a project (e.g., "test")
3. Upload documents via the Documents page
4. Go to Chat and ask questions about your documents

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Frontend  │────▶│   Backend   │────▶│  PostgreSQL │
│  (React)    │     │  (FastAPI)  │     │  + pgvector │
│  :3000      │     │  :8000      │     │  :5432      │
└─────────────┘     └──────┬──────┘     └─────────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │   Ollama    │
                    │  (Local)    │
                    │  :11434     │
                    └─────────────┘
```

### V3 Layer Compliance

| Layer | Component | Status |
|-------|-----------|--------|
| L1 | Tenant boundary | ✅ |
| L2 | Auth (CF Access / dev bypass) | ✅ |
| L3 | RBAC | ✅ |
| L4 | Ingestion pipeline | ✅ |
| L5 | Embedding (local Ollama) | ✅ |
| L6 | LLM Router (policy-based) | ✅ |
| L7 | Generation (streaming) | ✅ |
| L8 | Retrieval (hybrid BM25+vector) | ✅ |
| L9 | Query agent (LangGraph) | ✅ |
| L10 | Persistence (SQLAlchemy) | ✅ |
| L11 | Wiki catalog | ✅ |
| L12 | Eval service (LLM judge) | ✅ |
| L13 | Observability (Prometheus) | ✅ |
| L14 | Rate limiting | ✅ |
| L15 | Audit logging | ✅ |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/ingest` | Upload documents (multipart or JSON) |
| POST | `/api/v1/query` | Ask a question (SSE stream) |
| GET | `/api/v1/wiki/{page_id}` | Get wiki page |
| GET | `/api/v1/wiki/index` | Wiki catalogue |
| GET | `/healthz` | Health check |
| GET | `/metrics` | Prometheus metrics |

## CLI Usage

```bash
# Ingest documents via CLI
pip install -r back/requirements.txt
python -m app.cli.ingest test ./data/corpus/test --base-url http://localhost:8000
```

## Configuration

Key environment variables (`.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Ollama endpoint |
| `OLLAMA_GEN_MODEL` | `llama3.2:3b` | Generation model |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `AUTH_ENABLED` | `false` | Enable Cloudflare Access auth |
| `ENVIRONMENT` | `development` | `development` or `production` |

## Development

### Run tests

```bash
# Backend tests
docker compose exec backend pytest

# Frontend tests
docker compose exec frontend npm test
```

### View logs

```bash
docker compose logs -f backend
docker compose logs -f frontend
```

### Rebuild after changes

```bash
docker compose build --no-cache backend
docker compose build --no-cache frontend
docker compose up -d
```

## Project Structure

```
Privacy RAG v1.0/
├── back/                 # FastAPI backend
│   ├── app/
│   │   ├── api/         # Route handlers
│   │   ├── auth/        # Authentication
│   │   ├── core/        # Config, dependencies
│   │   ├── database/    # SQLAlchemy models, repository
│   │   ├── eval/        # LLM judge, metrics
│   │   ├── ingestion/   # Document pipeline
│   │   ├── llm_router/  # Policy-based model selection
│   │   └── query/       # LangGraph agent
│   └── tests/
├── front/               # React frontend
│   ├── src/
│   │   ├── chat/        # Chat UI components
│   │   ├── dashboard/   # Analytics dashboard
│   │   ├── documents/   # Document upload
│   │   └── lib/         # API client, auth
│   └── tests/
├── infra/               # Docker, nginx, scripts
├── shared/              # Shared TypeScript contracts
└── docker-compose.yml
```

## Future Developments

The following features are planned for future releases:

### 1. Wiki UI
Expose the auto-generated wiki pages in the frontend. The backend already extracts structured knowledge from documents and stores them as wiki pages — the UI needs to be built to browse and search these pages.

### 2. Query History
Show past conversations and enable resuming previous sessions. The `session_turns` table already stores query/answer pairs — the frontend needs a history panel and session management.

### 3. Admin Dashboard
Enhanced admin interface showing:
- Activity logs and audit trails
- Usage statistics (queries per user, token consumption)
- System health monitoring
- Document ingestion metrics

### 4. Document Management
Full document lifecycle management:
- List all ingested documents per project
- View document metadata (chunk count, embeddings, wiki pages)
- Delete/re-ingest documents
- Version tracking for document updates

### 5. Cloud Deployment
While the system is designed for local-first privacy, future work may include:
- Optional cloud deployment for team collaboration
- Hybrid mode (local embedding, cloud generation)
- Multi-tenant SaaS offering

## Privacy Contract

This system makes **zero external HTTP calls** by default:
- All embeddings run on local Ollama
- All generation runs on local Ollama
- No telemetry, no analytics, no cloud APIs
- Your documents never leave your machine

## License

MIT License — see LICENSE file for details.

## Contributing

This is a production-ready reference implementation. For issues or questions, please open a GitHub issue.

## Acknowledgments

Built with:
- [FastAPI](https://fastapi.tiangolo.com/)
- [React](https://react.dev/)
- [Ollama](https://ollama.com/)
- [PostgreSQL](https://www.postgresql.org/) + [pgvector](https://github.com/pgvector/pgvector)
- [LangGraph](https://langchain-ai.github.io/langgraph/)
