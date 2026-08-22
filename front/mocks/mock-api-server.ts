// frontend/mocks/mock-api-server.ts
// MSW (Mock Service Worker) handlers for REST endpoints — component tests
// and optional dev mode (VITE_ENABLE_MSW=1). Shapes follow the contracts.

import { http, HttpResponse } from 'msw';
import { setupWorker } from 'msw/browser';
import type {
  EvalDrilldown,
  EvalTrend,
  IngestBatchResponse,
  WikiPage,
} from '../../shared/contracts/shared_schemas';

const MOCK_WIKI_PAGE: WikiPage = {
  page_id: 'mock-page-001',
  title: 'Architecture Overview',
  content:
    'pgvector stores 768-dimensional nomic-embed-text embeddings and uses an ' +
    'HNSW index (m=16, ef_construction=64) for approximate nearest-neighbour search.',
  project: 'mock-project',
  source_document_id: 'mock-doc-001',
  created_at: new Date().toISOString(),
};

const MOCK_DRILLDOWN: EvalDrilldown = {
  query_id: 'mock-turn-001',
  query: 'How does vector search work?',
  answer_preview:
    'The system uses HNSW indexing in pgvector for fast approximate nearest-neighbour search.',
  scores: {
    faithfulness: 0.92,
    relevance: 0.88,
    context_precision: 0.9,
    hallucination_blocked: false,
    result: 'pass',
  },
  retrieved_chunks: [
    {
      chunk_id: 'mock-chunk-001',
      wiki_page_id: 'mock-page-001',
      wiki_page_title: 'Architecture Overview',
      text_snippet: 'HNSW index with m=16, ef_construction=64',
      relevance_score: 0.94,
    },
  ],
  created_at: new Date().toISOString(),
};

function mockTrends(): EvalTrend {
  const days = 30;
  const dates = Array.from({ length: days }, (_, i) => {
    const d = new Date(Date.now() - (days - 1 - i) * 86400000);
    return d.toISOString().slice(0, 10);
  });
  const jitter = (base: number) =>
    Array.from({ length: days }, () => Math.min(1, base + Math.random() * (1 - base)));
  return {
    dates,
    faithfulness: jitter(0.7),
    relevance: jitter(0.6),
    context_precision: jitter(0.65),
  };
}

const MOCK_INGEST_RESPONSE: IngestBatchResponse = {
  results: [
    {
      document_id: 'mock-doc-001',
      chunk_count: 12,
      embedding_duration_ms: 840,
      deduplicated: false,
    },
  ],
  total_chunks: 12,
  total_duration_ms: 1260,
  errors: [],
};

export const handlers = [
  http.get('*/api/v1/wiki/:pageId', () => HttpResponse.json(MOCK_WIKI_PAGE)),

  http.get('*/api/v1/eval/trends', () => HttpResponse.json(mockTrends())),

  http.get('*/api/v1/eval/query/:queryId', () => HttpResponse.json(MOCK_DRILLDOWN)),

  http.post('*/api/v1/ingest', () => HttpResponse.json(MOCK_INGEST_RESPONSE)),
];

export const worker = setupWorker(...handlers);
