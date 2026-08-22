// frontend/mocks/mock-sse-server.ts
// Day-1 dev mock (VS-6a). Run: npm run mock-sse-server
// Emits the exact Part-F QueryAnswerChunk SSE protocol on :3001 so the UI
// works identically here and against the real backend.
// Scenario selection: ?scenario=pass|block|warn|error|slow, or a scenario
// keyword contained in the query text.

import { createServer, type IncomingMessage, type ServerResponse } from 'http';
import type { Citation, QueryAnswerChunk } from '../../shared/contracts/shared_schemas';

const PORT = 3001;

const MOCK_TOKENS = [
  'The', ' system', ' uses', ' HNSW', ' indexing', ' in', ' pgvector',
  ' for', ' fast', ' approximate', ' nearest-neighbour', ' search.',
];

const MOCK_CITATION: Citation = {
  chunk_id: 'mock-chunk-001',
  wiki_page_id: 'mock-page-001',
  wiki_page_title: 'Architecture Overview',
  text_snippet: 'HNSW index with m=16, ef_construction=64',
  relevance_score: 0.94,
};

type Scenario = 'pass' | 'block' | 'warn' | 'error' | 'slow';
const SCENARIOS: Scenario[] = ['pass', 'block', 'warn', 'error', 'slow'];

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

const CORS_HEADERS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'Content-Type, CF-Access-JWT-Assertion',
  'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
};

function sendEvent(res: ServerResponse, payload: QueryAnswerChunk | { error: string; done: boolean; citations: Citation[] }) {
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}

async function streamQuery(req: IncomingMessage, res: ServerResponse) {
  let body = '';
  req.on('data', (d) => (body += d));
  await new Promise<void>((resolve) => req.on('end', resolve));

  const url = new URL(req.url ?? '/', `http://localhost:${PORT}`);
  const requested = url.searchParams.get('scenario') ?? '';
  let query = '';
  try {
    query = (JSON.parse(body || '{}') as { query?: string }).query ?? '';
  } catch {
    query = '';
  }
  const scenario: Scenario =
    SCENARIOS.find((s) => s === requested) ??
    SCENARIOS.find((s) => s !== 'pass' && query.toLowerCase().includes(s)) ??
    'pass';

  res.writeHead(200, {
    'Content-Type': 'text/event-stream',
    'Cache-Control': 'no-cache',
    Connection: 'keep-alive',
    ...CORS_HEADERS,
  });

  // Keepalive heartbeat as an SSE comment — never parsed as data.
  const heartbeat = setInterval(() => res.write(': keepalive\n\n'), 15000);
  req.on('close', () => clearInterval(heartbeat));

  if (scenario === 'block') {
    await sleep(500);
    sendEvent(res, {
      token: undefined,
      done: true,
      citations: [],
      eval_result: 'block',
      session_turn_id: 'mock-turn-block',
    });
    clearInterval(heartbeat);
    res.end();
    return;
  }

  if (scenario === 'error') {
    await sleep(200);
    sendEvent(res, { error: 'Ollama timeout', done: true, citations: [] });
    clearInterval(heartbeat);
    res.end();
    return;
  }

  for (const token of MOCK_TOKENS) {
    await sleep(scenario === 'slow' ? 300 : 80);
    sendEvent(res, { token, done: false, citations: [], eval_result: undefined });
  }

  await sleep(100);
  sendEvent(res, {
    token: undefined,
    done: true,
    citations: [MOCK_CITATION],
    eval_result: scenario === 'warn' ? 'warn' : 'pass',
    session_turn_id: 'mock-turn-001',
  });
  clearInterval(heartbeat);
  res.end();
}

function jsonResponse(res: ServerResponse, status: number, body: unknown) {
  res.writeHead(status, { 'Content-Type': 'application/json', ...CORS_HEADERS });
  res.end(JSON.stringify(body));
}

function mockTrends() {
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

const server = createServer((req, res) => {
  if (req.method === 'OPTIONS') {
    res.writeHead(204, CORS_HEADERS);
    res.end();
    return;
  }

  const path = (req.url ?? '/').split('?')[0];

  if (path === '/api/v1/query') {
    void streamQuery(req, res);
  } else if (path.startsWith('/api/v1/wiki/')) {
    jsonResponse(res, 200, {
      page_id: 'mock-page-001',
      title: 'Architecture Overview',
      content:
        'pgvector stores 768-dimensional nomic-embed-text embeddings and uses an ' +
        'HNSW index (m=16, ef_construction=64) for approximate nearest-neighbour ' +
        'search. Hybrid retrieval combines vector cosine similarity with BM25 ' +
        'full-text scores.',
      project: 'mock-project',
      source_document_id: 'mock-doc-001',
      created_at: new Date().toISOString(),
    });
  } else if (path === '/api/v1/eval/trends') {
    jsonResponse(res, 200, mockTrends());
  } else if (path.startsWith('/api/v1/eval/query/')) {
    jsonResponse(res, 200, {
      query_id: 'mock-turn-001',
      query: 'How does vector search work?',
      answer_preview: 'The system uses HNSW indexing in pgvector for fast approximate nearest-neighbour search.',
      scores: {
        faithfulness: 0.92,
        relevance: 0.88,
        context_precision: 0.9,
        hallucination_blocked: false,
        result: 'pass',
      },
      retrieved_chunks: [MOCK_CITATION],
      created_at: new Date().toISOString(),
    });
  } else if (path === '/api/v1/ingest' && req.method === 'POST') {
    jsonResponse(res, 200, {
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
    });
  } else {
    jsonResponse(res, 404, { detail: 'Not found' });
  }
});

server.listen(PORT, () => {
  console.log(`Mock SSE server running on http://localhost:${PORT}`);
});
