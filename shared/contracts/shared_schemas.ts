// shared/contracts/shared_schemas.ts
// OWNER: ACCT-00 (PM). DO NOT EDIT without PM approval.
// Mirrors the Pydantic schemas exactly. Used by ACCT-08 (Frontend).

export interface AuthenticatedUser {
  user_id: string;
  email: string;
  is_service_account: boolean;
}

export interface HealthResponse {
  status: "ok" | "degraded" | "down";
}

export interface ReadyResponse {
  /** Rolled-up readiness: ok = all serving, degraded = DB up but Ollama
   *  not fully ready, unhealthy = DB down (HTTP 503). */
  status: "ok" | "degraded" | "unhealthy";
  db: "ok" | "down";
  ollama: "ok" | "pending" | "down";
}

export interface IngestRequest {
  project: string;
  paths?: string[];
  force?: boolean;
}

export interface IngestResult {
  document_id: string;
  chunk_count: number;
  embedding_duration_ms: number;
  deduplicated: boolean;
}

export interface IngestBatchResponse {
  results: IngestResult[];
  total_chunks: number;
  total_duration_ms: number;
  errors: string[];
}

export interface WikiPage {
  page_id: string;
  title: string;
  content: string;
  project: string;
  source_document_id: string;
  created_at: string;
}

/** GET /api/v1/wiki?project=<ns> — the caller's wiki pages, newest first. */
export interface WikiListing {
  pages: WikiPage[];
}

export interface QueryRequest {
  query: string;
  session_id?: string;
  project?: string;
}

export interface Citation {
  chunk_id: string;
  wiki_page_id: string;
  wiki_page_title: string;
  text_snippet: string;
  relevance_score: number;
}

export interface QueryAnswerChunk {
  token?: string;
  done: boolean;
  citations: Citation[];
  eval_result?: "pass" | "warn" | "block";
  session_turn_id?: string;
}

export interface EvalScores {
  faithfulness: number;
  relevance: number;
  context_precision: number;
  hallucination_blocked: boolean;
  result: "pass" | "warn" | "block";
}

export interface EvalTrend {
  dates: string[];
  faithfulness: number[];
  relevance: number[];
  context_precision: number[];
}

export interface EvalDrilldown {
  query_id: string;
  query: string;
  answer_preview: string;
  scores: EvalScores;
  retrieved_chunks: Citation[];
  created_at: string;
}
