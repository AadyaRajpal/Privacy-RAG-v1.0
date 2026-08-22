// frontend/src/lib/api-client.ts
// Typed fetch wrapper for every REST endpoint in the Part-A contract registry.
// All responses are validated against the shared contract types; no business
// logic lives here. 401 from any endpoint triggers the CF Access login
// redirect (VS-6b behaviour).

import type {
  EvalDrilldown,
  EvalTrend,
  IngestBatchResponse,
  WikiPage,
} from '@shared/contracts/shared_schemas';
import { buildAuthHeaders, redirectToCfLogin } from './auth';

// Same-origin by default: nginx (prod) and the vite dev proxy both forward
// /api to the FastAPI backend, so the bundle works on any host/port without
// a baked-in origin. Set VITE_API_URL only to talk to a remote backend
// directly (e.g. https://<your-app>.fly.dev).
export const API_BASE_URL: string = import.meta.env.VITE_API_URL ?? '';

export class AuthError extends Error {
  constructor(message = 'Session expired. Please sign in again.') {
    super(message);
    this.name = 'AuthError';
  }
}

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly status: number,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const isMultipart = init.body instanceof FormData;
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      // Multipart bodies must let the browser set Content-Type (boundary);
      // every other payload is JSON.
      ...(isMultipart ? {} : { 'Content-Type': 'application/json' }),
      ...buildAuthHeaders(),
      ...(init.headers ?? {}),
    },
  });

  if (response.status === 401) {
    redirectToCfLogin();
    throw new AuthError();
  }
  if (!response.ok) {
    throw new ApiError(`Request failed: ${response.status}`, response.status);
  }
  return (await response.json()) as T;
}

// ── Wiki ─────────────────────────────────────────────────────────────────────

/** GET /api/v1/wiki/{page_id} — full wiki page behind a citation bubble. */
export function getWikiPage(pageId: string): Promise<WikiPage> {
  return request<WikiPage>(`/api/v1/wiki/${encodeURIComponent(pageId)}`);
}

// ── Ingestion ────────────────────────────────────────────────────────────────

/** POST /api/v1/ingest — upload document bytes into one project namespace.
 *  Files travel as multipart/form-data; the backend persists them under the
 *  project corpus directory before running the ingestion pipeline. */
export function postIngest(params: {
  project: string;
  files: File[];
  force: boolean;
}): Promise<IngestBatchResponse> {
  const form = new FormData();
  form.append('project', params.project);
  form.append('force', String(params.force));
  for (const file of params.files) {
    form.append('files', file, file.name);
  }
  return request<IngestBatchResponse>('/api/v1/ingest', {
    method: 'POST',
    body: form,
  });
}

// ── Sessions ─────────────────────────────────────────────────────────────────

/** GET /api/v1/sessions/{session_id} — session metadata + turn history. */
export function getSession(sessionId: string): Promise<{
  session: Record<string, unknown>;
  turns: Record<string, unknown>[];
}> {
  return request(`/api/v1/sessions/${encodeURIComponent(sessionId)}`);
}

// ── Evaluation ───────────────────────────────────────────────────────────────

/** GET /api/v1/eval/trends — 30-day daily mean eval scores for this user. */
export function getEvalTrends(): Promise<EvalTrend> {
  return request<EvalTrend>('/api/v1/eval/trends');
}

/** GET /api/v1/eval/query/{query_id} — per-query eval drilldown. */
export function getEvalDrilldown(queryId: string): Promise<EvalDrilldown> {
  return request<EvalDrilldown>(`/api/v1/eval/query/${encodeURIComponent(queryId)}`);
}
