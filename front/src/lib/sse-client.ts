// frontend/src/lib/sse-client.ts
// Typed SSE stream consumer for POST /api/v1/query (Part-F protocol).
// Works identically against the mock SSE server and the real backend —
// the QueryAnswerChunk contract is the guarantee.

import type {
  QueryAnswerChunk,
  QueryRequest,
} from '@shared/contracts/shared_schemas';
import { API_BASE_URL } from './api-client';
import { buildAuthHeaders } from './auth';

export class AuthError extends Error {
  constructor(message = 'Session expired. Please refresh.') {
    super(message);
    this.name = 'AuthError';
  }
}

export class StreamError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'StreamError';
  }
}

/** QueryAnswerChunk plus the out-of-band `error` field the backend emits in
 * its terminal failure frame (Part F). */
export type StreamEvent = QueryAnswerChunk & { error?: string };

/**
 * Async generator streaming QueryAnswerChunk events from the server.
 * Caller: `for await (const chunk of streamQuery(request, { signal }))`.
 *
 * Handles: SSE comment keepalives (`: ...`), `[DONE]` sentinel, partial
 * frames buffered across reads, abort via AbortSignal, 401 → AuthError.
 */
export async function* streamQuery(
  request: QueryRequest,
  options: { signal?: AbortSignal } = {},
): AsyncGenerator<StreamEvent, void, undefined> {
  const response = await fetch(`${API_BASE_URL}/api/v1/query`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...buildAuthHeaders(),
    },
    body: JSON.stringify(request),
    signal: options.signal,
  });

  if (response.status === 401) throw new AuthError();
  if (!response.ok) throw new StreamError(`Server error: ${response.status}`);
  if (!response.body) throw new StreamError('No response body (browser not supported)');

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() ?? ''; // keep the incomplete last line buffered

      for (const line of lines) {
        if (line.startsWith(':')) continue; // SSE comment / keepalive heartbeat
        if (!line.startsWith('data: ')) continue;
        const raw = line.slice(6).trim();
        if (!raw || raw === '[DONE]') continue;

        try {
          const chunk = JSON.parse(raw) as StreamEvent;
          yield chunk;
          if (chunk.done) return;
        } catch {
          console.warn('SSE parse error:', raw.slice(0, 100));
        }
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
  }
}
