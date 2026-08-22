// frontend/tests/lib/sse-client.test.ts
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AuthError, streamQuery, StreamError } from '../../src/lib/sse-client';

function sseResponse(body: string, status = 200): Response {
  return new Response(body, {
    status,
    headers: { 'Content-Type': 'text/event-stream' },
  });
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe('streamQuery', () => {
  it('yields token events then the done event last', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        sseResponse(
          'data: {"token":"Hello","done":false,"citations":[]}\n\n' +
            ': keepalive\n\n' +
            'data: {"token":null,"done":true,"citations":[{"chunk_id":"c1","wiki_page_id":"p1","wiki_page_title":"T","text_snippet":"s","relevance_score":0.9}],"eval_result":"pass","session_turn_id":"turn-1"}\n\n',
        ),
      ),
    );

    const events = [];
    for await (const chunk of streamQuery({ query: 'test' })) {
      events.push(chunk);
    }

    expect(events).toHaveLength(2);
    expect(events[0].token).toBe('Hello');
    expect(events[1].done).toBe(true);
    expect(events[1].citations).toHaveLength(1);
    expect(events[1].eval_result).toBe('pass');
  });

  it('skips SSE comment keepalives and [DONE] sentinels', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        sseResponse(
          ': keepalive\n\ndata: [DONE]\ndata: {"token":"x","done":true,"citations":[]}\n\n',
        ),
      ),
    );

    const events = [];
    for await (const chunk of streamQuery({ query: 'test' })) {
      events.push(chunk);
    }
    expect(events).toHaveLength(1);
    expect(events[0].token).toBe('x');
  });

  it('throws AuthError on a 401 response', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(sseResponse('', 401)));

    await expect(async () => {
      await streamQuery({ query: 'test' }).next();
    }).rejects.toThrow(AuthError);
  });

  it('throws StreamError on a 5xx response', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(sseResponse('', 503)));

    await expect(async () => {
      await streamQuery({ query: 'test' }).next();
    }).rejects.toThrow(StreamError);
  });

  it('passes the AbortSignal through to fetch', async () => {
    const fetchMock = vi.fn().mockResolvedValue(sseResponse(''));
    vi.stubGlobal('fetch', fetchMock);
    const controller = new AbortController();

    await streamQuery({ query: 'test' }, { signal: controller.signal }).next();

    expect(fetchMock.mock.calls[0][1].signal).toBe(controller.signal);
  });

  it('sends the contract QueryRequest body including project scope', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      sseResponse('data: {"done":true,"citations":[]}\n\n'),
    );
    vi.stubGlobal('fetch', fetchMock);

    await streamQuery({ query: 'q', session_id: 's1', project: 'proj-a' }).next();

    const body = JSON.parse(fetchMock.mock.calls[0][1].body);
    expect(body).toEqual({ query: 'q', session_id: 's1', project: 'proj-a' });
  });
});
