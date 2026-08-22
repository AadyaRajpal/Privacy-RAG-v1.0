// frontend/src/chat/chatStore.ts
// Module-level chat state keyed by project namespace. Component state in
// ChatPage was destroyed on every route change (the whole transcript vanished
// when visiting Documents/Dashboard), so the conversation lives here instead
// and survives navigation. In-flight streams keep running while the user is
// on another page and keep appending into the store.
//
// Tenant boundary: state is keyed per project, and the stream for a project
// is aborted when the user switches to a different project (ChatPage unmount
// on tenantEpoch change), so no message or in-flight work crosses tenants.

import { useSyncExternalStore } from 'react';
import { redirectToCfLogin } from '../lib/auth';
import { AuthError as StreamAuthError, streamQuery } from '../lib/sse-client';
import { type ChatMessage } from './StreamingMessage';

const MAX_MESSAGES = 50; // cap to prevent unbounded memory growth

export interface ChatState {
  messages: ChatMessage[];
  isLoading: boolean;
  errorMsg: string | null;
}

const EMPTY: ChatState = { messages: [], isLoading: false, errorMsg: null };

function newId(): string {
  return crypto.randomUUID();
}

class ChatStore {
  private states = new Map<string, ChatState>();
  private archived = new Map<string, ChatMessage[]>();
  private aborts = new Map<string, AbortController>();
  private listeners = new Set<() => void>();

  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  /** useSyncExternalStore snapshot — stable reference until next mutation. */
  get = (project: string | null): ChatState =>
    (project && this.states.get(project)) || EMPTY;

  /** Abort the in-flight query for one project (tenant switch). */
  cancelStream(project: string): void {
    this.aborts.get(project)?.abort();
  }

  private set(project: string, patch: Partial<ChatState>): void {
    const prev = this.states.get(project) ?? EMPTY;
    let next: ChatState = { ...prev, ...patch };
    // Archive overflow so state never grows unboundedly.
    if (next.messages.length > MAX_MESSAGES) {
      const overflow = next.messages.slice(0, next.messages.length - MAX_MESSAGES);
      this.archived.set(project, [...(this.archived.get(project) ?? []), ...overflow]);
      next = { ...next, messages: next.messages.slice(-MAX_MESSAGES) };
    }
    this.states.set(project, next);
    this.listeners.forEach((listener) => listener());
  }

  private appendToken(project: string, token: string): void {
    const { messages } = this.get(project);
    const last = messages[messages.length - 1];
    if (!last || last.role !== 'assistant') return;
    const next = [...messages];
    next[next.length - 1] = { ...last, text: last.text + token };
    this.set(project, { messages: next });
  }

  private finaliseLast(project: string, patch: Partial<ChatMessage>): void {
    const { messages } = this.get(project);
    const last = messages[messages.length - 1];
    if (!last || last.role !== 'assistant') return;
    const next = [...messages];
    next[next.length - 1] = { ...last, ...patch };
    this.set(project, { messages: next });
  }

  /** Run one query as a background stream; survives route changes. */
  async startQuery(project: string, sessionId: string | null, query: string): Promise<void> {
    if (this.get(project).isLoading || this.aborts.has(project)) return;
    this.set(project, {
      isLoading: true,
      errorMsg: null,
      messages: [
        ...this.get(project).messages,
        {
          id: newId(),
          role: 'user',
          text: query,
          citations: [],
          evalResult: null,
          isStreaming: false,
          turnId: null,
        },
        {
          id: newId(),
          role: 'assistant',
          text: '',
          citations: [],
          evalResult: null,
          isStreaming: true,
          turnId: null,
        },
      ],
    });

    const controller = new AbortController();
    this.aborts.set(project, controller);
    try {
      for await (const chunk of streamQuery(
        { query, session_id: sessionId ?? undefined, project },
        { signal: controller.signal },
      )) {
        if (chunk.error) {
          this.finaliseLast(project, { isStreaming: false });
          this.set(project, { errorMsg: chunk.error });
          break;
        }
        if (chunk.token) this.appendToken(project, chunk.token);
        if (chunk.done) {
          this.finaliseLast(project, {
            isStreaming: false,
            citations: chunk.citations ?? [],
            evalResult: chunk.eval_result ?? null,
            turnId: chunk.session_turn_id ?? null,
          });
        }
      }
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') {
        this.finaliseLast(project, { isStreaming: false });
      } else if (e instanceof StreamAuthError) {
        this.finaliseLast(project, { isStreaming: false });
        redirectToCfLogin();
      } else {
        this.finaliseLast(project, { isStreaming: false });
        this.set(project, { errorMsg: 'Something went wrong. Please try again.' });
      }
    } finally {
      this.aborts.delete(project);
      this.set(project, { isLoading: false });
    }
  }
}

export const chatStore = new ChatStore();

/** Reactive view onto one project's chat state. */
export function useChatState(project: string | null): ChatState {
  return useSyncExternalStore(chatStore.subscribe, () => chatStore.get(project));
}
