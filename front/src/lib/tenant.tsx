// frontend/src/lib/tenant.tsx
// Tenant-scoped state. Privacy boundary: every query and ingestion is scoped
// to the active project namespace, and chat sessions NEVER leak across
// projects — each project keeps its own session_id, and switching projects
// resets all in-flight chat state (consumers key off `project`).

import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useState,
  type ReactNode,
} from 'react';

const PROJECT_KEY = 'privacy-rag.active-project';
const SESSION_KEY_PREFIX = 'privacy-rag.session.';

export interface TenantState {
  /** Active project namespace. null = nothing selected yet (chat disabled). */
  project: string | null;
  /** Switch the active project. Chat history and in-flight streams reset. */
  setProject: (project: string | null) => void;
  /** Chat session id for the ACTIVE project only. */
  sessionId: string | null;
  /** Persist the session id returned by the backend for this project. */
  setSessionId: (sessionId: string | null) => void;
  /** Monotonic counter bumped on every project switch — use as a React key
   * to force chat state remount so no message crosses a tenant boundary. */
  tenantEpoch: number;
}

const TenantContext = createContext<TenantState | null>(null);

function readActiveProject(): string | null {
  try {
    return localStorage.getItem(PROJECT_KEY);
  } catch {
    return null;
  }
}

function readSessionId(project: string | null): string | null {
  if (!project) return null;
  try {
    return localStorage.getItem(SESSION_KEY_PREFIX + project);
  } catch {
    return null;
  }
}

export function TenantProvider({ children }: { children: ReactNode }) {
  const [project, setProjectState] = useState<string | null>(readActiveProject);
  const [sessionId, setSessionIdState] = useState<string | null>(() =>
    readSessionId(readActiveProject()),
  );
  const [tenantEpoch, setTenantEpoch] = useState(0);

  const setProject = useCallback((next: string | null) => {
    setProjectState((prev) => {
      if (prev === next) return prev;
      try {
        if (next) localStorage.setItem(PROJECT_KEY, next);
        else localStorage.removeItem(PROJECT_KEY);
      } catch {
        // storage unavailable (private mode) — state stays in memory
      }
      setTenantEpoch((n) => n + 1);
      return next;
    });
    // Session ids are per-project; load the one for the new tenant.
    setSessionIdState(readSessionId(next));
  }, []);

  const setSessionId = useCallback(
    (next: string | null) => {
      setSessionIdState(next);
      if (!project) return;
      try {
        if (next) localStorage.setItem(SESSION_KEY_PREFIX + project, next);
        else localStorage.removeItem(SESSION_KEY_PREFIX + project);
      } catch {
        // ignore storage failures — session simply won't persist
      }
    },
    [project],
  );

  const value = useMemo(
    () => ({ project, setProject, sessionId, setSessionId, tenantEpoch }),
    [project, setProject, sessionId, setSessionId, tenantEpoch],
  );

  return <TenantContext.Provider value={value}>{children}</TenantContext.Provider>;
}

export function useTenant(): TenantState {
  const ctx = useContext(TenantContext);
  if (!ctx) throw new Error('useTenant must be used inside <TenantProvider>');
  return ctx;
}
