// frontend/src/chat/ChatPage.tsx
// Chat workspace. Tenant boundary rules:
//   - every QueryRequest carries the ACTIVE project namespace (never another)
//   - session_id comes from the per-project tenant store only
//   - the component is remounted (via tenantEpoch key) on project switch and
//     the store aborts the old project's stream, so no message or in-flight
//     work ever crosses tenants
// The transcript itself lives in the module-level chatStore: navigating to
// Documents/Dashboard and back no longer resets the conversation, and an
// in-flight answer keeps streaming while the user is on another page.

import { useEffect, useRef } from 'react';
import { Link } from 'react-router-dom';
import { useTenant } from '../lib/tenant';
import { ErrorMessage } from '../components/ui';
import { chatStore, useChatState } from './chatStore';
import { MessageInput } from './MessageInput';
import { MessageList } from './MessageList';

export function ChatPage() {
  const { project, sessionId } = useTenant();
  const { messages, isLoading, errorMsg } = useChatState(project);

  // Abort the stream only when the unmount is a tenant switch; plain route
  // navigation keeps the conversation (and stream) alive in the store.
  const activeProjectRef = useRef(project);
  activeProjectRef.current = project;
  useEffect(() => {
    const mountedProject = project;
    return () => {
      if (mountedProject && activeProjectRef.current !== mountedProject) {
        chatStore.cancelStream(mountedProject);
      }
    };
  }, [project]);

  const handleSubmit = (query: string) => {
    if (project) void chatStore.startQuery(project, sessionId, query);
  };

  if (!project) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 text-center">
        <p className="text-sm text-gray-500">
          Select a project to start chatting. Answers are always scoped to the
          active project — your documents stay isolated per project.
        </p>
        <Link
          to="/documents"
          className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700"
        >
          Set up a project
        </Link>
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col">
      <div className="flex-1 overflow-y-auto p-4">
        <MessageList messages={messages} />
      </div>

      <div className="space-y-2 border-t border-gray-200 bg-white p-4">
        {errorMsg && <ErrorMessage message={errorMsg} />}
        <MessageInput onSubmit={handleSubmit} disabled={isLoading} />
      </div>
    </div>
  );
}
