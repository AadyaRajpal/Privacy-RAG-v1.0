// frontend/src/chat/MessageList.tsx
// Scrollable transcript. User messages right-aligned; assistant messages
// render through StreamingMessage (streaming / eval states).

import { StreamingMessage, type ChatMessage } from './StreamingMessage';

export function MessageList({
  messages,
}: {
  messages: ChatMessage[];
}) {
  if (messages.length === 0) {
    return (
      <div className="flex h-full items-center justify-center text-sm text-gray-400">
        Ask a question about your documents to get started.
      </div>
    );
  }

  return (
    <div className="space-y-4" aria-live="polite">
      {messages.map((message) =>
        message.role === 'user' ? (
          <div key={message.id} className="flex justify-end">
            <div className="max-w-[80%] rounded-lg bg-blue-600 px-4 py-2 text-sm text-white">
              <p className="whitespace-pre-wrap">{message.text}</p>
            </div>
          </div>
        ) : (
          <div key={message.id} className="flex justify-start">
            <div className="max-w-[85%] rounded-lg border border-gray-200 bg-white px-4 py-3 shadow-sm">
              <StreamingMessage message={message} />
            </div>
          </div>
        ),
      )}
    </div>
  );
}
