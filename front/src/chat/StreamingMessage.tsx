// frontend/src/chat/StreamingMessage.tsx
// Renders one assistant message that may still be receiving tokens.
// `text` is a single string (O(1) concat upstream) — never a token array.

import { useEffect, useRef } from 'react';
import type { Citation } from '@shared/contracts/shared_schemas';
import { BlockedAnswerView } from './BlockedAnswerView';
import { CitationBubble } from './CitationBubble';
import { WarnAnswerView } from './WarnAnswerView';

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  citations: Citation[];
  evalResult: 'pass' | 'warn' | 'block' | null;
  isStreaming: boolean;
  turnId: string | null;
}

export function StreamingMessage({
  message,
  onCitationClick,
}: {
  message: ChatMessage;
  onCitationClick: (citation: Citation) => void;
}) {
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (message.isStreaming) {
      endRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [message.text, message.isStreaming]);

  // Blocked answers never show generated text.
  if (message.evalResult === 'block') {
    return <BlockedAnswerView />;
  }

  return (
    <div className="prose prose-sm max-w-none">
      <p className="whitespace-pre-wrap text-gray-800">
        {message.text}
        {message.isStreaming && (
          <span className="animate-pulse text-gray-400" aria-hidden>
            ▋
          </span>
        )}
      </p>

      {message.evalResult === 'warn' && !message.isStreaming && <WarnAnswerView />}

      {message.citations.length > 0 && !message.isStreaming && (
        <div className="mt-3 border-t border-gray-100 pt-3">
          <p className="mb-1 text-xs text-gray-500">Sources:</p>
          <div className="flex flex-wrap gap-2" aria-label="Source citations">
            {message.citations.map((citation) => (
              <CitationBubble
                key={citation.chunk_id}
                citation={citation}
                onClick={() => onCitationClick(citation)}
              />
            ))}
          </div>
        </div>
      )}

      <div ref={endRef} />
    </div>
  );
}
