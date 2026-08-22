// frontend/src/chat/CitationBubble.tsx
// Inline citation chip. Keyboard accessible (native button), snippet on hover.
// TODO(integration:VS-6b): citation click calls GET /api/v1/wiki/{page_id} —
//   stub with mock panel until VS-2 wiki endpoint confirmed live.

import { BookOpen } from 'lucide-react';
import type { Citation } from '@shared/contracts/shared_schemas';

export function CitationBubble({
  citation,
  onClick,
}: {
  citation: Citation;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="inline-flex items-center gap-1 rounded-full border border-blue-200 bg-blue-50 px-2 py-0.5 text-xs text-blue-700 transition-colors hover:bg-blue-100 focus:outline-none focus:ring-2 focus:ring-blue-400"
      aria-label={`View source: ${citation.wiki_page_title}`}
      title={citation.text_snippet}
    >
      <BookOpen size={10} className="shrink-0" aria-hidden />
      <span className="max-w-[140px] truncate">
        {citation.wiki_page_title || 'Source'}
      </span>
      <span className="text-blue-400">
        {Math.round(citation.relevance_score * 100)}%
      </span>
    </button>
  );
}
