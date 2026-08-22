// frontend/src/dashboard/DrilldownPanel.tsx
// Per-query eval drilldown (EvalDrilldown contract): all four score
// dimensions plus the retrieved citation list.

import type { EvalDrilldown } from '@shared/contracts/shared_schemas';
import { Modal } from '../components/ui';
import { CitationBubble } from '../chat/CitationBubble';
import type { Citation } from '@shared/contracts/shared_schemas';

const RESULT_STYLES: Record<string, string> = {
  pass: 'bg-green-100 text-green-700',
  warn: 'bg-amber-100 text-amber-700',
  block: 'bg-red-100 text-red-700',
};

function ScoreRow({ label, value }: { label: string; value: number }) {
  return (
    <div className="flex items-center justify-between text-sm">
      <span className="text-gray-600">{label}</span>
      <span className="font-medium text-gray-900">{(value * 100).toFixed(1)}%</span>
    </div>
  );
}

export function DrilldownPanel({
  drilldown,
  onClose,
  onCitationClick,
}: {
  drilldown: EvalDrilldown;
  onClose: () => void;
  onCitationClick: (citation: Citation) => void;
}) {
  const { scores } = drilldown;
  return (
    <Modal title="Query evaluation" onClose={onClose}>
      <div className="space-y-5">
        <div>
          <p className="text-xs font-medium uppercase text-gray-400">Query</p>
          <p className="mt-1 text-sm text-gray-800">{drilldown.query}</p>
        </div>

        <div>
          <p className="text-xs font-medium uppercase text-gray-400">Answer preview</p>
          <p className="mt-1 text-sm text-gray-700">{drilldown.answer_preview}</p>
        </div>

        <div className="space-y-2 rounded-lg border border-gray-200 p-4">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-sm font-medium text-gray-900">Scores</span>
            <span
              className={`rounded-full px-2 py-0.5 text-xs font-medium ${RESULT_STYLES[scores.result] ?? ''}`}
            >
              {scores.result}
            </span>
          </div>
          <ScoreRow label="Faithfulness" value={scores.faithfulness} />
          <ScoreRow label="Relevance" value={scores.relevance} />
          <ScoreRow label="Context precision" value={scores.context_precision} />
          <div className="flex items-center justify-between text-sm">
            <span className="text-gray-600">Hallucination blocked</span>
            <span className="font-medium text-gray-900">
              {scores.hallucination_blocked ? 'Yes' : 'No'}
            </span>
          </div>
        </div>

        {drilldown.retrieved_chunks.length > 0 && (
          <div>
            <p className="mb-2 text-xs font-medium uppercase text-gray-400">
              Retrieved sources
            </p>
            <div className="flex flex-wrap gap-2">
              {drilldown.retrieved_chunks.map((citation) => (
                <CitationBubble
                  key={citation.chunk_id}
                  citation={citation}
                  onClick={() => onCitationClick(citation)}
                />
              ))}
            </div>
          </div>
        )}

        <p className="text-xs text-gray-400">Evaluated at {drilldown.created_at}</p>
      </div>
    </Modal>
  );
}
