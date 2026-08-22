// frontend/src/chat/WarnAnswerView.tsx
// Amber indicator for eval_result="warn" — answer shown, verification partial.

import { AlertTriangle } from 'lucide-react';

export function WarnAnswerView() {
  return (
    <div
      role="note"
      className="mt-2 flex items-center gap-1 text-xs text-amber-600"
    >
      <AlertTriangle size={12} aria-hidden />
      <span>Partially verified — review the citations before relying on this answer</span>
    </div>
  );
}
