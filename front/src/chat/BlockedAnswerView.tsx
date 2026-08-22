// frontend/src/chat/BlockedAnswerView.tsx
// Red error state for eval_result="block" — never renders answer text.

import { ShieldX } from 'lucide-react';

export function BlockedAnswerView() {
  return (
    <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-4">
      <div className="flex items-center gap-2 text-red-700">
        <ShieldX size={16} aria-hidden />
        <span className="font-medium">Response blocked</span>
      </div>
      <p className="mt-1 text-sm text-red-600">
        This response was blocked because it could not be verified against
        your documents. Try rephrasing your question.
      </p>
    </div>
  );
}
