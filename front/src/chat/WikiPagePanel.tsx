// frontend/src/chat/WikiPagePanel.tsx
// Slide-over showing the full wiki page behind a citation (VS-6b).

import type { WikiPage } from '@shared/contracts/shared_schemas';
import { Modal } from '../components/ui';

export function WikiPagePanel({
  page,
  onClose,
}: {
  page: WikiPage;
  onClose: () => void;
}) {
  return (
    <Modal title={page.title} onClose={onClose}>
      <dl className="mb-4 space-y-1 text-xs text-gray-500">
        <div className="flex gap-2">
          <dt className="font-medium">Project:</dt>
          <dd>{page.project}</dd>
        </div>
        <div className="flex gap-2">
          <dt className="font-medium">Created:</dt>
          <dd>{page.created_at}</dd>
        </div>
      </dl>
      <article className="whitespace-pre-wrap text-sm leading-relaxed text-gray-800">
        {page.content}
      </article>
    </Modal>
  );
}
