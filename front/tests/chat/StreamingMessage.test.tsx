// frontend/tests/chat/StreamingMessage.test.tsx
import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { Citation } from '@shared/contracts/shared_schemas';
import { StreamingMessage, type ChatMessage } from '../../src/chat/StreamingMessage';
import { CitationBubble } from '../../src/chat/CitationBubble';

const MOCK_CITATION: Citation = {
  chunk_id: 'mock-chunk-001',
  wiki_page_id: 'mock-page-001',
  wiki_page_title: 'Architecture Overview',
  text_snippet: 'HNSW index with m=16, ef_construction=64',
  relevance_score: 0.94,
};

function message(overrides: Partial<ChatMessage>): ChatMessage {
  return {
    id: 'm1',
    role: 'assistant',
    text: '',
    citations: [],
    evalResult: null,
    isStreaming: false,
    turnId: null,
    ...overrides,
  };
}

describe('StreamingMessage', () => {
  it('renders tokens progressively and shows a cursor while streaming', () => {
    const { rerender } = render(
      <StreamingMessage
        message={message({ text: 'Hello', isStreaming: true })}
        onCitationClick={vi.fn()}
      />,
    );
    expect(screen.getByText(/Hello/)).toBeInTheDocument();
    expect(document.querySelector('.animate-pulse')).toBeInTheDocument();

    rerender(
      <StreamingMessage
        message={message({ text: 'Hello world', isStreaming: false })}
        onCitationClick={vi.fn()}
      />,
    );
    expect(screen.getByText(/Hello world/)).toBeInTheDocument();
    expect(document.querySelector('.animate-pulse')).toBeNull();
  });

  it('renders citations only after the done event', () => {
    render(
      <StreamingMessage
        message={message({ text: 'Answer', citations: [MOCK_CITATION] })}
        onCitationClick={vi.fn()}
      />,
    );
    expect(
      screen.getByRole('button', { name: /View source: Architecture Overview/ }),
    ).toBeInTheDocument();
  });

  it('blocked answers render no answer text', () => {
    render(
      <StreamingMessage
        message={message({ text: 'Secret answer', evalResult: 'block' })}
        onCitationClick={vi.fn()}
      />,
    );
    expect(screen.queryByText('Secret answer')).toBeNull();
    expect(screen.getByRole('alert')).toBeInTheDocument();
    expect(screen.getByText('Response blocked')).toBeInTheDocument();
  });

  it('warn answers show the amber partially-verified badge', () => {
    render(
      <StreamingMessage
        message={message({ text: 'Answer', evalResult: 'warn' })}
        onCitationClick={vi.fn()}
      />,
    );
    expect(screen.getByRole('note')).toBeInTheDocument();
    expect(screen.getByText(/partially verified/i)).toBeInTheDocument();
  });
});

describe('CitationBubble', () => {
  it('is keyboard accessible and fires the click handler', async () => {
    const onClick = vi.fn();
    render(<CitationBubble citation={MOCK_CITATION} onClick={onClick} />);

    const button = screen.getByRole('button');
    button.focus();
    await userEvent.keyboard('{Enter}');
    expect(onClick).toHaveBeenCalledTimes(1);
  });

  it('shows the relevance score as a percentage', () => {
    render(<CitationBubble citation={MOCK_CITATION} onClick={vi.fn()} />);
    expect(screen.getByText('94%')).toBeInTheDocument();
  });
});
