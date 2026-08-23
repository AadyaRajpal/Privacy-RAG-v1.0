// frontend/tests/chat/StreamingMessage.test.tsx
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { StreamingMessage, type ChatMessage } from '../../src/chat/StreamingMessage';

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
      />,
    );
    expect(screen.getByText(/Hello/)).toBeInTheDocument();
    expect(document.querySelector('.animate-pulse')).toBeInTheDocument();

    rerender(
      <StreamingMessage
        message={message({ text: 'Hello world', isStreaming: false })}
      />,
    );
    expect(screen.getByText(/Hello world/)).toBeInTheDocument();
    expect(document.querySelector('.animate-pulse')).toBeNull();
  });

  it('blocked answers render no answer text', () => {
    render(
      <StreamingMessage
        message={message({ text: 'Secret answer', evalResult: 'block' })}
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
      />,
    );
    expect(screen.getByRole('note')).toBeInTheDocument();
    expect(screen.getByText(/partially verified/i)).toBeInTheDocument();
  });
});
