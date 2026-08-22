// frontend/src/chat/MessageInput.tsx
// Controlled query input. Enter submits; disabled while a stream is active
// or when no tenant project is selected.

import { useState, type FormEvent, type KeyboardEvent } from 'react';
import { Send } from 'lucide-react';
import { Button, Spinner } from '../components/ui';

const MAX_QUERY_LENGTH = 2000; // contract: QueryRequest.query max_length

export function MessageInput({
  onSubmit,
  disabled,
  placeholder,
}: {
  onSubmit: (query: string) => void;
  disabled: boolean;
  placeholder?: string;
}) {
  const [value, setValue] = useState('');

  const submit = () => {
    const query = value.trim();
    if (!query || disabled) return;
    onSubmit(query.slice(0, MAX_QUERY_LENGTH));
    setValue('');
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    submit();
  };

  return (
    <form onSubmit={handleSubmit} className="flex gap-2">
      <input
        type="text"
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={placeholder ?? 'Ask about your documentation...'}
        disabled={disabled}
        maxLength={MAX_QUERY_LENGTH}
        className="flex-1 rounded-lg border border-gray-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500 disabled:bg-gray-100"
        aria-label="Query input"
      />
      <Button type="submit" disabled={disabled || !value.trim()}>
        {disabled ? <Spinner /> : <Send size={16} aria-hidden />}
      </Button>
    </form>
  );
}
