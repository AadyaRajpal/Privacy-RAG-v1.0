// frontend/tests/setup.ts
import '@testing-library/jest-dom/vitest';
import { cleanup } from '@testing-library/react';
import { afterEach, vi } from 'vitest';

// jsdom does not implement scrollIntoView — stub it for streaming autoscroll.
Element.prototype.scrollIntoView = vi.fn();

afterEach(() => {
  cleanup();
});
