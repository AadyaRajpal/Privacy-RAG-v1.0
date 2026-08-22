// frontend/src/main.tsx
import React from 'react';
import ReactDOM from 'react-dom/client';
import { BrowserRouter } from 'react-router-dom';
import App from './App';
import { TenantProvider } from './lib/tenant';
import './index.css';

async function bootstrap() {
  // MSW intercepts REST calls in dev/test when enabled (VITE_ENABLE_MSW=1).
  if (import.meta.env.DEV && import.meta.env.VITE_ENABLE_MSW === '1') {
    const { worker } = await import('../mocks/mock-api-server');
    await worker.start({ onUnhandledRequest: 'bypass' });
  }

  ReactDOM.createRoot(document.getElementById('root')!).render(
    <React.StrictMode>
      <BrowserRouter>
        <TenantProvider>
          <App />
        </TenantProvider>
      </BrowserRouter>
    </React.StrictMode>,
  );
}

void bootstrap();
