// frontend/src/App.tsx
// Shell: navigation, tenant (project) selector, routes. ChatPage is keyed by
// tenantEpoch so switching projects remounts it — chat state can never leak
// across tenant boundaries.

import { useState } from 'react';
import { NavLink, Route, Routes } from 'react-router-dom';
import { ChatPage } from './chat/ChatPage';
import { DashboardPage } from './dashboard/DashboardPage';
import { DocumentUploadPage } from './documents/DocumentUploadPage';
import { useTenant } from './lib/tenant';

function ProjectSelector() {
  const { project, setProject } = useTenant();
  const [draft, setDraft] = useState('');

  const apply = () => {
    const value = draft.trim();
    if (value) setProject(value);
    setDraft('');
  };

  return (
    <div className="flex items-center gap-2">
      <label htmlFor="project-select" className="text-xs text-gray-500">
        Project
      </label>
      {project && (
        <span className="rounded-full bg-blue-50 px-2 py-0.5 text-xs font-medium text-blue-700">
          {project}
        </span>
      )}
      <input
        id="project-select"
        type="text"
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={(e) => e.key === 'Enter' && apply()}
        placeholder="switch project…"
        className="w-36 rounded-md border border-gray-300 px-2 py-1 text-xs focus:border-blue-500 focus:outline-none"
        aria-label="Switch project namespace"
      />
    </div>
  );
}

const NAV_LINKS = [
  { to: '/', label: 'Chat' },
  { to: '/documents', label: 'Documents' },
  { to: '/dashboard', label: 'Dashboard' },
];

export default function App() {
  const { tenantEpoch } = useTenant();

  return (
    <div className="flex h-screen flex-col">
      <header className="flex items-center justify-between border-b border-gray-200 bg-white px-4 py-2">
        <nav className="flex items-center gap-1" aria-label="Main navigation">
          <span className="mr-3 text-sm font-semibold text-gray-900">Privacy RAG</span>
          {NAV_LINKS.map(({ to, label }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                `rounded-md px-3 py-1.5 text-sm transition-colors ${
                  isActive
                    ? 'bg-blue-50 font-medium text-blue-700'
                    : 'text-gray-600 hover:bg-gray-100'
                }`
              }
            >
              {label}
            </NavLink>
          ))}
        </nav>
        <ProjectSelector />
      </header>

      <main className="min-h-0 flex-1">
        <Routes>
          <Route path="/" element={<ChatPage key={tenantEpoch} />} />
          <Route path="/documents" element={<DocumentUploadPage />} />
          <Route path="/dashboard" element={<DashboardPage />} />
        </Routes>
      </main>
    </div>
  );
}
