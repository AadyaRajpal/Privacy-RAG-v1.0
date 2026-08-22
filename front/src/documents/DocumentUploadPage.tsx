// frontend/src/documents/DocumentUploadPage.tsx
// Document ingestion UI. Sends POST /api/v1/ingest as multipart/form-data
// scoped to ONE project namespace — the tenant boundary for documents.
// Picked files are uploaded as bytes; the backend persists them under the
// project corpus directory before running the ingestion pipeline.

import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import type { IngestBatchResponse } from '@shared/contracts/shared_schemas';
import { AuthError, postIngest } from '../lib/api-client';
import { useTenant } from '../lib/tenant';
import { Button, ErrorMessage, Spinner } from '../components/ui';

const PROJECT_PATTERN = /^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$/;

export function DocumentUploadPage() {
  const { project: activeProject, setProject } = useTenant();

  // Never prefill from the stored tenant — an auto-filled name silently
  // reuses the previous namespace ("test") instead of letting the caller
  // pick one. The active project is only shown as a hint.
  const [projectInput, setProjectInput] = useState('');
  const [files, setFiles] = useState<File[]>([]);
  const [force, setForce] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<IngestBatchResponse | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const addFiles = (incoming: FileList | File[]) => {
    const picked = Array.from(incoming);
    setFiles((prev) => {
      const existing = new Set(prev.map((f) => f.name));
      return [...prev, ...picked.filter((f) => !existing.has(f.name))];
    });
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) addFiles(e.target.files);
    e.target.value = ''; // allow re-selecting the same file
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    if (e.dataTransfer.files.length > 0) addFiles(e.dataTransfer.files);
  };

  const handleSubmit = async () => {
    const project = projectInput.trim();
    if (!PROJECT_PATTERN.test(project)) {
      setError('Project name must be 1–64 characters: letters, digits, "-" or "_".');
      return;
    }
    setIsSubmitting(true);
    setError(null);
    setResponse(null);
    try {
      const result = await postIngest({ project, files, force });
      setResponse(result);
      // Successful ingest locks the tenant to this project namespace.
      setProject(project);
    } catch (e) {
      if (e instanceof AuthError) return; // api-client already redirected
      setError('Ingestion failed. Please try again.');
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-2xl space-y-6 p-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-900">Upload documents</h1>
        <p className="mt-1 text-sm text-gray-500">
          Documents are indexed into a project namespace. Retrieval and chat
          answers are strictly scoped to this project — other projects never
          see these documents.
        </p>
      </div>

      {/* Project namespace */}
      <label className="block text-sm font-medium text-gray-700">
        Project
        <input
          type="text"
          value={projectInput}
          onChange={(e) => setProjectInput(e.target.value)}
          placeholder={
            activeProject ? `active project: ${activeProject}` : 'e.g. engineering-wiki'
          }
          className="mt-1 w-full rounded-lg border border-gray-300 px-3 py-2 text-sm focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500"
          aria-label="Project namespace"
        />
      </label>

      {/* File picker — collects relative paths inside the project directory */}
      <div
        role="button"
        tabIndex={0}
        aria-label="Select files to ingest"
        onClick={() => fileInputRef.current?.click()}
        onKeyDown={(e) => e.key === 'Enter' && fileInputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed p-8 text-center transition-colors ${
          dragOver ? 'border-blue-500 bg-blue-50' : 'border-gray-300 bg-white hover:bg-gray-50'
        }`}
      >
        <p className="text-sm text-gray-600">
          Drag files here, or click to browse
        </p>
        <p className="mt-1 text-xs text-gray-400">
          .md, .txt, .pdf, .html, .json, .csv, .docx and code files — up to 50 MB each
        </p>
        <input
          ref={fileInputRef}
          type="file"
          multiple
          className="hidden"
          onChange={handleFileChange}
          aria-hidden
        />
      </div>

      {files.length > 0 && (
        <div className="rounded-lg border border-gray-200 bg-white p-3">
          <div className="mb-2 flex items-center justify-between">
            <p className="text-xs font-medium text-gray-500">
              {files.length} file{files.length === 1 ? '' : 's'} selected
            </p>
            <Button variant="ghost" onClick={() => setFiles([])} className="px-2 py-0.5 text-xs">
              Clear all
            </Button>
          </div>
          <ul className="max-h-40 space-y-1 overflow-y-auto text-sm text-gray-700">
            {files.map((f) => (
              <li key={f.name} className="flex items-center justify-between gap-2">
                <span className="truncate">{f.name}</span>
                <button
                  type="button"
                  onClick={() => setFiles((prev) => prev.filter((x) => x.name !== f.name))}
                  aria-label={`Remove ${f.name}`}
                  className="shrink-0 text-xs text-gray-400 hover:text-red-500"
                >
                  ✕
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}

      <label className="flex items-center gap-2 text-sm text-gray-700">
        <input
          type="checkbox"
          checked={force}
          onChange={(e) => setForce(e.target.checked)}
          className="h-4 w-4 rounded border-gray-300 text-blue-600 focus:ring-blue-500"
        />
        Force re-ingest even when content is unchanged
      </label>

      {error && <ErrorMessage message={error} />}

      <Button
        onClick={handleSubmit}
        disabled={isSubmitting || !projectInput.trim() || files.length === 0}
      >
        {isSubmitting ? (
          <>
            <Spinner /> Ingesting…
          </>
        ) : (
          'Ingest documents'
        )}
      </Button>

      {/* Results — IngestBatchResponse contract */}
      {response && (
        <div className="rounded-lg border border-gray-200 bg-white p-4">
          <h2 className="text-sm font-semibold text-gray-900">Ingestion complete</h2>
          <dl className="mt-2 grid grid-cols-3 gap-3 text-center">
            <div>
              <dt className="text-xs text-gray-500">Files processed</dt>
              <dd className="text-lg font-semibold">{response.results.length}</dd>
            </div>
            <div>
              <dt className="text-xs text-gray-500">Total chunks</dt>
              <dd className="text-lg font-semibold">{response.total_chunks}</dd>
            </div>
            <div>
              <dt className="text-xs text-gray-500">Duration</dt>
              <dd className="text-lg font-semibold">
                {(response.total_duration_ms / 1000).toFixed(1)}s
              </dd>
            </div>
          </dl>

          {response.results.some((r) => r.deduplicated) && (
            <p className="mt-2 text-xs text-gray-500">
              {response.results.filter((r) => r.deduplicated).length} file(s) were
              deduplicated — content unchanged since the last ingest.
            </p>
          )}

          {response.errors.length > 0 && (
            <div className="mt-3 rounded-md border border-red-200 bg-red-50 p-3">
              <p className="text-xs font-medium text-red-700">
                {response.errors.length} error(s):
              </p>
              <ul className="mt-1 list-inside list-disc text-xs text-red-600">
                {response.errors.map((err) => (
                  <li key={err}>{err}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
