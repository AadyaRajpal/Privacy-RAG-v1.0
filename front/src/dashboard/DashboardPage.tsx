// frontend/src/dashboard/DashboardPage.tsx
// 30-day eval dashboard (VS-6c). Trends are per-user server-side; the
// frontend sends no user/tenant identifier — the CF JWT binds the scope.
// Drilldown: /dashboard?turn=<turn_id> loads one scored query's detail.

import { useCallback, useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import type {
  Citation,
  EvalDrilldown,
  EvalTrend,
  WikiPage,
} from '@shared/contracts/shared_schemas';
import {
  ApiError,
  AuthError,
  getEvalDrilldown,
  getEvalTrends,
  getWikiPage,
} from '../lib/api-client';
import { ErrorMessage, Spinner } from '../components/ui';
import { WikiPagePanel } from '../chat/WikiPagePanel';
import { DrilldownPanel } from './DrilldownPanel';
import { TrendChart } from './TrendChart';

export function DashboardPage() {
  const [searchParams] = useSearchParams();
  const turnId = searchParams.get('turn');

  const [trend, setTrend] = useState<EvalTrend | null>(null);
  const [drilldown, setDrilldown] = useState<EvalDrilldown | null>(null);
  const [selectedDate, setSelectedDate] = useState<string | null>(null);
  const [wikiPage, setWikiPage] = useState<WikiPage | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setLoading(true);
    setError(null);
    Promise.all([
      getEvalTrends(),
      turnId ? getEvalDrilldown(turnId) : Promise.resolve(null),
    ])
      .then(([trendResult, drilldownResult]) => {
        setTrend(trendResult);
        setDrilldown(drilldownResult);
      })
      .catch((e: unknown) => {
        if (e instanceof AuthError) return; // api-client already redirected
        setError(
          e instanceof ApiError && e.status === 404
            ? 'No evaluation record found for this query.'
            : 'Could not load evaluation data.',
        );
      })
      .finally(() => setLoading(false));
  }, [turnId]);

  useEffect(() => {
    load();
  }, [load]);

  const handleCitationClick = async (citation: Citation) => {
    try {
      setWikiPage(await getWikiPage(citation.wiki_page_id));
    } catch {
      // 401 redirects automatically; other failures simply keep panel closed
    }
  };

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center">
        <Spinner className="h-6 w-6 text-blue-600" />
      </div>
    );
  }

  const selectedIndex =
    selectedDate && trend ? trend.dates.indexOf(selectedDate) : -1;

  return (
    <div className="mx-auto max-w-4xl space-y-6 p-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-900">Evaluation dashboard</h1>
        <p className="mt-1 text-sm text-gray-500">
          Daily mean scores over the last 30 days. Click a date to inspect it.
        </p>
      </div>

      {error && <ErrorMessage message={error} onRetry={load} />}

      {trend && trend.dates.every((_, i) => trend.faithfulness[i] == null) ? (
        <div className="rounded-lg border border-gray-200 bg-white p-8 text-center text-sm text-gray-500">
          No queries have been evaluated yet. Ask questions in the chat and
          scores will appear here.
        </div>
      ) : (
        trend && (
          <div className="rounded-lg border border-gray-200 bg-white p-4">
            <TrendChart trend={trend} onDateClick={setSelectedDate} />
          </div>
        )
      )}

      {selectedIndex >= 0 && trend && (
        <div className="rounded-lg border border-gray-200 bg-white p-4">
          <h2 className="text-sm font-semibold text-gray-900">{selectedDate}</h2>
          <dl className="mt-2 grid grid-cols-3 gap-4 text-center">
            {(
              [
                ['Faithfulness', trend.faithfulness[selectedIndex]],
                ['Relevance', trend.relevance[selectedIndex]],
                ['Context precision', trend.context_precision[selectedIndex]],
              ] as [string, number | null][]
            ).map(([label, value]) => (
              <div key={label}>
                <dt className="text-xs text-gray-500">{label}</dt>
                <dd className="text-lg font-semibold text-gray-900">
                  {value == null ? '—' : `${(value * 100).toFixed(1)}%`}
                </dd>
              </div>
            ))}
          </dl>
        </div>
      )}

      {drilldown && (
        <DrilldownPanel
          drilldown={drilldown}
          onClose={() => setDrilldown(null)}
          onCitationClick={handleCitationClick}
        />
      )}

      {wikiPage && <WikiPagePanel page={wikiPage} onClose={() => setWikiPage(null)} />}
    </div>
  );
}
