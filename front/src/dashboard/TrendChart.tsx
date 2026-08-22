// frontend/src/dashboard/TrendChart.tsx
// recharts LineChart of 30-day eval trends (EvalTrend contract).
// Reference lines at the warn (0.7) and block (0.5) thresholds with the
// below-threshold zone shaded. Clicking a date selects it for drilldown.

import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { EvalTrend } from '@shared/contracts/shared_schemas';

export function TrendChart({
  trend,
  onDateClick,
}: {
  trend: EvalTrend;
  onDateClick: (date: string) => void;
}) {
  const data = trend.dates.map((date, i) => ({
    date,
    faithfulness: trend.faithfulness[i] ?? null,
    relevance: trend.relevance[i] ?? null,
    context_precision: trend.context_precision[i] ?? null,
  }));

  return (
    <div
      role="img"
      aria-label="30-day evaluation score trend for faithfulness, relevance and context precision"
    >
      <ResponsiveContainer width="100%" height={300}>
        <LineChart
          data={data}
          margin={{ top: 8, right: 16, left: 0, bottom: 0 }}
          onClick={(state) => {
            const label = state?.activeLabel;
            if (typeof label === 'string') onDateClick(label);
          }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
          <XAxis
            dataKey="date"
            tick={{ fontSize: 11 }}
            tickFormatter={(d: string) => d.slice(5)}
          />
          <YAxis
            domain={[0, 1]}
            tick={{ fontSize: 11 }}
            tickFormatter={(v: number) => `${(v * 100).toFixed(0)}%`}
          />
          <Tooltip formatter={(v) => `${((v as number) * 100).toFixed(1)}%`} />
          <Legend />

          {/* Below-threshold zone shading (block < 0.5, warn < 0.7) */}
          <ReferenceArea y1={0} y2={0.5} fill="#ef4444" fillOpacity={0.06} />
          <ReferenceArea y1={0.5} y2={0.7} fill="#f59e0b" fillOpacity={0.05} />
          <ReferenceLine
            y={0.7}
            stroke="#f59e0b"
            strokeDasharray="4 4"
            label={{ value: 'Warn', fill: '#f59e0b', fontSize: 11 }}
          />
          <ReferenceLine
            y={0.5}
            stroke="#ef4444"
            strokeDasharray="4 4"
            label={{ value: 'Block', fill: '#ef4444', fontSize: 11 }}
          />

          <Line
            type="monotone"
            dataKey="faithfulness"
            name="Faithfulness"
            stroke="#3b82f6"
            strokeWidth={2}
            dot={false}
            connectNulls={false}
          />
          <Line
            type="monotone"
            dataKey="relevance"
            name="Relevance"
            stroke="#10b981"
            strokeWidth={2}
            dot={false}
            connectNulls={false}
          />
          <Line
            type="monotone"
            dataKey="context_precision"
            name="Context Precision"
            stroke="#8b5cf6"
            strokeWidth={2}
            dot={false}
            connectNulls={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
