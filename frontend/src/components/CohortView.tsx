import React, { useEffect, useState } from 'react';
import { Play } from 'lucide-react';
import { api } from '../api';
import type { ActiveDatasetPayload, CohortResult } from '../types';
import { ErrorAlert, InsightBanner, KpiCard, LoadingOverlay, Panel, SelectField } from './UI';
import { PlotlyChart } from './PlotlyChart';

function cohortCellStyle(val: number | null, maxVal: number, metric: string): React.CSSProperties {
  if (val === null || val === undefined) {
    return { backgroundColor: '#F8FAFC', color: '#94A3B8' };
  }
  const denom = metric === 'retention' ? 100 : Math.max(maxVal, 1e-6);
  const ratio = Math.max(0, Math.min(1, val / denom));
  if (ratio >= 0.72) return { backgroundColor: '#1D4ED8', color: '#FFFFFF' };
  if (ratio >= 0.52) return { backgroundColor: '#3B82F6', color: '#FFFFFF' };
  if (ratio >= 0.34) return { backgroundColor: '#93C5FD', color: '#0F172A' };
  if (ratio >= 0.18) return { backgroundColor: '#DBEAFE', color: '#1E3A8A' };
  return { backgroundColor: '#EFF6FF', color: '#334155' };
}

export const CohortView: React.FC<{ dataset: ActiveDatasetPayload }> = ({ dataset }) => {
  const profile = dataset.profile!;
  const allCols = profile.column_details.map((c) => c.name);
  const dtCols = profile.roles.datetime.length ? profile.roles.datetime : allCols;
  const entityCandidates = [
    ...profile.roles.id,
    ...profile.roles.categorical,
    ...allCols.filter((c) => !profile.roles.id.includes(c) && !profile.roles.categorical.includes(c)),
  ];
  const numCols = profile.roles.numeric;

  const [entityCol, setEntityCol] = useState(profile.recommended.entity_col || entityCandidates[0] || '');
  const [dateCol, setDateCol] = useState(profile.recommended.datetime_col || dtCols[0] || '');
  const [valueCol, setValueCol] = useState(numCols[0] || '');
  const [period, setPeriod] = useState('M');
  const [metric, setMetric] = useState('retention');
  const [result, setResult] = useState<CohortResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runAnalysis = async () => {
    if (!entityCol || !dateCol) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.computeCohort({
        dataset_id: dataset.dataset_id || undefined,
        entity_col: entityCol,
        date_col: dateCol,
        value_col: valueCol || undefined,
        period,
        metric,
      });
      setResult(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runAnalysis();
  }, [dataset.dataset_id]);

  const maxMatrixVal = result
    ? Math.max(
        1,
        ...result.matrix.flatMap((r) => r.filter((v): v is number => v !== null))
      )
    : 100;

  return (
    <div className="space-y-6">
      <Panel
        title="Cohort Evaluation Studio"
        subtitle="Amplitude-style triangular retention, active entity survival, and cumulative LTV cohorts"
        right={
          <button
            onClick={runAnalysis}
            disabled={loading}
            className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-xs hover:bg-blue-700 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            Evaluate Cohorts
          </button>
        }
      >
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <SelectField
            label="Entity / Customer ID"
            value={entityCol}
            onChange={setEntityCol}
            options={entityCandidates.map((c) => ({ label: c, value: c }))}
          />
          <SelectField
            label="Event / Order Date"
            value={dateCol}
            onChange={setDateCol}
            options={dtCols.map((c) => ({ label: c, value: c }))}
          />
          <SelectField
            label="Value Metric (for LTV/Revenue)"
            value={valueCol}
            onChange={setValueCol}
            options={[{ label: '(None)', value: '' }, ...numCols.map((c) => ({ label: c, value: c }))]}
          />
          <SelectField
            label="Cohort Period"
            value={period}
            onChange={setPeriod}
            options={[
              { label: 'Monthly', value: 'M' },
              { label: 'Weekly', value: 'W' },
              { label: 'Quarterly', value: 'Q' },
              { label: 'Daily', value: 'D' },
            ]}
          />
          <SelectField
            label="Evaluation Metric"
            value={metric}
            onChange={setMetric}
            options={[
              { label: 'Retention %', value: 'retention' },
              { label: 'Cumulative LTV', value: 'cumulative_ltv' },
              { label: 'Total Value / Revenue', value: 'revenue_sum' },
              { label: 'Average Value per Active', value: 'avg_value' },
              { label: 'Active Entity Count', value: 'active_count' },
            ]}
          />
        </div>
      </Panel>

      <ErrorAlert message={error} />
      {loading && <LoadingOverlay label="Building cohort retention matrix..." />}

      {result && !loading && (
        <>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <KpiCard label="Total Entities" value={result.summary.total_entities.toLocaleString()} accent="indigo" />
            <KpiCard label="Cohorts Evaluated" value={result.summary.num_cohorts} accent="cyan" />
            <KpiCard
              label="Avg Period-1 Retention"
              value={result.summary.avg_period_1_retention !== null ? `${result.summary.avg_period_1_retention}%` : 'N/A'}
              accent="emerald"
            />
            <KpiCard
              label="Top Performing Cohort"
              value={result.summary.best_cohort || 'N/A'}
              sub={result.summary.worst_cohort ? `Lowest: ${result.summary.worst_cohort}` : undefined}
              accent="amber"
            />
          </div>

          <InsightBanner insights={result.insights} title="Cohort Intelligence" />

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <Panel
              title="Cohort Retention / Value Matrix"
              subtitle="Hover any cell to inspect exact active count vs initial cohort size"
              badge={metric.toUpperCase()}
              className="lg:col-span-8"
            >
              <div className="max-h-[430px] overflow-auto rounded-xl border border-slate-200">
                <table className="w-full border-collapse text-center text-xs">
                  <thead className="sticky top-0 z-10 bg-slate-100 text-[11px] font-semibold text-slate-600">
                    <tr>
                      <th className="sticky left-0 z-20 border-b border-r border-slate-200 bg-slate-100 px-3 py-2.5 text-left">
                        Cohort
                      </th>
                      <th className="border-b border-r border-slate-200 px-2.5 py-2.5">Size</th>
                      {result.periods.map((p) => (
                        <th key={p} className="border-b border-slate-200 px-2.5 py-2.5 font-mono">
                          {period}
                          {p}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 bg-white">
                    {result.cohorts.map((coh, rIdx) => (
                      <tr key={coh}>
                        <td className="sticky left-0 z-10 whitespace-nowrap border-r border-slate-200 bg-white px-3 py-2 text-left font-mono font-semibold text-slate-800">
                          {coh}
                        </td>
                        <td className="tabular-nums border-r border-slate-200 bg-slate-50 px-2.5 py-2 font-semibold text-slate-700">
                          {result.cohort_sizes[rIdx].toLocaleString()}
                        </td>
                        {result.matrix[rIdx].map((val, cIdx) => {
                          const cnt = result.counts_matrix[rIdx][cIdx];
                          const style = cohortCellStyle(val, maxMatrixVal, metric);
                          return (
                            <td
                              key={cIdx}
                              style={style}
                              title={
                                val !== null
                                  ? `${coh} · Period ${result.periods[cIdx]}: ${val} (${cnt ?? 0} / ${result.cohort_sizes[rIdx]} active)`
                                  : 'Future unobserved period'
                              }
                              className="tabular-nums whitespace-nowrap border border-white/60 px-2.5 py-2 font-semibold transition hover:opacity-90"
                            >
                              {val === null
                                ? ''
                                : metric === 'retention'
                                ? `${val.toFixed(1)}%`
                                : val.toLocaleString(undefined, { maximumFractionDigits: 1 })}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>

            <Panel
              title="Average Retention Decay Curve"
              subtitle="Mean retention % across all observed cohorts"
              className="lg:col-span-4"
            >
              <PlotlyChart
                height={400}
                data={[
                  {
                    type: 'scatter',
                    mode: 'lines+markers',
                    x: result.avg_retention_curve.map((d) => `${period}${d.period}`),
                    y: result.avg_retention_curve.map((d) => d.avg_retention_pct),
                    line: { color: '#2563EB', width: 3 },
                    marker: { size: 7, color: '#0D9488' },
                    fill: 'tozeroy',
                    fillcolor: 'rgba(37, 99, 235, 0.10)',
                  },
                ]}
                layout={{
                  yaxis: { title: 'Retention %', range: [0, 105] },
                  xaxis: { title: 'Period Index' },
                }}
              />
            </Panel>
          </div>
        </>
      )}
    </div>
  );
};
