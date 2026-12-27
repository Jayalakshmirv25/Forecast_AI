import React, { useEffect, useState } from 'react';
import { Play } from 'lucide-react';
import { api } from '../api';
import type { ActiveDatasetPayload, SegmentResult } from '../types';
import { ErrorAlert, InsightBanner, KpiCard, LoadingOverlay, Panel, SelectField } from './UI';
import { PlotlyChart } from './PlotlyChart';

export const SegmentView: React.FC<{ dataset: ActiveDatasetPayload }> = ({ dataset }) => {
  const profile = dataset.profile!;
  const catCols = [...profile.roles.categorical, ...profile.roles.boolean];
  const numCols = profile.roles.numeric;

  const [segmentCol, setSegmentCol] = useState(profile.recommended.segment_col || catCols[0] || '');
  const [secondaryCol, setSecondaryCol] = useState(catCols[1] || '');
  const [selectedMetrics, setSelectedMetrics] = useState<string[]>(numCols.slice(0, 3));
  const [agg, setAgg] = useState('mean');
  const [result, setResult] = useState<SegmentResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const toggleMetric = (m: string) => {
    setSelectedMetrics((prev) =>
      prev.includes(m) ? (prev.length > 1 ? prev.filter((x) => x !== m) : prev) : [...prev, m]
    );
  };

  const runAnalysis = async () => {
    if (!segmentCol || selectedMetrics.length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.computeSegments({
        dataset_id: dataset.dataset_id || undefined,
        segment_col: segmentCol,
        metric_cols: selectedMetrics,
        agg,
        secondary_col: secondaryCol && secondaryCol !== segmentCol ? secondaryCol : undefined,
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

  return (
    <div className="space-y-6">
      <Panel
        title="Segment Comparison Studio"
        subtitle="Compare cohorts/dimensions with Pareto concentration, distribution spreads, radar profiles, and ANOVA significance"
        right={
          <button
            onClick={runAnalysis}
            disabled={loading}
            className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            Compare Segments
          </button>
        }
      >
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <SelectField
            label="Primary Segment Column"
            value={segmentCol}
            onChange={setSegmentCol}
            options={catCols.map((c) => ({ label: c, value: c }))}
            className="lg:col-span-3"
          />
          <SelectField
            label="Secondary Cross-Tab (Optional)"
            value={secondaryCol}
            onChange={setSecondaryCol}
            options={[{ label: '(None)', value: '' }, ...catCols.map((c) => ({ label: c, value: c }))]}
            className="lg:col-span-3"
          />
          <SelectField
            label="Aggregation"
            value={agg}
            onChange={setAgg}
            options={[
              { label: 'Mean (Average)', value: 'mean' },
              { label: 'Sum (Total)', value: 'sum' },
              { label: 'Median', value: 'median' },
              { label: 'Max', value: 'max' },
            ]}
            className="lg:col-span-2"
          />
          <div className="lg:col-span-4">
            <div className="mb-1 text-xs font-medium text-slate-600">Metrics to Compare (1st is Primary)</div>
            <div className="flex flex-wrap gap-1.5">
              {numCols.map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => toggleMetric(m)}
                  className={`rounded-lg border px-2.5 py-1 text-xs transition ${
                    selectedMetrics.includes(m)
                      ? 'border-indigo-500 bg-indigo-50 font-medium text-indigo-700'
                      : 'border-slate-300 bg-white text-slate-600 hover:border-slate-400'
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>
        </div>
      </Panel>

      <ErrorAlert message={error} />
      {loading && <LoadingOverlay label="Running multi-metric segment benchmarks & ANOVA tests..." />}

      {result && !loading && (
        <>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
            <KpiCard label="Segments Analyzed" value={result.summary_rows.length} accent="indigo" />
            <KpiCard
              label={`Top Segment (${result.primary_metric})`}
              value={result.summary_rows[0]?.segment || 'N/A'}
              sub={`${result.summary_rows[0]?.primary_share_pct ?? 0}% of total`}
              accent="emerald"
            />
            <KpiCard
              label="ANOVA p-value"
              value={result.tests.anova_p_value !== null ? result.tests.anova_p_value.toExponential(2) : 'N/A'}
              sub={result.tests.is_significant ? 'Statistically Significant (p < 0.05)' : 'Not significant'}
              accent={result.tests.is_significant ? 'cyan' : 'amber'}
            />
            <KpiCard
              label="Kruskal-Wallis p"
              value={result.tests.kruskal_p_value !== null ? result.tests.kruskal_p_value.toExponential(2) : 'N/A'}
              sub="Non-parametric rank test"
              accent="indigo"
            />
          </div>

          <InsightBanner insights={result.insights} title="Segment Intelligence" />

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <Panel title={`Pareto Concentration (${result.primary_metric} Total & Cumulative %)`} className="lg:col-span-6">
              <PlotlyChart
                height={360}
                data={[
                  {
                    type: 'bar',
                    name: `${result.primary_metric} Sum`,
                    x: result.pareto.map((p) => p.segment),
                    y: result.pareto.map((p) => p.value),
                    marker: { color: '#4f46e5' },
                  },
                  {
                    type: 'scatter',
                    mode: 'lines+markers',
                    name: 'Cumulative Share %',
                    x: result.pareto.map((p) => p.segment),
                    y: result.pareto.map((p) => p.cumulative_pct),
                    yaxis: 'y2',
                    line: { color: '#0891b2', width: 2.5 },
                    marker: { size: 7 },
                  },
                ]}
                layout={{
                  yaxis: { title: 'Total Value' },
                  yaxis2: {
                    title: 'Cumulative %',
                    overlaying: 'y',
                    side: 'right',
                    range: [0, 105],
                    gridcolor: 'rgba(0,0,0,0)',
                  },
                }}
              />
            </Panel>

            <Panel title={`Distribution Spread (${result.primary_metric})`} subtitle="Box plot showing median, IQR, and outlier spread per segment" className="lg:col-span-6">
              <PlotlyChart
                height={360}
                data={Object.entries(result.distributions).map(([seg, vals]) => ({
                  type: 'box',
                  name: seg,
                  y: vals,
                  boxmean: 'sd',
                }))}
                layout={{
                  showlegend: false,
                  yaxis: { title: result.primary_metric },
                }}
              />
            </Panel>

            {result.radar.length > 0 && (
              <Panel title="Normalized Multi-Metric Segment Radar (0–100 Scale)" className="lg:col-span-6">
                <PlotlyChart
                  height={360}
                  data={result.radar.map((item) => {
                    const keys = Object.keys(item.scores);
                    return {
                      type: 'scatterpolar',
                      r: [...keys.map((k) => item.scores[k]), item.scores[keys[0]]],
                      theta: [...keys, keys[0]],
                      fill: 'toself',
                      name: item.segment,
                      opacity: 0.65,
                    };
                  })}
                  layout={{
                    polar: {
                      bgcolor: '#f8fafc',
                      radialaxis: { visible: true, range: [0, 100], gridcolor: '#cbd5e1' },
                      angularaxis: { gridcolor: '#cbd5e1' },
                    },
                  }}
                />
              </Panel>
            )}

            {result.cross_tab && (
              <Panel title={`Cross-Segment Heatmap (${segmentCol} × ${secondaryCol})`} className="lg:col-span-6">
                <PlotlyChart
                  height={360}
                  data={[
                    {
                      type: 'heatmap',
                      z: result.cross_tab.values,
                      x: result.cross_tab.cols,
                      y: result.cross_tab.rows,
                      colorscale: 'YlGnBu',
                      text: result.cross_tab.values.map((row) => row.map((v) => v.toFixed(1))),
                      texttemplate: '%{text}',
                    },
                  ]}
                  layout={{ margin: { t: 25, r: 20, b: 50, l: 110 } }}
                />
              </Panel>
            )}
          </div>

          <Panel title="Segment Benchmark Scorecard">
            <div className="overflow-x-auto rounded-xl border border-slate-200">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-100 text-slate-600">
                  <tr>
                    <th className="px-3 py-2.5 font-semibold">Segment</th>
                    <th className="px-3 py-2.5 font-semibold">Count (Share)</th>
                    {result.metrics.map((m) => (
                      <th key={m} className="px-3 py-2.5 font-semibold">
                        {m} ({result.agg})
                      </th>
                    ))}
                    <th className="px-3 py-2.5 font-semibold">{result.primary_metric} Share %</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200 bg-white">
                  {result.summary_rows.map((r) => (
                    <tr key={r.segment} className="hover:bg-slate-50">
                      <td className="px-3 py-2 font-semibold text-slate-900">{r.segment}</td>
                      <td className="px-3 py-2 text-slate-600">
                        {r.count.toLocaleString()} ({r.row_share_pct}%)
                      </td>
                      {result.metrics.map((m) => (
                        <td key={m} className="px-3 py-2 font-mono text-indigo-700">
                          {Number(r[m]).toLocaleString(undefined, { maximumFractionDigits: 2 })}
                        </td>
                      ))}
                      <td className="px-3 py-2 font-semibold text-emerald-600">{r.primary_share_pct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </>
      )}
    </div>
  );
};
