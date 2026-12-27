import React, { useEffect, useState } from 'react';
import { Play } from 'lucide-react';
import { api } from '../api';
import type { ActiveDatasetPayload, TrendAnomalyResult } from '../types';
import { ErrorAlert, InsightBanner, KpiCard, LoadingOverlay, Panel, SelectField } from './UI';
import { PlotlyChart } from './PlotlyChart';

export const TrendsAnomaliesView: React.FC<{ dataset: ActiveDatasetPayload }> = ({ dataset }) => {
  const profile = dataset.profile!;
  const allCols = profile.column_details.map((c) => c.name);
  const dtCols = profile.roles.datetime.length ? profile.roles.datetime : allCols;
  const numCols = profile.roles.numeric;

  const [dateCol, setDateCol] = useState(profile.recommended.datetime_col || dtCols[0] || '');
  const [targetCol, setTargetCol] = useState(profile.recommended.target_col || numCols[0] || '');
  const [granularity, setGranularity] = useState('D');
  const [agg, setAgg] = useState('sum');
  const [method, setMethod] = useState('zscore');
  const [sensitivity, setSensitivity] = useState(2.5);
  const [rollingWindow, setRollingWindow] = useState(7);
  const [result, setResult] = useState<TrendAnomalyResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runAnalysis = async () => {
    if (!dateCol || !targetCol) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.computeTrendsAnomalies({
        dataset_id: dataset.dataset_id || undefined,
        date_col: dateCol,
        target_col: targetCol,
        granularity,
        agg,
        method,
        sensitivity,
        rolling_window: rollingWindow,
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
        title="Trends & Anomaly Detection Controls"
        subtitle="Detect spikes, structural drops, and multivariate outliers with Z-Score, Rolling MAD, or Isolation Forest"
        right={
          <button
            onClick={runAnalysis}
            disabled={loading}
            className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            Run Detection
          </button>
        }
      >
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          <SelectField
            label="Date Column"
            value={dateCol}
            onChange={setDateCol}
            options={dtCols.map((c) => ({ label: c, value: c }))}
          />
          <SelectField
            label="Target Metric"
            value={targetCol}
            onChange={setTargetCol}
            options={numCols.map((c) => ({ label: c, value: c }))}
          />
          <SelectField
            label="Granularity"
            value={granularity}
            onChange={setGranularity}
            options={[
              { label: 'Daily', value: 'D' },
              { label: 'Weekly', value: 'W' },
              { label: 'Monthly', value: 'M' },
              { label: 'Hourly', value: 'H' },
            ]}
          />
          <SelectField
            label="Aggregation"
            value={agg}
            onChange={setAgg}
            options={[
              { label: 'Sum', value: 'sum' },
              { label: 'Mean', value: 'mean' },
              { label: 'Median', value: 'median' },
              { label: 'Count', value: 'count' },
            ]}
          />
          <SelectField
            label="Anomaly Detector"
            value={method}
            onChange={setMethod}
            options={[
              { label: 'Rolling Z-Score', value: 'zscore' },
              { label: 'Robust MAD / IQR', value: 'iqr_mad' },
              { label: 'Isolation Forest (ML)', value: 'isolation_forest' },
            ]}
          />
          <label className="flex flex-col gap-1 text-xs">
            <span className="font-medium text-slate-600">Threshold ({sensitivity}σ) / Window ({rollingWindow})</span>
            <div className="flex items-center gap-2 pt-1">
              <input
                type="range"
                min={1.5}
                max={4.0}
                step={0.1}
                value={sensitivity}
                onChange={(e) => setSensitivity(Number(e.target.value))}
                className="w-full accent-indigo-600"
              />
              <input
                type="number"
                min={3}
                max={60}
                value={rollingWindow}
                onChange={(e) => setRollingWindow(Number(e.target.value))}
                className="w-14 rounded border border-slate-300 bg-white px-1.5 py-1 text-xs text-slate-900"
              />
            </div>
          </label>
        </div>
      </Panel>

      <ErrorAlert message={error} />
      {loading && <LoadingOverlay label="Scanning time series for structural trends & anomalies..." />}

      {result && !loading && (
        <>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-5">
            <KpiCard label="Trend Direction" value={result.summary.trend_direction} sub={`R² = ${result.summary.r_squared.toFixed(2)}`} accent="indigo" />
            <KpiCard
              label="Half-over-Half Growth"
              value={`${result.summary.half_growth_pct >= 0 ? '+' : ''}${result.summary.half_growth_pct}%`}
              accent={result.summary.half_growth_pct >= 0 ? 'emerald' : 'rose'}
            />
            <KpiCard label="Anomalies Flagged" value={result.summary.anomaly_count} sub={`of ${result.summary.points} periods`} accent="rose" />
            <KpiCard label="Period Mean" value={result.summary.mean.toLocaleString(undefined, { maximumFractionDigits: 2 })} sub={`σ = ${result.summary.std.toLocaleString(undefined, { maximumFractionDigits: 2 })}`} accent="cyan" />
            <KpiCard label="Peak Observed" value={result.summary.max.toLocaleString(undefined, { maximumFractionDigits: 2 })} sub={`Min: ${result.summary.min.toLocaleString(undefined, { maximumFractionDigits: 2 })}`} accent="amber" />
          </div>

          <InsightBanner insights={result.insights} title="Trend & Anomaly Diagnostics" />

          <Panel title={`${targetCol} Time Series with Control Bands & Anomaly Markers`}>
            <PlotlyChart
              height={420}
              data={[
                {
                  type: 'scatter',
                  mode: 'lines',
                  name: 'Upper Band',
                  x: result.dates,
                  y: result.upper_band,
                  line: { width: 0 },
                  showlegend: false,
                  hoverinfo: 'skip',
                },
                {
                  type: 'scatter',
                  mode: 'lines',
                  name: 'Expected Control Band',
                  x: result.dates,
                  y: result.lower_band,
                  fill: 'tonexty',
                  fillcolor: 'rgba(79, 70, 229, 0.10)',
                  line: { width: 0 },
                },
                {
                  type: 'scatter',
                  mode: 'lines',
                  name: 'Actual',
                  x: result.dates,
                  y: result.values,
                  line: { color: '#0284c7', width: 2 },
                },
                {
                  type: 'scatter',
                  mode: 'lines',
                  name: 'Rolling Baseline',
                  x: result.dates,
                  y: result.rolling_mean,
                  line: { color: '#6366f1', width: 2, dash: 'dot' },
                },
                {
                  type: 'scatter',
                  mode: 'lines',
                  name: 'Linear Trend',
                  x: result.dates,
                  y: result.trend_line,
                  line: { color: '#059669', width: 1.5, dash: 'dash' },
                },
                {
                  type: 'scatter',
                  mode: 'markers',
                  name: 'Detected Anomalies',
                  x: result.anomalies.map((a) => a.date),
                  y: result.anomalies.map((a) => a.value),
                  marker: {
                    color: '#e11d48',
                    size: 10,
                    symbol: 'diamond',
                    line: { color: '#ffffff', width: 1.5 },
                  },
                },
              ]}
              layout={{
                yaxis: { title: targetCol },
                xaxis: { title: dateCol },
              }}
            />
          </Panel>

          <Panel title="Flagged Anomaly Events" subtitle="Sorted by anomaly severity score">
            {result.anomalies.length === 0 ? (
              <div className="py-6 text-center text-xs text-slate-500">
                No anomalies detected at current threshold ({sensitivity}σ). Lower threshold to increase sensitivity.
              </div>
            ) : (
              <div className="max-h-72 overflow-auto rounded-xl border border-slate-200">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-slate-100 text-slate-600">
                    <tr>
                      <th className="px-3 py-2.5 font-semibold">Date</th>
                      <th className="px-3 py-2.5 font-semibold">Type</th>
                      <th className="px-3 py-2.5 font-semibold">Observed</th>
                      <th className="px-3 py-2.5 font-semibold">Expected Baseline</th>
                      <th className="px-3 py-2.5 font-semibold">Deviation %</th>
                      <th className="px-3 py-2.5 font-semibold">Anomaly Score</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 bg-white">
                    {result.anomalies.map((a, idx) => (
                      <tr key={idx} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-mono text-slate-900">{a.date.slice(0, 10)}</td>
                        <td className="px-3 py-2">
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                              a.direction === 'Spike'
                                ? 'bg-amber-100 text-amber-800'
                                : 'bg-rose-100 text-rose-800'
                            }`}
                          >
                            {a.direction}
                          </span>
                        </td>
                        <td className="px-3 py-2 font-semibold text-slate-900">{a.value.toLocaleString()}</td>
                        <td className="px-3 py-2 text-slate-500">{a.expected.toLocaleString()}</td>
                        <td className={`px-3 py-2 font-medium ${a.deviation_pct >= 0 ? 'text-emerald-600' : 'text-rose-600'}`}>
                          {a.deviation_pct >= 0 ? '+' : ''}
                          {a.deviation_pct}%
                        </td>
                        <td className="px-3 py-2 font-mono text-indigo-600">{a.score.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Panel>
        </>
      )}
    </div>
  );
};
