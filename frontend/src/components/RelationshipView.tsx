import React, { useEffect, useState } from 'react';
import { Play } from 'lucide-react';
import { api } from '../api';
import type { ActiveDatasetPayload, RelationshipResult } from '../types';
import { ErrorAlert, InsightBanner, LoadingOverlay, Panel, SelectField } from './UI';
import { PlotlyChart } from './PlotlyChart';

export const RelationshipView: React.FC<{ dataset: ActiveDatasetPayload }> = ({ dataset }) => {
  const profile = dataset.profile!;
  const numCols = profile.roles.numeric;
  const catCols = profile.roles.categorical;

  const [targetCol, setTargetCol] = useState(profile.recommended.target_col || numCols[numCols.length - 1] || '');
  const [method, setMethod] = useState('pearson');
  const [xCol, setXCol] = useState(numCols[0] || '');
  const [yCol, setYCol] = useState(numCols[1] || numCols[0] || '');
  const [colorCol, setColorCol] = useState(catCols[0] || '');
  const [result, setResult] = useState<RelationshipResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runAnalysis = async () => {
    if (numCols.length < 2) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.computeRelationships({
        dataset_id: dataset.dataset_id || undefined,
        target_col: targetCol || undefined,
        method,
        x_col: xCol || undefined,
        y_col: yCol || undefined,
        color_col: colorCol || undefined,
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
        title="Relationship Performance & Feature Driver Controls"
        subtitle="Explore correlation matrices, OLS regression fits, Mutual Information, and Random Forest driver importance"
        right={
          <button
            onClick={runAnalysis}
            disabled={loading}
            className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            Analyze Relationships
          </button>
        }
      >
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <SelectField
            label="Target Outcome (Drivers)"
            value={targetCol}
            onChange={setTargetCol}
            options={numCols.map((c) => ({ label: c, value: c }))}
          />
          <SelectField
            label="Correlation Method"
            value={method}
            onChange={setMethod}
            options={[
              { label: 'Pearson (Linear)', value: 'pearson' },
              { label: 'Spearman (Rank)', value: 'spearman' },
              { label: 'Kendall Tau', value: 'kendall' },
            ]}
          />
          <SelectField
            label="Scatter X-Axis"
            value={xCol}
            onChange={setXCol}
            options={numCols.map((c) => ({ label: c, value: c }))}
          />
          <SelectField
            label="Scatter Y-Axis"
            value={yCol}
            onChange={setYCol}
            options={numCols.map((c) => ({ label: c, value: c }))}
          />
          <SelectField
            label="Color By Segment"
            value={colorCol}
            onChange={setColorCol}
            options={[{ label: '(None)', value: '' }, ...catCols.map((c) => ({ label: c, value: c }))]}
          />
        </div>
      </Panel>

      <ErrorAlert message={error} />
      {loading && <LoadingOverlay label="Computing correlation matrices & ML driver importances..." />}

      {result && !loading && (
        <>
          <InsightBanner insights={result.insights} title="Relationship & Driver Synthesis" />

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <Panel title={`Correlation Matrix (${result.method.toUpperCase()})`} className="lg:col-span-6">
              <PlotlyChart
                height={390}
                data={[
                  {
                    type: 'heatmap',
                    z: result.correlation_matrix,
                    x: result.columns,
                    y: result.columns,
                    zmin: -1,
                    zmax: 1,
                    colorscale: [
                      [0, '#e11d48'],
                      [0.5, '#f8fafc'],
                      [1, '#059669'],
                    ],
                    text: result.correlation_matrix.map((row) => row.map((v) => v.toFixed(2))),
                    texttemplate: '%{text}',
                    textfont: { size: 10 },
                  },
                ]}
                layout={{ margin: { t: 25, r: 20, b: 80, l: 105 } }}
              />
            </Panel>

            <Panel
              title={`Scatter & OLS Regression: ${result.scatter.x_col} vs ${result.scatter.y_col}`}
              subtitle={`R² = ${result.scatter.regression.r_squared.toFixed(3)} · Slope = ${result.scatter.regression.slope.toFixed(3)}`}
              className="lg:col-span-6"
            >
              {(() => {
                const sc = result.scatter;
                const traces: any[] = [];
                if (sc.color && sc.color_col) {
                  const groups = Array.from(new Set(sc.color)).slice(0, 8);
                  groups.forEach((g) => {
                    const idxs = sc.color!.map((c, i) => (c === g ? i : -1)).filter((i) => i >= 0);
                    traces.push({
                      type: 'scatter',
                      mode: 'markers',
                      name: g,
                      x: idxs.map((i) => sc.x[i]),
                      y: idxs.map((i) => sc.y[i]),
                      marker: { size: 6, opacity: 0.72 },
                    });
                  });
                } else {
                  traces.push({
                    type: 'scatter',
                    mode: 'markers',
                    name: 'Observations',
                    x: sc.x,
                    y: sc.y,
                    marker: { size: 6, color: '#0284c7', opacity: 0.7 },
                  });
                }
                traces.push({
                  type: 'scatter',
                  mode: 'lines',
                  name: `OLS Fit (R²=${sc.regression.r_squared.toFixed(2)})`,
                  x: sc.regression.x_line,
                  y: sc.regression.y_line,
                  line: { color: '#d97706', width: 2.5 },
                });
                return (
                  <PlotlyChart
                    height={390}
                    data={traces}
                    layout={{ xaxis: { title: sc.x_col }, yaxis: { title: sc.y_col } }}
                  />
                );
              })()}
            </Panel>

            <Panel
              title={`Key Feature Drivers of '${result.target_col}'`}
              subtitle="Random Forest Nonlinear Importance vs Mutual Information"
              className="lg:col-span-7"
            >
              <PlotlyChart
                height={340}
                data={[
                  {
                    type: 'bar',
                    name: 'RF Importance (%)',
                    x: result.drivers.map((d) => d.feature),
                    y: result.drivers.map((d) => d.rf_importance),
                    marker: { color: '#4f46e5' },
                  },
                  {
                    type: 'bar',
                    name: 'Mutual Info (%)',
                    x: result.drivers.map((d) => d.feature),
                    y: result.drivers.map((d) => d.mutual_info_pct),
                    marker: { color: '#0891b2' },
                  },
                ]}
                layout={{ barmode: 'group', yaxis: { title: 'Relative Importance (%)' } }}
              />
            </Panel>

            <Panel title="Driver & Correlation Scorecard" className="lg:col-span-5">
              <div className="max-h-80 overflow-auto rounded-xl border border-slate-200">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-slate-100 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Feature</th>
                      <th className="px-3 py-2 font-semibold">RF Imp %</th>
                      <th className="px-3 py-2 font-semibold">Std Beta</th>
                      <th className="px-3 py-2 font-semibold">Corr (r)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 bg-white">
                    {result.drivers.map((d) => (
                      <tr key={d.feature} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-mono text-slate-900">{d.feature}</td>
                        <td className="px-3 py-2 font-semibold text-indigo-700">{d.rf_importance}%</td>
                        <td className="px-3 py-2 font-mono text-slate-700">{d.linear_beta.toFixed(3)}</td>
                        <td className={`px-3 py-2 font-mono font-medium ${d.correlation >= 0 ? 'text-emerald-600' : 'text-rose-600'}`}>
                          {d.correlation >= 0 ? '+' : ''}
                          {d.correlation.toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          </div>
        </>
      )}
    </div>
  );
};
