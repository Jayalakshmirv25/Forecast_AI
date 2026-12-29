import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Calendar,
  CheckCircle2,
  Database,
  Download,
  GitBranch,
  Link2,
  Play,
  Rocket,
  ShieldCheck,
  SlidersHorizontal,
} from 'lucide-react';
import { api } from '../api';
import type {
  ActiveDatasetPayload,
  SegmentRelationshipSchemaInspect,
  UnifiedSegmentRelationshipResult,
} from '../types';
import { ErrorAlert, KpiCard, LoadingOverlay, Panel, SelectField } from './UI';
import { PlotlyChart } from './PlotlyChart';

const DATE_PRESETS = [
  { label: 'All Time', value: 'all' },
  { label: 'Last 30 Days', value: 'last_30d' },
  { label: 'Last 3 Months', value: 'last_90d' },
  { label: 'Last 6 Months', value: 'last_180d' },
  { label: 'Last 12 Months', value: 'last_365d' },
  { label: 'Custom Range', value: 'custom' },
];

export const RelationshipView: React.FC<{ dataset: ActiveDatasetPayload }> = ({ dataset }) => {
  const [schema, setSchema] = useState<SegmentRelationshipSchemaInspect | null>(null);
  const [result, setResult] = useState<UnifiedSegmentRelationshipResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Mapping & Controls
  const [segmentCol, setSegmentCol] = useState('');
  const [metricCol, setMetricCol] = useState('');
  const [dateCol, setDateCol] = useState('');
  const [statusCol, setStatusCol] = useState('');
  const [positiveValue, setPositiveValue] = useState('');
  const [unitCol, setUnitCol] = useState('');

  const [corrMethod, setCorrMethod] = useState('pearson');
  const [xCol, setXCol] = useState('');
  const [yCol, setYCol] = useState('');
  const [datePreset, setDatePreset] = useState('all');
  const [dateStart, setDateStart] = useState('');
  const [dateEnd, setDateEnd] = useState('');
  const [dimFilters, setDimFilters] = useState<Record<string, string[]>>({});
  const [deduplicate, setDeduplicate] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    setDimFilters({});

    api
      .inspectSegmentRelationshipSchema(dataset.dataset_id || undefined)
      .then((insp) => {
        if (!active) return;
        setSchema(insp);
        const r = insp.recommended;
        setSegmentCol(r.segment_col || insp.all_columns[0] || '');
        setMetricCol(r.metric_col || '');
        setDateCol(r.date_col || '');
        setStatusCol(r.status_col || '');
        setPositiveValue(r.positive_value || '');
        setUnitCol(r.unit_col || '');
        setXCol(r.x_col || '');
        setYCol(r.y_col || '');
        setDateStart(insp.date_bounds?.min || '');
        setDateEnd(insp.date_bounds?.max || '');
        setDatePreset('all');

        const seg = r.segment_col || insp.all_columns[0] || '';
        if (seg) {
          return runEvaluation({
            segment_col: seg,
            metric_col: r.metric_col || null,
            date_col: r.date_col || null,
            status_col: r.status_col || null,
            positive_value: r.positive_value || null,
            unit_col: r.unit_col || null,
            x_col: r.x_col || null,
            y_col: r.y_col || null,
            corr_method: 'pearson',
            date_preset: 'all',
            filters: {},
          });
        } else {
          setLoading(false);
        }
      })
      .catch((e: any) => {
        if (active) {
          setError(e.message);
          setLoading(false);
        }
      });

    return () => {
      active = false;
    };
  }, [dataset.dataset_id]);

  const runEvaluation = async (overrides?: Record<string, any>) => {
    const segC = overrides?.segment_col ?? segmentCol;
    if (!segC) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);

    try {
      const res = await api.evaluateSegmentRelationship({
        dataset_id: dataset.dataset_id || undefined,
        segment_col: segC,
        metric_col: (overrides?.metric_col !== undefined ? overrides.metric_col : metricCol) || null,
        date_col: (overrides?.date_col !== undefined ? overrides.date_col : dateCol) || null,
        status_col: (overrides?.status_col !== undefined ? overrides.status_col : statusCol) || null,
        positive_value: (overrides?.positive_value !== undefined ? overrides.positive_value : positiveValue) || null,
        unit_col: (overrides?.unit_col !== undefined ? overrides.unit_col : unitCol) || null,
        corr_method: overrides?.corr_method ?? corrMethod,
        x_col: (overrides?.x_col !== undefined ? overrides.x_col : xCol) || null,
        y_col: (overrides?.y_col !== undefined ? overrides.y_col : yCol) || null,
        date_preset: overrides?.date_preset ?? datePreset,
        date_start: (overrides?.date_preset ?? datePreset) === 'custom' ? dateStart || null : null,
        date_end: (overrides?.date_preset ?? datePreset) === 'custom' ? dateEnd || null : null,
        filters: overrides?.filters ?? { dimensions: dimFilters },
        deduplicate: overrides?.deduplicate ?? deduplicate,
      });
      setResult(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const toggleDimFilter = (col: string, val: string) => {
    setDimFilters((prev) => {
      const cur = prev[col] || [];
      const next = cur.includes(val) ? cur.filter((x) => x !== val) : [...cur, val];
      return { ...prev, [col]: next };
    });
  };

  const activeFilterCount = Object.values(dimFilters).reduce((a, arr) => a + arr.length, 0);

  const exportReport = () => {
    if (!result) return;
    const lines = [
      `# Forecast AI — Relationship Performance Report`,
      `# Dataset: ${dataset.name} | Correlation Method: ${result.relationships.method.toUpperCase()}`,
      `# Strongest Pair: ${result.kpis.strongest_pair_label ?? 'N/A'} (r = ${result.kpis.strongest_correlation ?? 'N/A'})`,
      '',
      'var_a,var_b,correlation,abs_correlation,p_value',
      ...result.relationships.top_pairs.map((p) => `${p.var_a},${p.var_b},${p.correlation},${p.abs_correlation},${p.p_value ?? ''}`),
    ];
    if (result.relationships.drivers.length > 0) {
      lines.push('', 'feature,rf_importance_pct,mutual_info_pct,linear_beta,correlation');
      result.relationships.drivers.forEach((d) => {
        lines.push(`${d.feature},${d.rf_importance},${d.mutual_info_pct},${d.linear_beta},${d.correlation}`);
      });
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `relationship_performance_${dataset.name || 'export'}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const allCols = schema?.all_columns || [];
  const statusChoices = statusCol && schema?.status_values[statusCol] ? schema.status_values[statusCol] : [];
  const rel = result?.relationships;
  const topDriver = rel?.drivers[0];

  return (
    <div className="space-y-5">
      {/* ==================== TOP BAR ==================== */}
      <div className="enterprise-card flex flex-wrap items-center justify-between gap-3 rounded-2xl px-5 py-3.5">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-800">
            <Database className="h-3.5 w-3.5 text-blue-600" />
            <span>{dataset.name}</span>
          </div>

          <select
            value={corrMethod}
            onChange={(e) => {
              setCorrMethod(e.target.value);
              runEvaluation({ corr_method: e.target.value });
            }}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 outline-none focus:border-blue-600"
          >
            <option value="pearson">Pearson Correlation</option>
            <option value="spearman">Spearman Rank</option>
            <option value="kendall">Kendall Tau</option>
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs">
            <Calendar className="h-3.5 w-3.5 text-slate-500" />
            <select
              value={datePreset}
              onChange={(e) => {
                const v = e.target.value;
                setDatePreset(v);
                if (v !== 'custom') {
                  runEvaluation({ date_preset: v });
                } else {
                  setShowAdvanced(true);
                }
              }}
              className="bg-transparent font-semibold text-slate-800 outline-none"
            >
              {DATE_PRESETS.map((p) => (
                <option key={p.value} value={p.value}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>

          <button
            onClick={() => setShowAdvanced(!showAdvanced)}
            className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
              showAdvanced || activeFilterCount > 0
                ? 'border-blue-500 bg-blue-50 text-blue-700'
                : 'border-slate-300 bg-white text-slate-700 hover:border-slate-400'
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Advanced Options
            {activeFilterCount > 0 && (
              <span className="rounded-full bg-blue-600 px-1.5 text-[10px] text-white">{activeFilterCount}</span>
            )}
          </button>

          <button
            onClick={exportReport}
            disabled={!result}
            className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs transition hover:bg-blue-700 disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            Export Report
          </button>
        </div>
      </div>

      {/* ==================== ADVANCED OPTIONS ==================== */}
      {showAdvanced && schema && (
        <Panel
          title="Relationship Mapping & Slice Filters"
          subtitle="Select variables for correlation, scatter regression, segment coloring, and filtering"
          right={
            <button
              onClick={() => runEvaluation()}
              disabled={loading}
              className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700"
            >
              <Play className="h-3.5 w-3.5" />
              Analyze Relationships
            </button>
          }
        >
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
            <SelectField
              label="Scatter X-Axis"
              value={xCol}
              onChange={setXCol}
              options={[
                { label: '(Auto Strongest)', value: '' },
                ...(statusCol ? [{ label: 'Pass Rate', value: '__pass_rate__' }] : []),
                ...schema.candidates.numeric.map((c) => ({ label: c, value: c })),
              ]}
            />
            <SelectField
              label="Scatter Y-Axis"
              value={yCol}
              onChange={setYCol}
              options={[
                { label: '(Auto Strongest)', value: '' },
                ...(statusCol ? [{ label: 'Pass Rate', value: '__pass_rate__' }] : []),
                ...schema.candidates.numeric.map((c) => ({ label: c, value: c })),
              ]}
            />
            <SelectField
              label="Color / Group By"
              value={segmentCol}
              onChange={setSegmentCol}
              options={allCols.map((c) => ({ label: c, value: c }))}
            />
            <SelectField
              label="Status Column (Rate)"
              value={statusCol}
              onChange={(v) => {
                setStatusCol(v);
                setPositiveValue((schema.status_values[v] || [])[0] || '');
              }}
              options={[{ label: '(None)', value: '' }, ...allCols.map((c) => ({ label: c, value: c }))]}
            />
            {statusCol ? (
              <SelectField
                label="Positive / Pass Label"
                value={positiveValue}
                onChange={setPositiveValue}
                options={
                  statusChoices.length > 0
                    ? statusChoices.map((v) => ({ label: v, value: v }))
                    : [{ label: positiveValue || 'Pass', value: positiveValue || 'Pass' }]
                }
              />
            ) : (
              <SelectField
                label="Unit Column (Optional)"
                value={unitCol}
                onChange={setUnitCol}
                options={[{ label: '(None)', value: '' }, ...allCols.map((c) => ({ label: c, value: c }))]}
              />
            )}
          </div>

          {datePreset === 'custom' && (
            <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-4">
              <label className="flex flex-col gap-1 text-xs">
                <span className="font-semibold text-slate-600">Custom Start Date</span>
                <input
                  type="date"
                  value={dateStart}
                  onChange={(e) => setDateStart(e.target.value)}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
                />
              </label>
              <label className="flex flex-col gap-1 text-xs">
                <span className="font-semibold text-slate-600">Custom End Date</span>
                <input
                  type="date"
                  value={dateEnd}
                  onChange={(e) => setDateEnd(e.target.value)}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
                />
              </label>
            </div>
          )}

          {Object.keys(schema.filter_facets).length > 0 && (
            <div className="mt-4 grid grid-cols-1 gap-3 border-t border-slate-100 pt-3 md:grid-cols-2 lg:grid-cols-3">
              {Object.entries(schema.filter_facets).map(([col, vals]) => (
                <div key={col} className="rounded-xl border border-slate-200 bg-slate-50/70 p-3">
                  <div className="mb-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-600">{col}</div>
                  <div className="flex max-h-24 flex-wrap gap-1.5 overflow-y-auto">
                    {vals.map((v) => {
                      const active = (dimFilters[col] || []).includes(v);
                      return (
                        <button
                          key={v}
                          type="button"
                          onClick={() => toggleDimFilter(col, v)}
                          className={`rounded-md border px-2 py-0.5 text-[11px] font-medium transition ${
                            active
                              ? 'border-blue-600 bg-blue-600 text-white'
                              : 'border-slate-300 bg-white text-slate-700 hover:border-blue-400'
                          }`}
                        >
                          {v}
                        </button>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3 text-xs">
            <label className="flex items-center gap-2 font-medium text-slate-700">
              <input
                type="checkbox"
                checked={deduplicate}
                onChange={(e) => setDeduplicate(e.target.checked)}
                className="h-4 w-4 rounded accent-blue-600"
              />
              Deduplicate records before computing correlations
            </label>
            <button
              type="button"
              onClick={() => {
                setDimFilters({});
                setDatePreset('all');
                runEvaluation({ date_preset: 'all', filters: {} });
              }}
              className="text-xs font-semibold text-blue-600 hover:underline"
            >
              Reset Filters
            </button>
          </div>
        </Panel>
      )}

      <ErrorAlert message={error} />
      {loading && <LoadingOverlay label="Computing correlation matrices, OLS fits & Random Forest drivers..." />}

      {result && !loading && (
        <>
          {result.data_quality.unit_warning && (
            <div className="flex items-center gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-900">
              <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
              <span>{result.data_quality.unit_warning}</span>
            </div>
          )}

          {/* ==================== 4 KPI CARDS ==================== */}
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <KpiCard
              label="Strongest Correlation"
              value={result.kpis.strongest_correlation !== null ? result.kpis.strongest_correlation.toFixed(2) : 'N/A'}
              sub={result.kpis.strongest_pair_label || 'Need ≥ 2 numeric metrics'}
              accent="indigo"
              icon={<Link2 className="h-4 w-4" />}
            />
            <KpiCard
              label="OLS Fit (R²)"
              value={rel?.scatter ? rel.scatter.regression.r_squared.toFixed(3) : 'N/A'}
              sub={rel?.scatter ? `${rel.scatter.x_col} vs ${rel.scatter.y_col}` : 'No scatter pair'}
              accent="cyan"
              icon={<Activity className="h-4 w-4" />}
            />
            <KpiCard
              label="Top Feature Driver"
              value={topDriver ? topDriver.feature : 'N/A'}
              sub={topDriver ? `${topDriver.rf_importance}% RF importance` : 'Need ≥ 15 rows'}
              accent="emerald"
              icon={<GitBranch className="h-4 w-4" />}
            />
            <KpiCard
              label="Data Health"
              value={`${result.kpis.data_health_pct}%`}
              sub={`${result.kpis.total_records.toLocaleString()} records analyzed`}
              accent="amber"
              icon={<ShieldCheck className="h-4 w-4" />}
            />
          </div>

          {rel?.available ? (
            <>
              {/* ==================== ROW 1: CORRELATION HEATMAP + SCATTER OLS ==================== */}
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                <Panel
                  title={`Correlation Heatmap (${rel.method.toUpperCase()})`}
                  subtitle="Linear/rank dependency strength (-1 to +1)"
                  className="lg:col-span-6"
                >
                  <PlotlyChart
                    height={360}
                    data={[
                      {
                        type: 'heatmap',
                        z: rel.correlation_matrix,
                        x: rel.columns,
                        y: rel.columns,
                        zmin: -1,
                        zmax: 1,
                        colorscale: [
                          [0, '#DC2626'],
                          [0.5, '#F8FAFC'],
                          [1, '#2563EB'],
                        ],
                        text: rel.correlation_matrix.map((row) => row.map((v) => v.toFixed(2))),
                        texttemplate: '%{text}',
                        textfont: { size: 10 },
                      },
                    ]}
                    layout={{ margin: { t: 20, r: 16, b: 74, l: 96 }, xaxis: { tickangle: -25 } }}
                  />
                </Panel>

                <Panel
                  title={
                    rel.scatter
                      ? `Scatter & OLS Regression: ${rel.scatter.x_col} vs ${rel.scatter.y_col}`
                      : 'Scatter & OLS Regression'
                  }
                  subtitle={
                    rel.scatter
                      ? `r = ${rel.scatter.regression.r.toFixed(2)} · R² = ${rel.scatter.regression.r_squared.toFixed(3)} · slope = ${rel.scatter.regression.slope.toFixed(3)}${rel.scatter.note ? ` (${rel.scatter.note})` : ''}`
                      : 'Select two variables to visualize'
                  }
                  className="lg:col-span-6"
                >
                  {rel.scatter ? (
                    <PlotlyChart
                      height={360}
                      data={[
                        {
                          type: 'scatter',
                          mode: 'markers',
                          name: 'Observations',
                          x: rel.scatter.x,
                          y: rel.scatter.y,
                          text: rel.scatter.segment,
                          marker: { size: 7, color: '#2563EB', opacity: 0.72 },
                        },
                        {
                          type: 'scatter',
                          mode: 'lines',
                          name: `OLS Fit (R²=${rel.scatter.regression.r_squared.toFixed(2)})`,
                          x: rel.scatter.regression.x_line,
                          y: rel.scatter.regression.y_line,
                          line: { color: '#0F172A', width: 2.5 },
                        },
                      ]}
                      layout={{
                        margin: { t: 22, r: 18, b: 46, l: 54 },
                        xaxis: { title: rel.scatter.x_col },
                        yaxis: { title: rel.scatter.y_col },
                      }}
                    />
                  ) : (
                    <div className="flex h-[360px] items-center justify-center text-xs text-slate-400">
                      Insufficient paired observations for regression plot.
                    </div>
                  )}
                </Panel>
              </div>

              {/* ==================== ROW 2: DRIVERS + TOP PAIRS TABLE ==================== */}
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                <Panel
                  title="Feature Driver Importance"
                  subtitle="Random Forest nonlinear importance vs Mutual Information (%)"
                  className="lg:col-span-6"
                >
                  {rel.drivers.length > 0 ? (
                    <PlotlyChart
                      height={310}
                      data={[
                        {
                          type: 'bar',
                          name: 'RF Importance %',
                          x: rel.drivers.map((d) => d.feature),
                          y: rel.drivers.map((d) => d.rf_importance),
                          marker: { color: '#2563EB' },
                        },
                        {
                          type: 'bar',
                          name: 'Mutual Info %',
                          x: rel.drivers.map((d) => d.feature),
                          y: rel.drivers.map((d) => d.mutual_info_pct),
                          marker: { color: '#0D9488' },
                        },
                      ]}
                      layout={{ barmode: 'group', margin: { t: 20, r: 14, b: 56, l: 48 }, yaxis: { title: 'Importance %' } }}
                    />
                  ) : (
                    <div className="flex h-[300px] items-center justify-center text-xs text-slate-400">
                      N/A — Need at least 15 paired rows to fit feature driver models.
                    </div>
                  )}
                </Panel>

                <Panel title="Correlation Pairs Scorecard" subtitle="Ranked by absolute strength (p-values included)" className="lg:col-span-6">
                  <div className="max-h-[310px] overflow-auto rounded-xl border border-slate-200">
                    <table className="w-full text-left text-xs">
                      <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase text-slate-600">
                        <tr>
                          <th className="px-3 py-2.5">Variable Pair</th>
                          <th className="px-3 py-2.5 text-right">r</th>
                          <th className="px-3 py-2.5 text-center">Strength</th>
                          <th className="px-3 py-2.5 text-right">p-value</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 bg-white">
                        {rel.top_pairs.map((p, idx) => {
                          const absR = p.abs_correlation;
                          const label = absR >= 0.65 ? 'Strong' : absR >= 0.35 ? 'Moderate' : 'Weak';
                          const badge =
                            absR >= 0.65
                              ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                              : absR >= 0.35
                              ? 'bg-amber-50 text-amber-800 border-amber-200'
                              : 'bg-slate-100 text-slate-600 border-slate-200';
                          return (
                            <tr key={idx} className="hover:bg-slate-50">
                              <td className="px-3 py-2 font-medium text-slate-800">
                                {p.var_a} ↔ {p.var_b}
                              </td>
                              <td className={`tabular-nums px-3 py-2 text-right font-mono font-bold ${p.correlation >= 0 ? 'text-emerald-600' : 'text-rose-600'}`}>
                                {p.correlation >= 0 ? '+' : ''}
                                {p.correlation.toFixed(3)}
                              </td>
                              <td className="px-3 py-2 text-center">
                                <span className={`inline-block rounded-md border px-2 py-0.5 text-[10px] font-bold ${badge}`}>
                                  {label}
                                </span>
                              </td>
                              <td className="tabular-nums px-3 py-2 text-right font-mono text-slate-500">
                                {p.p_value !== null ? p.p_value.toExponential(1) : 'N/A'}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </Panel>
              </div>
            </>
          ) : (
            <Panel title="Relationship Analysis Unavailable">
              <div className="py-12 text-center text-sm text-slate-500">
                N/A — At least 2 numeric or rate metrics are required to compute correlations, scatter regression, and drivers.
              </div>
            </Panel>
          )}

          {/* ==================== INSIGHTS & ACTIONS ==================== */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <Panel title="Key Relationship Insights" subtitle="Correlations, nonlinearity & drivers" className="lg:col-span-6">
              <div className="space-y-2.5">
                {result.insights.map((line, i) => (
                  <div key={i} className="flex items-start gap-2.5 text-xs leading-relaxed text-slate-700">
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                    <span>{line}</span>
                  </div>
                ))}
              </div>
            </Panel>
            <Panel title="Recommended Actions" subtitle="Leverage leading indicators & drivers" className="lg:col-span-6">
              <div className="flex h-full flex-col justify-between gap-4">
                <div className="space-y-2.5">
                  {result.recommended_actions.map((act, i) => (
                    <div
                      key={i}
                      className="flex items-start gap-2.5 rounded-xl border border-blue-100 bg-blue-50/50 p-2.5 text-xs text-slate-800"
                    >
                      <Rocket className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
                      <span>{act}</span>
                    </div>
                  ))}
                </div>
                <button
                  onClick={exportReport}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-blue-600 px-4 py-2.5 text-xs font-semibold text-white shadow-xs transition hover:bg-blue-700"
                >
                  Generate Relationship Report
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </Panel>
          </div>
        </>
      )}
    </div>
  );
};
