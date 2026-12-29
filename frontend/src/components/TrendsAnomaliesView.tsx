import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Calendar,
  CheckCircle2,
  Database,
  Download,
  Play,
  Rocket,
  ShieldCheck,
  SlidersHorizontal,
  TrendingDown,
  TrendingUp,
  X,
} from 'lucide-react';
import { api } from '../api';
import type {
  ActiveDatasetPayload,
  DynamicTrendResult,
  TrendSchemaInspect,
} from '../types';
import { ErrorAlert, KpiCard, LoadingOverlay, Panel, SelectField } from './UI';
import { PlotlyChart } from './PlotlyChart';

const GRANULARITY_OPTS: { id: 'D' | 'W' | 'M' | 'Q' | 'Y'; label: string }[] = [
  { id: 'D', label: 'Daily' },
  { id: 'W', label: 'Weekly' },
  { id: 'M', label: 'Monthly' },
  { id: 'Q', label: 'Quarterly' },
  { id: 'Y', label: 'Yearly' },
];

const ALGORITHM_OPTS = [
  { label: 'Isolation Forest', value: 'isolation_forest' },
  { label: 'Z-Score', value: 'zscore' },
  { label: 'IQR (Interquartile)', value: 'iqr' },
  { label: 'LOF (Local Outlier)', value: 'lof' },
  { label: 'Rolling Statistical', value: 'rolling_stat' },
];

const SENSITIVITY_OPTS = [
  { label: 'Sensitivity: 80%', value: '80' },
  { label: 'Sensitivity: 85%', value: '85' },
  { label: 'Sensitivity: 90%', value: '90' },
  { label: 'Sensitivity: 95%', value: '95' },
  { label: 'Sensitivity: 98%', value: '98' },
];

const DATE_PRESETS = [
  { label: 'All Time', value: 'all' },
  { label: 'Last 30 Days', value: 'last_30d' },
  { label: 'Last 3 Months', value: 'last_90d' },
  { label: 'Last 6 Months', value: 'last_180d' },
  { label: 'Last 12 Months', value: 'last_365d' },
  { label: 'Custom Range', value: 'custom' },
];

const SEVERITY_BADGE: Record<string, string> = {
  Critical: 'bg-rose-100 text-rose-700 border-rose-200',
  High: 'bg-orange-100 text-orange-700 border-orange-200',
  Medium: 'bg-amber-100 text-amber-800 border-amber-200',
  Low: 'bg-emerald-100 text-emerald-700 border-emerald-200',
};

export const TrendsAnomaliesView: React.FC<{ dataset: ActiveDatasetPayload }> = ({ dataset }) => {
  const [schema, setSchema] = useState<TrendSchemaInspect | null>(null);
  const [result, setResult] = useState<DynamicTrendResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Dynamic Configuration State
  const [dateCol, setDateCol] = useState('');
  const [metric, setMetric] = useState('');
  const [granularity, setGranularity] = useState<'D' | 'W' | 'M' | 'Q' | 'Y'>('W');
  const [agg, setAgg] = useState('mean');
  const [algorithm, setAlgorithm] = useState('isolation_forest');
  const [sensitivityPct, setSensitivityPct] = useState(95);
  const [rollingWindow, setRollingWindow] = useState(5);
  const [decompMode, setDecompMode] = useState<'additive' | 'multiplicative'>('additive');

  const [categoryCol, setCategoryCol] = useState('');
  const [secondaryCol, setSecondaryCol] = useState('');
  const [entityCol, setEntityCol] = useState('');
  const [statusCol, setStatusCol] = useState('');
  const [positiveValue, setPositiveValue] = useState('');
  const [unitCol, setUnitCol] = useState('');

  // Date & Facet Filters
  const [datePreset, setDatePreset] = useState('all');
  const [dateStart, setDateStart] = useState('');
  const [dateEnd, setDateEnd] = useState('');
  const [dimFilters, setDimFilters] = useState<Record<string, string[]>>({});
  const [deduplicate, setDeduplicate] = useState(false);

  // UI Drawers / Modals
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showAllAnomalies, setShowAllAnomalies] = useState(false);
  const [showInsightDetails, setShowInsightDetails] = useState(false);

  // 1. Dynamically inspect active dataset on load / dataset switch
  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    setDimFilters({});
    setShowAllAnomalies(false);

    api
      .inspectTrendSchema(dataset.dataset_id || undefined)
      .then((insp) => {
        if (!active) return;
        setSchema(insp);
        const r = insp.recommended;
        const initGran: 'D' | 'W' | 'M' | 'Q' | 'Y' =
          insp.date_bounds && insp.date_bounds.span_days < 35
            ? 'D'
            : insp.date_bounds && insp.date_bounds.span_days > 450
            ? 'M'
            : 'W';

        setDateCol(r.date_col || '');
        setMetric(r.metric || '__record_count__');
        setGranularity(initGran);
        setCategoryCol(r.category_col || '');
        setSecondaryCol(r.secondary_col || '');
        setEntityCol(r.entity_col || '');
        setStatusCol(r.status_col || '');
        setPositiveValue(r.positive_value || '');
        setUnitCol(r.unit_col || '');
        setDateStart(insp.date_bounds?.min || '');
        setDateEnd(insp.date_bounds?.max || '');
        setDatePreset('all');

        if (r.date_col) {
          return runEvaluation({
            date_col: r.date_col,
            metric: r.metric || '__record_count__',
            granularity: initGran,
            category_col: r.category_col || null,
            secondary_col: r.secondary_col || null,
            entity_col: r.entity_col || null,
            status_col: r.status_col || null,
            positive_value: r.positive_value || null,
            unit_col: r.unit_col || null,
            date_preset: 'all',
            filters: {},
          });
        } else {
          setError('No Date / Timestamp column detected in this dataset. Upload a time-stamped dataset or map a date column in Advanced Options.');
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
    const dCol = overrides?.date_col ?? dateCol;
    const mVal = overrides?.metric ?? metric;
    if (!dCol || !mVal) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);

    const payload = {
      dataset_id: dataset.dataset_id || undefined,
      date_col: dCol,
      metric: mVal,
      granularity: overrides?.granularity ?? granularity,
      agg: overrides?.agg ?? agg,
      algorithm: overrides?.algorithm ?? algorithm,
      sensitivity_pct: overrides?.sensitivity_pct ?? sensitivityPct,
      rolling_window: overrides?.rolling_window ?? rollingWindow,
      decomposition_mode: overrides?.decomposition_mode ?? decompMode,
      category_col: (overrides?.category_col !== undefined ? overrides.category_col : categoryCol) || null,
      secondary_col: (overrides?.secondary_col !== undefined ? overrides.secondary_col : secondaryCol) || null,
      entity_col: (overrides?.entity_col !== undefined ? overrides.entity_col : entityCol) || null,
      status_col: (overrides?.status_col !== undefined ? overrides.status_col : statusCol) || null,
      positive_value: (overrides?.positive_value !== undefined ? overrides.positive_value : positiveValue) || null,
      unit_col: (overrides?.unit_col !== undefined ? overrides.unit_col : unitCol) || null,
      date_preset: overrides?.date_preset ?? datePreset,
      date_start: (overrides?.date_preset ?? datePreset) === 'custom' ? dateStart || null : null,
      date_end: (overrides?.date_preset ?? datePreset) === 'custom' ? dateEnd || null : null,
      filters: overrides?.filters ?? { dimensions: dimFilters },
      deduplicate: overrides?.deduplicate ?? deduplicate,
    };

    try {
      const res = await api.evaluateDynamicTrends(payload);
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

  const exportDetailedReport = () => {
    if (!result) return;
    const lines = [
      `# Forecast AI — Trend & Anomaly Analysis Report`,
      `# Dataset: ${dataset.name} | Metric: ${result.config.primary_label} | Algorithm: ${result.config.algorithm} (${result.config.sensitivity_pct}%)`,
      `# Trend Direction: ${result.kpis.trend_direction} | R^2: ${result.kpis.r_squared} | Anomalies: ${result.kpis.anomalies_detected}/${result.kpis.periods_evaluated} | Data Health: ${result.kpis.data_health_pct}%`,
      '',
      'period,date,value,rolling_baseline,trend_line,lower_band,upper_band,is_anomaly',
      ...result.series.periods.map((p, i) =>
        [
          p,
          result.series.dates[i].slice(0, 10),
          result.series.values[i],
          result.series.rolling_mean[i],
          result.series.trend_line[i],
          result.series.lower_band[i],
          result.series.upper_band[i],
          result.series.is_anomaly[i],
        ].join(',')
      ),
      '',
      'anomaly_date,period,metric,value,expected_range,deviation_pct,score,severity',
      ...result.anomalies.map((a) =>
        [
          a.date.slice(0, 10),
          a.period,
          `"${a.metric}"`,
          a.value,
          `"${a.expected_range}"`,
          a.deviation_pct,
          a.score,
          a.severity,
        ].join(',')
      ),
    ];
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `trend_anomaly_report_${dataset.name || 'export'}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const allCols = schema?.all_columns || [];
  const statusChoices = statusCol && schema?.status_values[statusCol] ? schema.status_values[statusCol] : [];

  return (
    <div className="space-y-5">
      {/* ==================== TOP BAR ==================== */}
      <div className="enterprise-card flex flex-wrap items-center justify-between gap-3 rounded-2xl px-5 py-3.5">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-800">
            <Database className="h-3.5 w-3.5 text-blue-600" />
            <span>{dataset.name}</span>
          </div>

          {schema && (
            <select
              value={metric}
              onChange={(e) => {
                setMetric(e.target.value);
                runEvaluation({ metric: e.target.value });
              }}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 outline-none focus:border-blue-600"
              title="Select target metric"
            >
              {schema.metric_options.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  Metric: {opt.label}
                </option>
              ))}
            </select>
          )}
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
            onClick={exportDetailedReport}
            disabled={!result}
            className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs transition hover:bg-blue-700 disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            Export Report
          </button>
        </div>
      </div>

      {/* ==================== ADVANCED OPTIONS & MAPPING ==================== */}
      {showAdvanced && schema && (
        <Panel
          title="Column Mapping, Detection Parameters & Filters"
          subtitle="Adjust column bindings, rolling window, date bounds, and slice filters dynamically"
          right={
            <button
              onClick={() => runEvaluation()}
              disabled={loading}
              className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700"
            >
              <Play className="h-3.5 w-3.5" />
              Apply &amp; Analyze
            </button>
          }
        >
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
            <SelectField
              label="Date / Timestamp Column"
              value={dateCol}
              onChange={setDateCol}
              options={allCols.map((c) => ({ label: c, value: c }))}
            />
            <SelectField
              label="Category / Dimension Column"
              value={categoryCol}
              onChange={setCategoryCol}
              options={[{ label: '(None)', value: '' }, ...allCols.map((c) => ({ label: c, value: c }))]}
            />
            <SelectField
              label="Numeric Aggregation"
              value={agg}
              onChange={setAgg}
              options={[
                { label: 'Mean (Average)', value: 'mean' },
                { label: 'Sum (Total)', value: 'sum' },
                { label: 'Median', value: 'median' },
                { label: 'Max', value: 'max' },
              ]}
            />
            <SelectField
              label="Status Column (For Rates)"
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
              <label className="flex flex-col gap-1 text-xs">
                <span className="font-semibold text-slate-600">Rolling Window ({rollingWindow})</span>
                <input
                  type="number"
                  min={2}
                  max={30}
                  value={rollingWindow}
                  onChange={(e) => setRollingWindow(Number(e.target.value))}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                />
              </label>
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
              Remove duplicate Entity + Timestamp records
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
              Clear All Filters
            </button>
          </div>
        </Panel>
      )}

      <ErrorAlert message={error} />
      {loading && <LoadingOverlay label="Analyzing time series, decomposing seasonality & scanning anomalies..." />}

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
              label="Total Observations"
              value={result.kpis.total_observations.toLocaleString()}
              sub={`${result.kpis.periods_evaluated} ${result.config.granularity} periods evaluated`}
              accent="indigo"
              icon={<Activity className="h-4 w-4" />}
            />
            <KpiCard
              label="Anomalies Detected"
              value={result.kpis.anomalies_detected}
              sub={`${result.kpis.anomaly_rate_delta >= 0 ? '↑ +' : '↓ '}${result.kpis.anomaly_rate_delta}% anomaly shift`}
              accent="rose"
              icon={<AlertTriangle className="h-4 w-4" />}
            />
            <KpiCard
              label="Trend Direction"
              value={result.kpis.trend_direction}
              sub={`${result.kpis.growth_pct >= 0 ? '↑ +' : '↓ '}${result.kpis.growth_pct}${result.config.is_rate_metric ? ' pts' : '%'} · R²=${result.kpis.r_squared}`}
              accent={result.kpis.trend_direction === 'Decreasing' ? 'amber' : 'emerald'}
              icon={
                result.kpis.trend_direction === 'Decreasing' ? (
                  <TrendingDown className="h-4 w-4" />
                ) : (
                  <TrendingUp className="h-4 w-4" />
                )
              }
            />
            <KpiCard
              label="Data Health"
              value={`${result.kpis.data_health_pct}%`}
              sub={`${result.kpis.data_health_label} · ${result.data_quality.invalid_dates_coerced + result.data_quality.invalid_values_coerced} coerced`}
              accent="cyan"
              icon={<ShieldCheck className="h-4 w-4" />}
            />
          </div>

          {/* ==================== ROW 1: OVERALL TREND + ANOMALY DETECTION ==================== */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <Panel
              title="Overall Trend"
              subtitle={result.config.primary_label}
              className="lg:col-span-6"
              right={
                <div className="flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-[11px]">
                  {GRANULARITY_OPTS.map((opt) => (
                    <button
                      key={opt.id}
                      onClick={() => {
                        setGranularity(opt.id);
                        runEvaluation({ granularity: opt.id });
                      }}
                      className={`rounded px-2 py-0.5 font-semibold transition ${
                        granularity === opt.id
                          ? 'bg-white text-blue-700 shadow-2xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              }
            >
              {(() => {
                const traces: any[] = [
                  {
                    type: 'scatter',
                    mode: 'lines+markers',
                    name: result.config.primary_label,
                    x: result.series.periods,
                    y: result.series.values,
                    line: { color: '#2563EB', width: 2.5 },
                    marker: { size: 6 },
                  },
                ];
                if (result.series.secondary_values && result.config.secondary_label) {
                  traces.push({
                    type: 'scatter',
                    mode: 'lines+markers',
                    name: result.config.secondary_label,
                    x: result.series.periods,
                    y: result.series.secondary_values,
                    line: { color: '#F97316', width: 2 },
                    marker: { size: 5 },
                  });
                } else {
                  traces.push({
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Linear Trend',
                    x: result.series.periods,
                    y: result.series.trend_line,
                    line: { color: '#10B981', width: 1.8, dash: 'dash' },
                  });
                }
                return (
                  <PlotlyChart
                    height={275}
                    data={traces}
                    layout={{
                      margin: { t: 24, r: 16, b: 40, l: 48 },
                      yaxis: { title: result.config.is_rate_metric ? '%' : result.config.primary_label },
                    }}
                  />
                );
              })()}
            </Panel>

            <Panel
              title="Anomaly Detection"
              subtitle={`Threshold: ${result.config.threshold_used}σ`}
              className="lg:col-span-6"
              right={
                <div className="flex flex-wrap items-center gap-1.5">
                  <select
                    value={algorithm}
                    onChange={(e) => {
                      setAlgorithm(e.target.value);
                      runEvaluation({ algorithm: e.target.value });
                    }}
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-800 outline-none"
                  >
                    {ALGORITHM_OPTS.map((a) => (
                      <option key={a.value} value={a.value}>
                        {a.label}
                      </option>
                    ))}
                  </select>
                  <select
                    value={String(sensitivityPct)}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      setSensitivityPct(val);
                      runEvaluation({ sensitivity_pct: val });
                    }}
                    className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-800 outline-none"
                  >
                    {SENSITIVITY_OPTS.map((s) => (
                      <option key={s.value} value={s.value}>
                        {s.label}
                      </option>
                    ))}
                  </select>
                </div>
              }
            >
              {(() => {
                const anomX = result.series.periods.filter((_, i) => result.series.is_anomaly[i]);
                const anomY = result.series.values.filter((_, i) => result.series.is_anomaly[i]);
                return (
                  <PlotlyChart
                    height={275}
                    data={[
                      {
                        type: 'scatter',
                        mode: 'lines',
                        x: result.series.periods,
                        y: result.series.upper_band,
                        line: { width: 0 },
                        showlegend: false,
                        hoverinfo: 'skip',
                      },
                      {
                        type: 'scatter',
                        mode: 'lines',
                        name: 'Expected Band',
                        x: result.series.periods,
                        y: result.series.lower_band,
                        fill: 'tonexty',
                        fillcolor: 'rgba(37, 99, 235, 0.08)',
                        line: { width: 0 },
                      },
                      {
                        type: 'scatter',
                        mode: 'lines+markers',
                        name: 'Normal',
                        x: result.series.periods,
                        y: result.series.values,
                        line: { color: '#2563EB', width: 2 },
                        marker: { size: 5, color: '#2563EB' },
                      },
                      {
                        type: 'scatter',
                        mode: 'markers+text',
                        name: 'Anomaly',
                        x: anomX,
                        y: anomY,
                        text: anomY.map((v) =>
                          result.config.is_rate_metric ? `${v.toFixed(1)}%` : v.toLocaleString(undefined, { maximumFractionDigits: 1 })
                        ),
                        textposition: 'top center',
                        textfont: { color: '#BE123C', size: 10 },
                        marker: {
                          size: 10,
                          color: '#E11D48',
                          symbol: 'circle',
                          line: { color: '#FFFFFF', width: 1.5 },
                        },
                      },
                    ]}
                    layout={{
                      margin: { t: 24, r: 16, b: 40, l: 48 },
                      yaxis: { title: result.config.is_rate_metric ? '%' : result.config.primary_label },
                    }}
                  />
                );
              })()}
            </Panel>
          </div>

          {/* ==================== ROW 2: DECOMPOSITION + ANOMALY DISTRIBUTION + TOP ANOMALIES ==================== */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Trend Decomposition */}
            <Panel
              title="Trend Decomposition"
              subtitle={`Seasonal strength: ${result.decomposition.seasonal_strength}`}
              className="lg:col-span-4"
              right={
                <div className="flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-[11px]">
                  {(['additive', 'multiplicative'] as const).map((m) => (
                    <button
                      key={m}
                      onClick={() => {
                        setDecompMode(m);
                        runEvaluation({ decomposition_mode: m });
                      }}
                      className={`rounded px-2 py-0.5 font-semibold capitalize ${
                        decompMode === m ? 'bg-white text-blue-700 shadow-2xs' : 'text-slate-600'
                      }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              }
            >
              {result.decomposition.available ? (
                <>
                  {result.decomposition.fallback_note && (
                    <div className="mb-2 rounded bg-amber-50 px-2.5 py-1 text-[10.5px] text-amber-800">
                      {result.decomposition.fallback_note}
                    </div>
                  )}
                  <PlotlyChart
                    height={250}
                    data={[
                      {
                        type: 'scatter',
                        mode: 'lines',
                        name: 'Observed',
                        x: result.series.periods,
                        y: result.decomposition.observed,
                        xaxis: 'x',
                        yaxis: 'y',
                        line: { color: '#2563EB', width: 1.8 },
                      },
                      {
                        type: 'scatter',
                        mode: 'lines',
                        name: 'Trend',
                        x: result.series.periods,
                        y: result.decomposition.trend,
                        xaxis: 'x',
                        yaxis: 'y2',
                        line: { color: '#059669', width: 1.8 },
                      },
                      {
                        type: 'scatter',
                        mode: 'lines',
                        name: 'Seasonal',
                        x: result.series.periods,
                        y: result.decomposition.seasonal,
                        xaxis: 'x',
                        yaxis: 'y3',
                        line: { color: '#F59E0B', width: 1.6 },
                      },
                      {
                        type: 'scatter',
                        mode: 'lines',
                        name: 'Residual',
                        x: result.series.periods,
                        y: result.decomposition.residual,
                        xaxis: 'x',
                        yaxis: 'y4',
                        line: { color: '#7C3AED', width: 1.5 },
                      },
                    ]}
                    layout={{
                      margin: { t: 10, r: 10, b: 25, l: 42 },
                      showlegend: false,
                      grid: { rows: 4, columns: 1, pattern: 'coupled', roworder: 'top to bottom' },
                      yaxis: { title: { text: 'Obs', font: { size: 9 } }, tickfont: { size: 8 } },
                      yaxis2: { title: { text: 'Trend', font: { size: 9 } }, tickfont: { size: 8 } },
                      yaxis3: { title: { text: 'Seas', font: { size: 9 } }, tickfont: { size: 8 } },
                      yaxis4: { title: { text: 'Resid', font: { size: 9 } }, tickfont: { size: 8 } },
                    }}
                  />
                </>
              ) : (
                <div className="flex h-[240px] items-center justify-center text-xs text-slate-400">
                  Need at least 6 time periods for seasonal decomposition.
                </div>
              )}
            </Panel>

            {/* Anomaly Distribution Donut */}
            <Panel title="Anomaly Distribution" subtitle="Severity breakdown" className="lg:col-span-4">
              {result.kpis.anomalies_detected > 0 ? (
                <PlotlyChart
                  height={250}
                  data={[
                    {
                      type: 'pie',
                      hole: 0.62,
                      labels: result.severity_distribution.map((s) => `${s.severity} (${s.count})`),
                      values: result.severity_distribution.map((s) => s.count),
                      marker: { colors: ['#E11D48', '#F97316', '#FACC15', '#10B981'] },
                      textinfo: 'none',
                      hoverinfo: 'label+percent',
                    },
                  ]}
                  layout={{
                    margin: { t: 10, r: 10, b: 35, l: 10 },
                    showlegend: true,
                    legend: { orientation: 'h', y: -0.1, x: 0.5, xanchor: 'center', font: { size: 10 } },
                    annotations: [
                      {
                        text: `<b>${result.kpis.anomaly_rate_pct}%</b><br><span style="font-size:10px;color:#64748B">Anomalies</span>`,
                        x: 0.5,
                        y: 0.5,
                        font: { size: 16, color: '#0F172A' },
                        showarrow: false,
                      },
                    ],
                  }}
                />
              ) : (
                <div className="flex h-[250px] flex-col items-center justify-center gap-1 text-center">
                  <CheckCircle2 className="h-8 w-8 text-emerald-500" />
                  <div className="text-sm font-bold text-slate-800">0% Anomalies</div>
                  <div className="text-xs text-slate-500">All {result.kpis.periods_evaluated} periods within control bounds</div>
                </div>
              )}
            </Panel>

            {/* Top Anomalies Table */}
            <Panel
              title="Top Anomalies"
              subtitle="Highest severity deviations"
              className="lg:col-span-4"
              right={
                result.anomalies.length > 0 && (
                  <button
                    onClick={() => setShowAllAnomalies(true)}
                    className="inline-flex items-center gap-1 text-xs font-semibold text-blue-600 hover:text-blue-800"
                  >
                    View All ({result.anomalies.length})
                    <ArrowRight className="h-3 w-3" />
                  </button>
                )
              }
            >
              {result.anomalies.length > 0 ? (
                <div className="max-h-[250px] overflow-auto rounded-xl border border-slate-200">
                  <table className="w-full text-left text-[11.5px]">
                    <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[10.5px] font-semibold uppercase text-slate-500">
                      <tr>
                        <th className="px-2.5 py-2">Period</th>
                        <th className="px-2.5 py-2">Value</th>
                        <th className="px-2.5 py-2">Expected</th>
                        <th className="px-2.5 py-2">Severity</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 bg-white">
                      {result.anomalies.slice(0, 6).map((a, idx) => (
                        <tr key={idx} className="hover:bg-slate-50">
                          <td className="px-2.5 py-2 font-mono font-semibold text-slate-800">{a.period}</td>
                          <td className="tabular-nums px-2.5 py-2 font-bold text-rose-600">
                            {result.config.is_rate_metric ? `${a.value.toFixed(1)}%` : a.value.toLocaleString()}
                          </td>
                          <td className="tabular-nums px-2.5 py-2 text-slate-500">{a.expected_range}</td>
                          <td className="px-2.5 py-2">
                            <span className={`inline-block rounded-md border px-2 py-0.5 text-[10px] font-bold ${SEVERITY_BADGE[a.severity]}`}>
                              {a.severity}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="flex h-[240px] items-center justify-center text-xs text-slate-400">
                  No anomalies flagged at {sensitivityPct}% sensitivity.
                </div>
              )}
            </Panel>
          </div>

          {/* ==================== ROW 3: CATEGORY ANALYSIS + KEY INSIGHTS + RECOMMENDED ACTIONS ==================== */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <Panel
              title="Category-wise Analysis"
              subtitle={result.config.category_col ? `Grouped by ${result.config.category_col}` : 'No category mapped'}
              className="lg:col-span-4"
            >
              {result.category_analysis.length > 0 ? (
                <PlotlyChart
                  height={235}
                  data={
                    result.config.has_status && result.config.is_rate_metric
                      ? [
                          {
                            type: 'bar',
                            name: 'Pass Rate %',
                            x: result.category_analysis.map((c) => c.category),
                            y: result.category_analysis.map((c) => c.pass_rate_pct),
                            text: result.category_analysis.map((c) =>
                              c.pass_rate_pct !== null ? `${c.pass_rate_pct.toFixed(1)}%` : ''
                            ),
                            textposition: 'outside',
                            marker: { color: '#2563EB' },
                          },
                          {
                            type: 'bar',
                            name: 'Failure Rate %',
                            x: result.category_analysis.map((c) => c.category),
                            y: result.category_analysis.map((c) => c.fail_rate_pct),
                            marker: { color: '#F97316' },
                          },
                        ]
                      : [
                          {
                            type: 'bar',
                            name: result.config.primary_label,
                            x: result.category_analysis.map((c) => c.category),
                            y: result.category_analysis.map((c) =>
                              c.avg_value !== null ? c.avg_value : c.count
                            ),
                            marker: { color: '#2563EB' },
                          },
                        ]
                  }
                  layout={{
                    barmode: 'group',
                    margin: { t: 24, r: 10, b: 42, l: 42 },
                    yaxis: {
                      title: result.config.has_status && result.config.is_rate_metric ? '%' : result.config.primary_label,
                      range: result.config.has_status && result.config.is_rate_metric ? [0, 115] : undefined,
                    },
                  }}
                />
              ) : (
                <div className="flex h-[235px] items-center justify-center text-xs text-slate-400">
                  N/A — Map a Category column in Advanced Options.
                </div>
              )}
            </Panel>

            <Panel
              title="Key Insights"
              subtitle="Verified analytical findings"
              className="lg:col-span-4"
              right={
                <button
                  onClick={() => setShowInsightDetails(!showInsightDetails)}
                  className="inline-flex items-center gap-1 text-xs font-semibold text-blue-600 hover:text-blue-800"
                >
                  {showInsightDetails ? 'Hide Stats' : 'View Details'}
                  <ArrowRight className="h-3 w-3" />
                </button>
              }
            >
              <div className="space-y-2.5">
                {result.insights.map((line, i) => (
                  <div key={i} className="flex items-start gap-2.5 text-xs leading-relaxed text-slate-700">
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                    <span>{line}</span>
                  </div>
                ))}
                {showInsightDetails && (
                  <div className="mt-3 rounded-xl border border-slate-200 bg-slate-50 p-3 text-[11px] text-slate-600">
                    <div>
                      <strong>Detector:</strong> {result.config.algorithm} (threshold {result.config.threshold_used}σ)
                    </div>
                    <div>
                      <strong>Linear Fit R²:</strong> {result.kpis.r_squared} ·{' '}
                      <strong>Seasonal Strength:</strong> {result.kpis.seasonal_strength}
                    </div>
                    <div>
                      <strong>Data Health:</strong> {result.data_quality.data_health_pct}% (
                      {result.data_quality.duplicates_removed} duplicates removed)
                    </div>
                  </div>
                )}
              </div>
            </Panel>

            <Panel
              title="Recommended Actions"
              subtitle="Data-driven next steps"
              className="lg:col-span-4"
            >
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
                  onClick={exportDetailedReport}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-blue-600 px-4 py-2.5 text-xs font-semibold text-white shadow-xs transition hover:bg-blue-700"
                >
                  Generate Detailed Report
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </Panel>
          </div>

          {/* ==================== FULL ANOMALIES DRAWER / MODAL ==================== */}
          {showAllAnomalies && (
            <Panel
              title={`All Detected Anomalies (${result.anomalies.length})`}
              subtitle={`${result.config.primary_label} · Detector: ${result.config.algorithm}`}
              right={
                <button
                  onClick={() => setShowAllAnomalies(false)}
                  className="rounded-lg border border-slate-200 p-1.5 text-slate-500 hover:bg-slate-100"
                >
                  <X className="h-4 w-4" />
                </button>
              }
            >
              <div className="max-h-80 overflow-auto rounded-xl border border-slate-200">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase text-slate-600">
                    <tr>
                      <th className="px-3 py-2.5">Period</th>
                      <th className="px-3 py-2.5">Date</th>
                      <th className="px-3 py-2.5">Metric</th>
                      <th className="px-3 py-2.5">Observed</th>
                      <th className="px-3 py-2.5">Expected Range</th>
                      <th className="px-3 py-2.5">Deviation</th>
                      <th className="px-3 py-2.5">Score</th>
                      <th className="px-3 py-2.5">Severity</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {result.anomalies.map((a, idx) => (
                      <tr key={idx} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-mono font-semibold text-slate-900">{a.period}</td>
                        <td className="px-3 py-2 font-mono text-slate-500">{a.date.slice(0, 10)}</td>
                        <td className="px-3 py-2 text-slate-700">{a.metric}</td>
                        <td className="tabular-nums px-3 py-2 font-bold text-rose-600">
                          {result.config.is_rate_metric ? `${a.value.toFixed(1)}%` : a.value.toLocaleString()}
                        </td>
                        <td className="tabular-nums px-3 py-2 text-slate-500">{a.expected_range}</td>
                        <td className={`tabular-nums px-3 py-2 font-semibold ${a.deviation_pct >= 0 ? 'text-emerald-600' : 'text-rose-600'}`}>
                          {a.deviation_pct >= 0 ? '+' : ''}
                          {a.deviation_pct}%
                        </td>
                        <td className="tabular-nums px-3 py-2 font-mono text-slate-700">{a.score.toFixed(2)}</td>
                        <td className="px-3 py-2">
                          <span className={`inline-block rounded-md border px-2 py-0.5 text-[10px] font-bold ${SEVERITY_BADGE[a.severity]}`}>
                            {a.severity}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          )}
        </>
      )}
    </div>
  );
};
