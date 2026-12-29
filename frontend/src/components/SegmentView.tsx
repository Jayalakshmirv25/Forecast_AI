import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowDownRight,
  ArrowRight,
  ArrowUpRight,
  Calendar,
  CheckCircle2,
  Database,
  Download,
  Layers,
  Play,
  Rocket,
  Search,
  ShieldCheck,
  SlidersHorizontal,
  Trophy,
  X,
} from 'lucide-react';
import { api } from '../api';
import type {
  ActiveDatasetPayload,
  SegmentRelationshipSchemaInspect,
  UnifiedSegmentRelationshipResult,
} from '../types';
import { ErrorAlert, KpiCard, LoadingOverlay, Panel, SelectField } from './UI';
import { PlotlyChart } from './PlotlyChart';

const BAR_COLORS = ['#2563EB', '#0D9488', '#7C3AED', '#F59E0B', '#E11D48', '#0284C7', '#4F46E5', '#10B981'];

const DATE_PRESETS = [
  { label: 'All Time', value: 'all' },
  { label: 'Last 30 Days', value: 'last_30d' },
  { label: 'Last 3 Months', value: 'last_90d' },
  { label: 'Last 6 Months', value: 'last_180d' },
  { label: 'Last 12 Months', value: 'last_365d' },
  { label: 'Custom Range', value: 'custom' },
];

export const SegmentView: React.FC<{ dataset: ActiveDatasetPayload }> = ({ dataset }) => {
  const [schema, setSchema] = useState<SegmentRelationshipSchemaInspect | null>(null);
  const [result, setResult] = useState<UnifiedSegmentRelationshipResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Mapping State
  const [segmentCol, setSegmentCol] = useState('');
  const [secondaryCol, setSecondaryCol] = useState('');
  const [metricCol, setMetricCol] = useState('');
  const [dateCol, setDateCol] = useState('');
  const [entityCol, setEntityCol] = useState('');
  const [statusCol, setStatusCol] = useState('');
  const [positiveValue, setPositiveValue] = useState('');
  const [unitCol, setUnitCol] = useState('');

  // Controls
  const [viewMetricMode, setViewMetricMode] = useState('auto');
  const [granularity, setGranularity] = useState<'D' | 'W' | 'M' | 'Q' | 'Y'>('W');
  const [datePreset, setDatePreset] = useState('all');
  const [dateStart, setDateStart] = useState('');
  const [dateEnd, setDateEnd] = useState('');
  const [dimFilters, setDimFilters] = useState<Record<string, string[]>>({});
  const [deduplicate, setDeduplicate] = useState(false);

  // UI state
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [matrixSearch, setMatrixSearch] = useState('');
  const [drilldownSegment, setDrilldownSegment] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    setDimFilters({});
    setDrilldownSegment(null);

    api
      .inspectSegmentRelationshipSchema(dataset.dataset_id || undefined)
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

        setSegmentCol(r.segment_col || '');
        setSecondaryCol(r.secondary_col || '');
        setMetricCol(r.metric_col || '');
        setDateCol(r.date_col || '');
        setEntityCol(r.entity_col || '');
        setStatusCol(r.status_col || '');
        setPositiveValue(r.positive_value || '');
        setUnitCol(r.unit_col || '');
        setGranularity(initGran);
        setViewMetricMode('auto');
        setDatePreset('all');
        setDateStart(insp.date_bounds?.min || '');
        setDateEnd(insp.date_bounds?.max || '');

        if (r.segment_col) {
          return runEvaluation({
            segment_col: r.segment_col,
            secondary_col: r.secondary_col || null,
            metric_col: r.metric_col || null,
            date_col: r.date_col || null,
            entity_col: r.entity_col || null,
            status_col: r.status_col || null,
            positive_value: r.positive_value || null,
            unit_col: r.unit_col || null,
            granularity: initGran,
            view_metric_mode: 'auto',
            date_preset: 'all',
            filters: {},
          });
        } else {
          setError('No suitable categorical/segment column detected. Map a Segment column in Advanced Options.');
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
        secondary_col: (overrides?.secondary_col !== undefined ? overrides.secondary_col : secondaryCol) || null,
        date_col: (overrides?.date_col !== undefined ? overrides.date_col : dateCol) || null,
        entity_col: (overrides?.entity_col !== undefined ? overrides.entity_col : entityCol) || null,
        status_col: (overrides?.status_col !== undefined ? overrides.status_col : statusCol) || null,
        positive_value: (overrides?.positive_value !== undefined ? overrides.positive_value : positiveValue) || null,
        unit_col: (overrides?.unit_col !== undefined ? overrides.unit_col : unitCol) || null,
        view_metric_mode: overrides?.view_metric_mode ?? viewMetricMode,
        granularity: overrides?.granularity ?? granularity,
        date_preset: overrides?.date_preset ?? datePreset,
        date_start: (overrides?.date_preset ?? datePreset) === 'custom' ? dateStart || null : null,
        date_end: (overrides?.date_preset ?? datePreset) === 'custom' ? dateEnd || null : null,
        filters: overrides?.filters ?? { dimensions: dimFilters },
        deduplicate: overrides?.deduplicate ?? deduplicate,
        drilldown_segment: overrides?.drilldown_segment !== undefined ? overrides.drilldown_segment : drilldownSegment,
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

  const filteredMatrixRows = useMemo(() => {
    if (!result) return [];
    if (!matrixSearch.trim()) return result.segment_comparison;
    const q = matrixSearch.toLowerCase();
    return result.segment_comparison.filter((r) => r.segment.toLowerCase().includes(q));
  }, [result, matrixSearch]);

  const handleDrilldown = (segName: string) => {
    setDrilldownSegment(segName);
    runEvaluation({ drilldown_segment: segName });
  };

  const exportReport = () => {
    if (!result) return;
    const cols = Object.keys(result.segment_comparison[0] || {});
    const lines = [
      `# Forecast AI — Segment Comparison Report`,
      `# Dataset: ${dataset.name} | Segment Column: ${result.config.segment_col} | Mode: ${result.config.mode_label}`,
      `# Best Segment: ${result.kpis.best_segment} (${result.kpis.best_segment_value}) | Lowest Segment: ${result.kpis.worst_segment} (${result.kpis.worst_segment_value})`,
      '',
      cols.join(','),
      ...result.segment_comparison.map((r: any) => cols.map((c) => r[c] ?? '').join(',')),
    ];
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `segment_comparison_${dataset.name || 'export'}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportDrilldownCsv = () => {
    if (!result?.drilldown?.records.length) return;
    const cols = result.drilldown.columns;
    const csv = [
      cols.join(','),
      ...result.drilldown.records.map((r) =>
        cols.map((c) => `"${String(r[c] ?? '').replace(/"/g, '""')}"`).join(',')
      ),
    ].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `segment_drilldown_${result.drilldown.segment}.csv`;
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
              value={segmentCol}
              onChange={(e) => {
                setSegmentCol(e.target.value);
                setDrilldownSegment(null);
                runEvaluation({ segment_col: e.target.value, drilldown_segment: null });
              }}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 outline-none focus:border-blue-600"
            >
              {(schema.candidates.segment.length ? schema.candidates.segment : allCols).map((c) => (
                <option key={c} value={c}>
                  Segment: {c}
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
          title="Segment Column Mapping & Filters"
          subtitle="Dynamically configure segments, cross-tab dimensions, metrics, status labels, and filters"
          right={
            <button
              onClick={() => runEvaluation()}
              disabled={loading}
              className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700"
            >
              <Play className="h-3.5 w-3.5" />
              Apply &amp; Compare
            </button>
          }
        >
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
            <SelectField
              label="Primary Segment Column"
              value={segmentCol}
              onChange={setSegmentCol}
              options={allCols.map((c) => ({ label: c, value: c }))}
            />
            <SelectField
              label="Secondary Dimension (Cross-Tab)"
              value={secondaryCol}
              onChange={setSecondaryCol}
              options={[{ label: '(None)', value: '' }, ...allCols.map((c) => ({ label: c, value: c }))]}
            />
            <SelectField
              label="Numeric Metric"
              value={metricCol}
              onChange={setMetricCol}
              options={[{ label: '(None)', value: '' }, ...schema.candidates.numeric.map((c) => ({ label: c, value: c }))]}
            />
            <SelectField
              label="Date Column (Trends)"
              value={dateCol}
              onChange={setDateCol}
              options={[{ label: '(None)', value: '' }, ...allCols.map((c) => ({ label: c, value: c }))]}
            />
            <SelectField
              label="Unit Column (Optional)"
              value={unitCol}
              onChange={setUnitCol}
              options={[{ label: '(None)', value: '' }, ...allCols.map((c) => ({ label: c, value: c }))]}
            />
            <SelectField
              label="Status / Outcome Column"
              value={statusCol}
              onChange={(v) => {
                setStatusCol(v);
                setPositiveValue((schema.status_values[v] || [])[0] || '');
              }}
              options={[{ label: '(None)', value: '' }, ...allCols.map((c) => ({ label: c, value: c }))]}
            />
            {statusCol && (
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
              Deduplicate records by Entity + Timestamp + Segment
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
      {loading && <LoadingOverlay label="Comparing segments, running significance tests & distributions..." />}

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
              label="Total Segments"
              value={result.kpis.total_segments}
              sub={`${result.kpis.total_records.toLocaleString()} records in '${result.config.segment_col}'`}
              accent="indigo"
              icon={<Layers className="h-4 w-4" />}
            />
            <KpiCard
              label="Best Segment"
              value={result.kpis.best_segment}
              sub={`${result.kpis.best_segment_value.toLocaleString(undefined, { maximumFractionDigits: 2 })}${result.config.is_pct ? '%' : ''} ${result.config.mode_label}`}
              accent="emerald"
              icon={<Trophy className="h-4 w-4" />}
            />
            <KpiCard
              label="Lowest Segment"
              value={result.kpis.worst_segment}
              sub={`${result.kpis.worst_segment_value.toLocaleString(undefined, { maximumFractionDigits: 2 })}${result.config.is_pct ? '%' : ''} ${result.config.mode_label}`}
              accent="rose"
              icon={<AlertTriangle className="h-4 w-4" />}
            />
            <KpiCard
              label="Data Health"
              value={`${result.kpis.data_health_pct}%`}
              sub={
                result.statistics.anova_p_value !== null
                  ? `ANOVA p = ${result.statistics.anova_p_value.toExponential(1)}`
                  : result.statistics.chi2_p_value !== null
                  ? `Chi² p = ${result.statistics.chi2_p_value.toExponential(1)}`
                  : result.kpis.data_health_label
              }
              accent="cyan"
              icon={<ShieldCheck className="h-4 w-4" />}
            />
          </div>

          {/* ==================== ROW 1: SEGMENT PERFORMANCE BAR + TOP & BOTTOM ==================== */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <Panel
              title="Segment Performance Comparison"
              subtitle={`${result.config.mode_label} across '${result.config.segment_col}' (±95% CI)`}
              className="lg:col-span-8"
              right={
                <div className="flex flex-wrap rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-[11px]">
                  {[
                    ...(result.config.has_status
                      ? [
                          { id: 'pass_rate', label: 'Pass Rate' },
                          { id: 'fail_rate', label: 'Failure Rate' },
                        ]
                      : []),
                    ...(result.config.metric_col
                      ? [
                          { id: 'avg_value', label: 'Avg Value' },
                          { id: 'sum_value', label: 'Sum' },
                        ]
                      : []),
                    { id: 'count', label: 'Count' },
                  ].map((opt) => (
                    <button
                      key={opt.id}
                      onClick={() => {
                        setViewMetricMode(opt.id);
                        runEvaluation({ view_metric_mode: opt.id });
                      }}
                      className={`rounded px-2.5 py-1 font-semibold transition ${
                        result.config.resolved_mode === opt.id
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
              <PlotlyChart
                height={320}
                data={[
                  {
                    type: 'bar',
                    x: result.segment_comparison.map((r) => r.segment),
                    y: result.segment_comparison.map((r) => r.primary_score),
                    error_y: {
                      type: 'data',
                      array: result.segment_comparison.map((r) => r.ci95_half ?? 0),
                      visible: true,
                      color: '#334155',
                      thickness: 1.5,
                    },
                    text: result.segment_comparison.map((r) =>
                      result.config.is_pct
                        ? `${r.primary_score.toFixed(1)}%`
                        : r.primary_score.toLocaleString(undefined, { maximumFractionDigits: 1 })
                    ),
                    textposition: 'outside',
                    marker: {
                      color: result.segment_comparison.map((_, idx) => BAR_COLORS[idx % BAR_COLORS.length]),
                    },
                  },
                ]}
                layout={{
                  margin: { t: 28, r: 16, b: 48, l: 50 },
                  yaxis: {
                    title: result.config.mode_label,
                    range: result.config.is_pct ? [0, 114] : undefined,
                  },
                }}
              />
            </Panel>

            <Panel
              title="Top & Bottom Segments"
              subtitle="Click any segment to drill down"
              className="lg:col-span-4"
            >
              <div className="space-y-3">
                <div className="rounded-xl border border-emerald-200 bg-emerald-50/40 p-3">
                  <div className="mb-2 flex items-center gap-1.5 text-xs font-bold text-emerald-800">
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                    Top Performing
                  </div>
                  <div className="space-y-1.5">
                    {result.top_segments.map((seg, i) => (
                      <button
                        key={seg.segment}
                        onClick={() => handleDrilldown(seg.segment)}
                        className="flex w-full items-center justify-between rounded-lg bg-white px-3 py-2 text-left text-xs shadow-2xs transition hover:ring-1 hover:ring-emerald-400"
                      >
                        <span className="truncate font-semibold text-slate-800">
                          <span className="mr-1.5 text-slate-400">{i + 1}.</span>
                          {seg.segment}
                        </span>
                        <span className="inline-flex items-center gap-0.5 tabular-nums font-bold text-emerald-700">
                          <ArrowUpRight className="h-3 w-3" />
                          {seg.primary_score.toLocaleString(undefined, { maximumFractionDigits: 1 })}
                          {result.config.is_pct ? '%' : ''}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>

                <div className="rounded-xl border border-rose-200 bg-rose-50/40 p-3">
                  <div className="mb-2 flex items-center gap-1.5 text-xs font-bold text-rose-800">
                    <AlertTriangle className="h-3.5 w-3.5 text-rose-600" />
                    Lowest Performing
                  </div>
                  <div className="space-y-1.5">
                    {result.bottom_segments.length > 0 ? (
                      result.bottom_segments.map((seg, i) => (
                        <button
                          key={seg.segment}
                          onClick={() => handleDrilldown(seg.segment)}
                          className="flex w-full items-center justify-between rounded-lg bg-white px-3 py-2 text-left text-xs shadow-2xs transition hover:ring-1 hover:ring-rose-400"
                        >
                          <span className="truncate font-semibold text-slate-800">
                            <span className="mr-1.5 text-slate-400">{i + 1}.</span>
                            {seg.segment}
                          </span>
                          <span className="inline-flex items-center gap-0.5 tabular-nums font-bold text-rose-700">
                            <ArrowDownRight className="h-3 w-3" />
                            {seg.primary_score.toLocaleString(undefined, { maximumFractionDigits: 1 })}
                            {result.config.is_pct ? '%' : ''}
                          </span>
                        </button>
                      ))
                    ) : (
                      <div className="py-4 text-center text-[11px] text-slate-400">Single segment only</div>
                    )}
                  </div>
                </div>
              </div>
            </Panel>
          </div>

          {/* ==================== ROW 2: TREND BY SEGMENT + DONUT ==================== */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <Panel
              title="Trend by Segment"
              subtitle={result.config.date_col ? `Over ${result.config.date_col}` : 'Date column required'}
              className="lg:col-span-8"
              right={
                result.config.date_col && (
                  <div className="flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-[11px]">
                    {(['D', 'W', 'M'] as const).map((g) => (
                      <button
                        key={g}
                        onClick={() => {
                          setGranularity(g);
                          runEvaluation({ granularity: g });
                        }}
                        className={`rounded px-2.5 py-1 font-semibold ${
                          granularity === g ? 'bg-white text-blue-700 shadow-2xs' : 'text-slate-600'
                        }`}
                      >
                        {g === 'D' ? 'Daily' : g === 'W' ? 'Weekly' : 'Monthly'}
                      </button>
                    ))}
                  </div>
                )
              }
            >
              {result.segment_trends ? (
                <PlotlyChart
                  height={280}
                  data={result.segment_trends.series.map((s, idx) => ({
                    type: 'scatter',
                    mode: 'lines+markers',
                    name: s.segment,
                    x: result.segment_trends!.periods,
                    y: s.values,
                    connectgaps: true,
                    line: { color: BAR_COLORS[idx % BAR_COLORS.length], width: 2 },
                    marker: { size: 5 },
                  }))}
                  layout={{
                    margin: { t: 24, r: 16, b: 36, l: 48 },
                    yaxis: { title: result.config.is_pct ? '%' : result.config.mode_label },
                  }}
                />
              ) : (
                <div className="flex h-[280px] items-center justify-center text-xs text-slate-400">
                  N/A — Map a Date column in Advanced Options for segment trends.
                </div>
              )}
            </Panel>

            <Panel title="Segment Distribution" subtitle="Observation share" className="lg:col-span-4">
              <PlotlyChart
                height={280}
                data={[
                  {
                    type: 'pie',
                    hole: 0.62,
                    labels: result.distribution_donut.slices.map((s) => `${s.segment} (${s.share_pct}%)`),
                    values: result.distribution_donut.slices.map((s) => s.count),
                    marker: { colors: result.distribution_donut.slices.map((s) => s.color) },
                    textinfo: 'none',
                    hoverinfo: 'label+value',
                  },
                ]}
                layout={{
                  margin: { t: 8, r: 8, b: 36, l: 8 },
                  showlegend: true,
                  legend: { orientation: 'h', y: -0.14, x: 0.5, xanchor: 'center', font: { size: 10 } },
                  annotations: [
                    {
                      text: `<b>${result.distribution_donut.center_value}</b><br><span style="font-size:10px;color:#64748B">${result.distribution_donut.center_label}</span>`,
                      x: 0.5,
                      y: 0.5,
                      font: { size: 16, color: '#0F172A' },
                      showarrow: false,
                    },
                  ],
                }}
              />
            </Panel>
          </div>

          {/* ==================== ROW 3: PERFORMANCE MATRIX + CROSS-TAB ==================== */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <Panel
              title={`Performance Matrix — ${result.config.segment_col}`}
              subtitle="Click any segment row to drill down into underlying records"
              className={result.cross_tab ? 'lg:col-span-7' : 'lg:col-span-12'}
              right={
                <div className="relative">
                  <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
                  <input
                    type="text"
                    placeholder="Filter segments..."
                    value={matrixSearch}
                    onChange={(e) => setMatrixSearch(e.target.value)}
                    className="rounded-lg border border-slate-200 bg-slate-50 py-1.5 pl-8 pr-2.5 text-xs text-slate-800 outline-none focus:border-blue-500 focus:bg-white"
                  />
                </div>
              }
            >
              <div className="max-h-[320px] overflow-auto rounded-xl border border-slate-200">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase text-slate-600">
                    <tr>
                      <th className="px-3 py-2.5">{result.config.segment_col}</th>
                      <th className="px-3 py-2.5 text-right">Count (Share)</th>
                      {result.config.has_status && (
                        <>
                          <th className="px-3 py-2.5 text-center">Pass Rate</th>
                          <th className="px-3 py-2.5 text-center">Fail Rate</th>
                        </>
                      )}
                      {result.config.metric_col && !result.data_quality.unit_warning && (
                        <>
                          <th className="px-3 py-2.5 text-right">Avg {result.config.metric_col}</th>
                          <th className="px-3 py-2.5 text-right">Sum</th>
                          <th className="px-3 py-2.5 text-right">Std Dev</th>
                        </>
                      )}
                      <th className="px-3 py-2.5 text-right">Growth</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {filteredMatrixRows.map((row) => (
                      <tr
                        key={row.segment}
                        onClick={() => handleDrilldown(row.segment)}
                        className={`cursor-pointer transition ${
                          drilldownSegment === row.segment ? 'bg-blue-50/90' : 'hover:bg-slate-50'
                        }`}
                      >
                        <td className="px-3 py-2.5 font-bold text-slate-900">{row.segment}</td>
                        <td className="tabular-nums px-3 py-2.5 text-right text-slate-600">
                          {row.count.toLocaleString()} ({row.share_pct}%)
                        </td>
                        {result.config.has_status && (
                          <>
                            <td className="tabular-nums bg-emerald-50/60 px-3 py-2.5 text-center font-bold text-emerald-700">
                              {row.pass_rate_pct !== null ? `${row.pass_rate_pct.toFixed(1)}%` : 'N/A'}
                            </td>
                            <td className="tabular-nums bg-rose-50/60 px-3 py-2.5 text-center font-bold text-rose-700">
                              {row.fail_rate_pct !== null ? `${row.fail_rate_pct.toFixed(1)}%` : 'N/A'}
                            </td>
                          </>
                        )}
                        {result.config.metric_col && !result.data_quality.unit_warning && (
                          <>
                            <td className="tabular-nums px-3 py-2.5 text-right font-mono text-slate-800">
                              {row.avg_value !== null ? row.avg_value.toLocaleString() : 'N/A'}
                            </td>
                            <td className="tabular-nums px-3 py-2.5 text-right font-mono text-slate-600">
                              {row.sum_value !== null ? row.sum_value.toLocaleString() : 'N/A'}
                            </td>
                            <td className="tabular-nums px-3 py-2.5 text-right font-mono text-slate-500">
                              {row.std_value !== null ? row.std_value.toLocaleString() : 'N/A'}
                            </td>
                          </>
                        )}
                        <td className={`tabular-nums px-3 py-2.5 text-right font-semibold ${(row.growth_pct ?? 0) >= 0 ? 'text-emerald-600' : 'text-rose-600'}`}>
                          {row.growth_pct !== null
                            ? `${row.growth_pct >= 0 ? '+' : ''}${row.growth_pct}${result.config.is_pct ? ' pts' : '%'}`
                            : 'N/A'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>

            {result.cross_tab && (
              <Panel
                title={`Cross-Segment Heatmap (${result.config.segment_col} × ${result.config.secondary_col})`}
                subtitle={result.config.mode_label}
                className="lg:col-span-5"
              >
                <PlotlyChart
                  height={320}
                  data={[
                    {
                      type: 'heatmap',
                      z: result.cross_tab.values,
                      x: result.cross_tab.cols,
                      y: result.cross_tab.rows,
                      colorscale: 'Blues',
                      text: result.cross_tab.values.map((row) => row.map((v) => v.toFixed(1))),
                      texttemplate: '%{text}',
                      textfont: { size: 10 },
                    },
                  ]}
                  layout={{ margin: { t: 20, r: 16, b: 56, l: 95 } }}
                />
              </Panel>
            )}
          </div>

          {/* ==================== DRILL-DOWN ==================== */}
          {result.drilldown && (
            <Panel
              title={`Segment Drill-Down · ${result.drilldown.segment}`}
              subtitle={`Showing ${result.drilldown.records.length} records in '${result.config.segment_col} = ${result.drilldown.segment}'`}
              right={
                <div className="flex gap-2">
                  <button
                    onClick={exportDrilldownCsv}
                    className="flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Export Slice CSV
                  </button>
                  <button
                    onClick={() => setDrilldownSegment(null)}
                    className="rounded-lg border border-slate-200 p-1.5 text-slate-500 hover:bg-slate-100"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              }
            >
              <div className="max-h-64 overflow-auto rounded-xl border border-slate-200">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-slate-100 text-slate-600">
                    <tr>
                      {result.drilldown.columns.slice(0, 9).map((c) => (
                        <th key={c} className="whitespace-nowrap px-3 py-2 font-semibold">
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {result.drilldown.records.slice(0, 35).map((rec, i) => (
                      <tr key={i} className="hover:bg-slate-50">
                        {result.drilldown!.columns.slice(0, 9).map((c) => (
                          <td key={c} className="tabular-nums whitespace-nowrap px-3 py-1.5 text-slate-700">
                            {String(rec[c] ?? '')}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          )}

          {/* ==================== INSIGHTS & ACTIONS ==================== */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <Panel title="Key Segment Insights" subtitle="Statistical variance & rankings" className="lg:col-span-6">
              <div className="space-y-2.5">
                {result.insights.map((line, i) => (
                  <div key={i} className="flex items-start gap-2.5 text-xs leading-relaxed text-slate-700">
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                    <span>{line}</span>
                  </div>
                ))}
              </div>
            </Panel>
            <Panel title="Recommended Actions" subtitle="Targeted segment optimizations" className="lg:col-span-6">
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
                  Generate Detailed Report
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
