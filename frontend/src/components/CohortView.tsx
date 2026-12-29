import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Database,
  Download,
  Filter,
  Info,
  Layers,
  Lightbulb,
  Play,
  Search,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import { api } from '../api';
import type {
  ActiveDatasetPayload,
  CohortSchemaInspect,
  DynamicCohortResult,
} from '../types';
import { ErrorAlert, KpiCard, LoadingOverlay, Panel, SelectField } from './UI';
import { PlotlyChart } from './PlotlyChart';

const PERIOD_OPTIONS: { id: 'D' | 'W' | 'M' | 'Q' | 'Y'; label: string }[] = [
  { id: 'D', label: 'Daily' },
  { id: 'W', label: 'Weekly' },
  { id: 'M', label: 'Monthly' },
  { id: 'Q', label: 'Quarterly' },
  { id: 'Y', label: 'Yearly' },
];

function heatTintPass(val: number | null): React.CSSProperties {
  if (val === null) return {};
  if (val >= 92) return { backgroundColor: '#DCFCE7', color: '#166534' };
  if (val >= 82) return { backgroundColor: '#ECFDF5', color: '#065F46' };
  if (val >= 70) return { backgroundColor: '#FEF9C3', color: '#854D0E' };
  return { backgroundColor: '#FEE2E2', color: '#991B1B' };
}

function heatTintFail(val: number | null): React.CSSProperties {
  if (val === null) return {};
  if (val <= 5) return { backgroundColor: '#F0FDF4', color: '#166534' };
  if (val <= 12) return { backgroundColor: '#FEF3C7', color: '#92400E' };
  return { backgroundColor: '#FEE2E2', color: '#991B1B' };
}

function survivalCellStyle(val: number | null): React.CSSProperties {
  if (val === null) return { backgroundColor: '#F8FAFC', color: '#94A3B8' };
  if (val >= 72) return { backgroundColor: '#1D4ED8', color: '#FFFFFF' };
  if (val >= 52) return { backgroundColor: '#3B82F6', color: '#FFFFFF' };
  if (val >= 34) return { backgroundColor: '#93C5FD', color: '#0F172A' };
  if (val >= 18) return { backgroundColor: '#DBEAFE', color: '#1E3A8A' };
  return { backgroundColor: '#EFF6FF', color: '#334155' };
}

export const CohortView: React.FC<{ dataset: ActiveDatasetPayload }> = ({ dataset }) => {
  const [schema, setSchema] = useState<CohortSchemaInspect | null>(null);
  const [result, setResult] = useState<DynamicCohortResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Mapping State (populated dynamically by /api/analytics/cohort/inspect)
  const [dateCol, setDateCol] = useState('');
  const [entityCol, setEntityCol] = useState('');
  const [cohortCol, setCohortCol] = useState('');
  const [dimensionCol, setDimensionCol] = useState('');
  const [valueCol, setValueCol] = useState('');
  const [statusCol, setStatusCol] = useState('');
  const [positiveValue, setPositiveValue] = useState('');
  const [period, setPeriod] = useState<'D' | 'W' | 'M' | 'Q' | 'Y'>('W');
  const [lslInput, setLslInput] = useState('');
  const [uslInput, setUslInput] = useState('');
  const [lslCol, setLslCol] = useState('');
  const [uslCol, setUslCol] = useState('');
  const [unitCol, setUnitCol] = useState('');
  const [deduplicate, setDeduplicate] = useState(false);

  // Advanced Filter State
  const [showMapping, setShowMapping] = useState(false);
  const [showFilters, setShowFilters] = useState(false);
  const [dateStart, setDateStart] = useState('');
  const [dateEnd, setDateEnd] = useState('');
  const [statusFilter, setStatusFilter] = useState<'all' | 'positive' | 'negative'>('all');
  const [valueMin, setValueMin] = useState('');
  const [valueMax, setValueMax] = useState('');
  const [dimFilters, setDimFilters] = useState<Record<string, string[]>>({});

  // UI View State
  const [matrixTab, setMatrixTab] = useState<'scorecard' | 'retention'>('scorecard');
  const [matrixSearch, setMatrixSearch] = useState('');
  const [drilldownCohort, setDrilldownCohort] = useState<string | null>(null);

  // 1. Inspect active dataset dynamically on load / dataset switch
  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    setDrilldownCohort(null);
    setDimFilters({});
    setStatusFilter('all');
    setValueMin('');
    setValueMax('');

    api
      .inspectCohortSchema(dataset.dataset_id || undefined)
      .then((insp) => {
        if (!active) return;
        setSchema(insp);
        const r = insp.recommended;
        setDateCol(r.date_col || '');
        setEntityCol(r.entity_col || '');
        setCohortCol(r.cohort_col || (r.date_col ? '__time__' : insp.candidates.cohort[0] || ''));
        setDimensionCol(r.dimension_col || '');
        setValueCol(r.value_col || '');
        setStatusCol(r.status_col || '');
        setPositiveValue(r.positive_value || '');
        setLslCol(r.lsl_col || '');
        setUslCol(r.usl_col || '');
        setLslInput(r.lsl !== null && r.lsl !== undefined ? String(r.lsl) : '');
        setUslInput(r.usl !== null && r.usl !== undefined ? String(r.usl) : '');
        setUnitCol(r.unit_col || '');
        setDateStart(insp.date_bounds?.min || '');
        setDateEnd(insp.date_bounds?.max || '');

        const initCohort = r.cohort_col || (r.date_col ? '__time__' : insp.candidates.cohort[0] || '');
        if (initCohort) {
          return runEvaluation({
            date_col: r.date_col || null,
            entity_col: r.entity_col || null,
            cohort_col: initCohort,
            dimension_col: r.dimension_col || null,
            value_col: r.value_col || null,
            status_col: r.status_col || null,
            positive_value: r.positive_value || null,
            period: r.cohort_col === '__time__' ? 'M' : 'W',
            lsl: r.lsl,
            usl: r.usl,
            lsl_col: r.lsl_col || null,
            usl_col: r.usl_col || null,
            unit_col: r.unit_col || null,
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
    const chosenCohort = overrides?.cohort_col ?? cohortCol;
    if (!chosenCohort) {
      setError('Select a Cohort Group column (or Time Period) to evaluate.');
      setLoading(false);
      return;
    }
    setLoading(true);
    setError(null);

    const parsedLsl =
      overrides?.lsl !== undefined
        ? overrides.lsl
        : lslInput.trim() !== ''
        ? Number(lslInput)
        : null;
    const parsedUsl =
      overrides?.usl !== undefined
        ? overrides.usl
        : uslInput.trim() !== ''
        ? Number(uslInput)
        : null;

    const payload = {
      dataset_id: dataset.dataset_id || undefined,
      date_col: (overrides?.date_col !== undefined ? overrides.date_col : dateCol) || null,
      entity_col: (overrides?.entity_col !== undefined ? overrides.entity_col : entityCol) || null,
      cohort_col: chosenCohort,
      dimension_col: (overrides?.dimension_col !== undefined ? overrides.dimension_col : dimensionCol) || null,
      value_col: (overrides?.value_col !== undefined ? overrides.value_col : valueCol) || null,
      status_col: (overrides?.status_col !== undefined ? overrides.status_col : statusCol) || null,
      positive_value: (overrides?.positive_value !== undefined ? overrides.positive_value : positiveValue) || null,
      period: overrides?.period ?? period,
      lsl: Number.isFinite(parsedLsl) ? parsedLsl : null,
      usl: Number.isFinite(parsedUsl) ? parsedUsl : null,
      lsl_col: (overrides?.lsl_col !== undefined ? overrides.lsl_col : lslCol) || null,
      usl_col: (overrides?.usl_col !== undefined ? overrides.usl_col : uslCol) || null,
      unit_col: (overrides?.unit_col !== undefined ? overrides.unit_col : unitCol) || null,
      deduplicate: overrides?.deduplicate ?? deduplicate,
      drilldown_cohort: overrides?.drilldown_cohort !== undefined ? overrides.drilldown_cohort : drilldownCohort,
      filters: overrides?.filters ?? {
        date_start: dateStart || undefined,
        date_end: dateEnd || undefined,
        status_filter: statusFilter !== 'all' ? statusFilter : undefined,
        value_min: valueMin !== '' ? Number(valueMin) : undefined,
        value_max: valueMax !== '' ? Number(valueMax) : undefined,
        dimensions: dimFilters,
      },
    };

    try {
      const res = await api.evaluateDynamicCohort(payload);
      setResult(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handlePeriodChange = (nextPeriod: 'D' | 'W' | 'M' | 'Q' | 'Y') => {
    setPeriod(nextPeriod);
    runEvaluation({ period: nextPeriod });
  };

  const handleDrilldown = (cohortName: string) => {
    setDrilldownCohort(cohortName);
    runEvaluation({ drilldown_cohort: cohortName });
  };

  const toggleDimFilter = (col: string, val: string) => {
    setDimFilters((prev) => {
      const cur = prev[col] || [];
      const next = cur.includes(val) ? cur.filter((x) => x !== val) : [...cur, val];
      return { ...prev, [col]: next };
    });
  };

  const activeFilterCount =
    Object.values(dimFilters).reduce((acc, arr) => acc + arr.length, 0) +
    (statusFilter !== 'all' ? 1 : 0) +
    (valueMin !== '' || valueMax !== '' ? 1 : 0);

  const filteredMatrixRows = useMemo(() => {
    if (!result) return [];
    if (!matrixSearch.trim()) return result.cohort_matrix;
    const q = matrixSearch.toLowerCase();
    return result.cohort_matrix.filter((r) => r.cohort.toLowerCase().includes(q));
  }, [result, matrixSearch]);

  const exportReportCsv = () => {
    if (!result || !result.cohort_matrix.length) return;
    const cols = Object.keys(result.cohort_matrix[0]);
    const lines = [
      `# Forecast AI Dynamic Cohort Report - Dataset: ${dataset.name}`,
      `# Cohort Group: ${result.config.cohort_display_name}, Period: ${result.config.period}, Records: ${result.kpis.total_records}`,
      cols.join(','),
      ...result.cohort_matrix.map((row: any) => cols.map((c) => row[c] ?? '').join(',')),
    ];
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `cohort_evaluation_${dataset.name || 'report'}.csv`;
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
    a.download = `cohort_drilldown_${result.drilldown.cohort}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const allCols = schema?.all_columns || [];
  const statusChoices = statusCol && schema?.status_values[statusCol] ? schema.status_values[statusCol] : [];

  return (
    <div className="space-y-5">
      {/* ==================== TOP CONTROL BAR ==================== */}
      <div className="enterprise-card flex flex-wrap items-center justify-between gap-3 rounded-2xl px-5 py-3.5">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700">
            <Database className="h-3.5 w-3.5 text-blue-600" />
            <span>{dataset.name}</span>
          </div>
          {result && (
            <span className="rounded-lg border border-blue-200 bg-blue-50 px-2.5 py-1 text-[11px] font-semibold text-blue-700">
              Cohort: {result.config.cohort_display_name}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Period Quick Switcher */}
          <div className="flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-xs">
            {PERIOD_OPTIONS.map((opt) => (
              <button
                key={opt.id}
                onClick={() => handlePeriodChange(opt.id)}
                className={`rounded-md px-2.5 py-1 font-semibold transition ${
                  period === opt.id
                    ? 'bg-white text-blue-700 shadow-2xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <button
            onClick={() => setShowMapping(!showMapping)}
            className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
              showMapping
                ? 'border-blue-500 bg-blue-50 text-blue-700'
                : 'border-slate-300 bg-white text-slate-700 hover:border-slate-400'
            }`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            Column Mapping
          </button>

          <button
            onClick={() => setShowFilters(!showFilters)}
            className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
              showFilters || activeFilterCount > 0
                ? 'border-blue-500 bg-blue-50 text-blue-700'
                : 'border-slate-300 bg-white text-slate-700 hover:border-slate-400'
            }`}
          >
            <Filter className="h-3.5 w-3.5" />
            Advanced Filters
            {activeFilterCount > 0 && (
              <span className="rounded-full bg-blue-600 px-1.5 py-0.2 text-[10px] text-white">
                {activeFilterCount}
              </span>
            )}
          </button>

          <button
            onClick={exportReportCsv}
            disabled={!result?.cohort_matrix.length}
            className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs transition hover:bg-blue-700 disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            Export Report
          </button>
        </div>
      </div>

      {/* ==================== COLUMN MAPPING CONFIGURATOR ==================== */}
      {showMapping && schema && (
        <Panel
          title="Dynamic Cohort Column Mapping & Specification Limits"
          subtitle="Map any dataset columns dynamically — zero hardcoded schemas or assumptions"
          right={
            <button
              onClick={() => runEvaluation()}
              disabled={loading}
              className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700"
            >
              <Play className="h-3.5 w-3.5" />
              Apply &amp; Evaluate
            </button>
          }
        >
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <SelectField
              label="Cohort Group Column"
              value={cohortCol}
              onChange={setCohortCol}
              options={[
                ...(dateCol ? [{ label: `Time Period (${period})`, value: '__time__' }] : []),
                ...allCols.map((c) => ({ label: c, value: c })),
              ]}
            />
            <SelectField
              label="Date / Timestamp (Optional)"
              value={dateCol}
              onChange={setDateCol}
              options={[{ label: '(None)', value: '' }, ...allCols.map((c) => ({ label: c, value: c }))]}
            />
            <SelectField
              label="Entity / Unique ID (Optional)"
              value={entityCol}
              onChange={setEntityCol}
              options={[{ label: '(None — Row Level)', value: '' }, ...allCols.map((c) => ({ label: c, value: c }))]}
            />
            <SelectField
              label="Category / Dimension (Breakdown)"
              value={dimensionCol}
              onChange={setDimensionCol}
              options={[{ label: '(None)', value: '' }, ...allCols.map((c) => ({ label: c, value: c }))]}
            />
            <SelectField
              label="Value / Numeric Metric (Optional)"
              value={valueCol}
              onChange={setValueCol}
              options={[{ label: '(None)', value: '' }, ...schema.candidates.value.map((c) => ({ label: c, value: c }))]}
            />
            <SelectField
              label="Status / Result Column (Optional)"
              value={statusCol}
              onChange={(v) => {
                setStatusCol(v);
                const vals = schema.status_values[v] || [];
                setPositiveValue(vals[0] || '');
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
            <div className="grid grid-cols-2 gap-2">
              <label className="flex flex-col gap-1 text-xs">
                <span className="font-semibold text-slate-600">LSL (Optional)</span>
                <input
                  type="number"
                  step="any"
                  placeholder="Lower spec"
                  value={lslInput}
                  onChange={(e) => setLslInput(e.target.value)}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-900"
                />
              </label>
              <label className="flex flex-col gap-1 text-xs">
                <span className="font-semibold text-slate-600">USL (Optional)</span>
                <input
                  type="number"
                  step="any"
                  placeholder="Upper spec"
                  value={uslInput}
                  onChange={(e) => setUslInput(e.target.value)}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-900"
                />
              </label>
            </div>
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3 text-xs">
            <label className="flex items-center gap-2 font-medium text-slate-700">
              <input
                type="checkbox"
                checked={deduplicate}
                onChange={(e) => setDeduplicate(e.target.checked)}
                className="h-4 w-4 rounded border-slate-300 accent-blue-600"
              />
              Deduplicate exact Entity + Date + Cohort records
            </label>
            <span className="text-slate-400">
              Missing values &amp; incompatible types are coerced safely; unavailable metrics display N/A.
            </span>
          </div>
        </Panel>
      )}

      {/* ==================== ADVANCED FILTERS DRAWER ==================== */}
      {showFilters && schema && (
        <Panel
          title="Advanced Cohort Filters"
          subtitle="Slice cohorts by date window, status, numeric range, or categorical dimensions"
          right={
            <div className="flex gap-2">
              <button
                onClick={() => {
                  setDateStart(schema.date_bounds?.min || '');
                  setDateEnd(schema.date_bounds?.max || '');
                  setStatusFilter('all');
                  setValueMin('');
                  setValueMax('');
                  setDimFilters({});
                  runEvaluation({
                    filters: {
                      date_start: schema.date_bounds?.min,
                      date_end: schema.date_bounds?.max,
                    },
                  });
                }}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-50"
              >
                Reset All
              </button>
              <button
                onClick={() => runEvaluation()}
                className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-blue-700"
              >
                <Play className="h-3.5 w-3.5" />
                Apply Filters
              </button>
            </div>
          }
        >
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
            {dateCol && (
              <>
                <label className="flex flex-col gap-1 text-xs">
                  <span className="font-semibold text-slate-600">Date Start</span>
                  <input
                    type="date"
                    value={dateStart}
                    onChange={(e) => setDateStart(e.target.value)}
                    className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
                  />
                </label>
                <label className="flex flex-col gap-1 text-xs">
                  <span className="font-semibold text-slate-600">Date End</span>
                  <input
                    type="date"
                    value={dateEnd}
                    onChange={(e) => setDateEnd(e.target.value)}
                    className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
                  />
                </label>
              </>
            )}
            {statusCol && (
              <SelectField
                label={`Filter ${statusCol}`}
                value={statusFilter}
                onChange={(v) => setStatusFilter(v as any)}
                options={[
                  { label: 'All Statuses', value: 'all' },
                  { label: `Only ${positiveValue || 'Pass'}`, value: 'positive' },
                  { label: 'Only Failed / Negative', value: 'negative' },
                ]}
              />
            )}
            {valueCol && (
              <>
                <label className="flex flex-col gap-1 text-xs">
                  <span className="font-semibold text-slate-600">Min {valueCol}</span>
                  <input
                    type="number"
                    step="any"
                    placeholder="No min"
                    value={valueMin}
                    onChange={(e) => setValueMin(e.target.value)}
                    className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
                  />
                </label>
                <label className="flex flex-col gap-1 text-xs">
                  <span className="font-semibold text-slate-600">Max {valueCol}</span>
                  <input
                    type="number"
                    step="any"
                    placeholder="No max"
                    value={valueMax}
                    onChange={(e) => setValueMax(e.target.value)}
                    className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
                  />
                </label>
              </>
            )}
          </div>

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
        </Panel>
      )}

      <ErrorAlert message={error} />
      {loading && <LoadingOverlay label="Computing dynamic cohort analytics, statistical tests & distributions..." />}

      {result && !loading && (
        <>
          {/* Data Quality / Unit Warning Notice */}
          {(result.data_quality.unit_warning ||
            result.data_quality.invalid_dates_coerced > 0 ||
            result.data_quality.invalid_values_coerced > 0 ||
            result.data_quality.duplicates_removed > 0) && (
            <div className="flex flex-wrap items-center gap-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-900">
              <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
              <span>
                {result.data_quality.unit_warning ||
                  `Data hygiene applied: ${result.data_quality.invalid_dates_coerced} invalid dates coerced, ${result.data_quality.invalid_values_coerced} non-numeric values coerced, ${result.data_quality.duplicates_removed} duplicates removed.`}
              </span>
            </div>
          )}

          {/* ==================== DYNAMIC KPI CARDS ==================== */}
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <KpiCard
              label="Total Records"
              value={result.kpis.total_records.toLocaleString()}
              sub={
                result.data_quality.filtered_rows < result.data_quality.raw_rows
                  ? `Filtered from ${result.data_quality.raw_rows.toLocaleString()} total`
                  : `100% of dataset included`
              }
              accent="indigo"
              icon={<Database className="h-4 w-4" />}
            />

            {result.config.has_status ? (
              <KpiCard
                label="Pass / Success Rate"
                value={result.kpis.pass_rate_pct !== null ? `${result.kpis.pass_rate_pct}%` : 'N/A'}
                sub={
                  result.kpis.pass_rate_delta_pct !== null
                    ? `${result.kpis.pass_rate_delta_pct >= 0 ? '↑ +' : '↓ '}${result.kpis.pass_rate_delta_pct}% vs prior period`
                    : `${result.kpis.passed_count?.toLocaleString() ?? 0} passed`
                }
                accent="emerald"
                icon={<CheckCircle2 className="h-4 w-4" />}
              />
            ) : (
              <KpiCard
                label={result.config.value_col ? `Avg ${result.config.value_col}` : 'Avg Metric'}
                value={
                  result.kpis.avg_value !== null
                    ? result.kpis.avg_value.toLocaleString(undefined, { maximumFractionDigits: 2 })
                    : 'N/A'
                }
                sub={
                  result.kpis.value_growth_pct !== null
                    ? `${result.kpis.value_growth_pct >= 0 ? '↑ +' : '↓ '}${result.kpis.value_growth_pct}% vs prior period`
                    : result.kpis.median_value !== null
                    ? `Median: ${result.kpis.median_value.toLocaleString()}`
                    : 'No numeric metric mapped'
                }
                accent="emerald"
                icon={<BarChart3 className="h-4 w-4" />}
              />
            )}

            {result.config.has_status ? (
              <KpiCard
                label="Failed / Flagged"
                value={result.kpis.failed_count !== null ? result.kpis.failed_count.toLocaleString() : 'N/A'}
                sub={
                  result.kpis.fail_rate_pct !== null
                    ? `${result.kpis.fail_rate_pct}% failure rate`
                    : undefined
                }
                accent="rose"
                icon={<AlertTriangle className="h-4 w-4" />}
              />
            ) : (
              <KpiCard
                label={result.config.has_spec_limits ? 'Out of Spec' : 'Metric Std Dev'}
                value={
                  result.config.has_spec_limits
                    ? result.kpis.oos_count !== null
                      ? result.kpis.oos_count.toLocaleString()
                      : 'N/A'
                    : result.kpis.std_value !== null
                    ? result.kpis.std_value.toLocaleString(undefined, { maximumFractionDigits: 2 })
                    : 'N/A'
                }
                sub={
                  result.config.has_spec_limits && result.kpis.oos_pct !== null
                    ? `${result.kpis.oos_pct}% outside LSL/USL`
                    : result.kpis.total_value !== null
                    ? `Sum: ${result.kpis.total_value.toLocaleString()}`
                    : undefined
                }
                accent="rose"
                icon={<AlertTriangle className="h-4 w-4" />}
              />
            )}

            <KpiCard
              label={`Cohorts (${result.config.cohort_display_name})`}
              value={result.kpis.unique_cohorts.toLocaleString()}
              sub={
                result.kpis.avg_period_1_retention !== null
                  ? `P1 Retention: ${result.kpis.avg_period_1_retention}%`
                  : result.kpis.unique_entities !== null
                  ? `${result.kpis.unique_entities.toLocaleString()} unique ${result.config.entity_col}`
                  : 'Row-level grouping'
              }
              accent="cyan"
              icon={<Layers className="h-4 w-4" />}
            />
          </div>

          {/* ==================== ROW 1: DIMENSION PERFORMANCE + TREND OVER TIME ==================== */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <Panel
              title={
                result.config.has_status
                  ? `Quality Performance by ${result.config.dimension_col || result.config.cohort_display_name}`
                  : `${result.config.value_col || 'Volume'} Performance by ${result.config.dimension_col || result.config.cohort_display_name}`
              }
              subtitle="Grouped cohort/dimension benchmark"
              className="lg:col-span-6"
            >
              {result.dimension_performance.length > 0 ? (
                <PlotlyChart
                  height={285}
                  data={
                    result.config.has_status
                      ? [
                          {
                            type: 'bar',
                            name: 'Pass Rate %',
                            x: result.dimension_performance.map((d) => d.dimension),
                            y: result.dimension_performance.map((d) => d.pass_rate_pct),
                            text: result.dimension_performance.map((d) =>
                              d.pass_rate_pct !== null ? `${d.pass_rate_pct.toFixed(1)}%` : ''
                            ),
                            textposition: 'outside',
                            marker: { color: '#2563EB' },
                          },
                          {
                            type: 'bar',
                            name: 'Failure Rate %',
                            x: result.dimension_performance.map((d) => d.dimension),
                            y: result.dimension_performance.map((d) => d.fail_rate_pct),
                            marker: { color: '#EF4444' },
                          },
                        ]
                      : [
                          {
                            type: 'bar',
                            name: result.config.value_col || 'Count',
                            x: result.dimension_performance.map((d) => d.dimension),
                            y: result.dimension_performance.map((d) =>
                              d.avg_value !== null ? d.avg_value : d.count
                            ),
                            marker: { color: '#2563EB' },
                          },
                        ]
                  }
                  layout={{
                    barmode: 'group',
                    margin: { t: 28, r: 16, b: 48, l: 48 },
                    yaxis: {
                      title: result.config.has_status ? 'Rate (%)' : result.config.value_col || 'Records',
                      range: result.config.has_status ? [0, 112] : undefined,
                    },
                  }}
                />
              ) : (
                <div className="flex h-[285px] items-center justify-center text-xs text-slate-400">
                  N/A — Map a Category / Dimension column to compare across groups.
                </div>
              )}
            </Panel>

            <Panel
              title={
                result.config.has_status
                  ? 'Failure Rate Trend Over Time'
                  : result.config.value_col
                  ? `${result.config.value_col} Trend Over Time`
                  : 'Volume Trend Over Time'
              }
              subtitle="Anomalous periods highlighted automatically"
              className="lg:col-span-6"
              right={
                <div className="flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-[11px]">
                  {(['D', 'W', 'M'] as const).map((p) => (
                    <button
                      key={p}
                      onClick={() => handlePeriodChange(p)}
                      className={`rounded px-2 py-0.5 font-semibold ${
                        period === p ? 'bg-white text-blue-700 shadow-2xs' : 'text-slate-600'
                      }`}
                    >
                      {p === 'D' ? 'Daily' : p === 'W' ? 'Weekly' : 'Monthly'}
                    </button>
                  ))}
                </div>
              }
            >
              {result.trend_series.length > 0 ? (
                <PlotlyChart
                  height={285}
                  data={[
                    {
                      type: 'scatter',
                      mode: 'lines+markers+text',
                      name: result.config.has_status ? 'Failure Rate %' : result.config.value_col || 'Count',
                      x: result.trend_series.map((t) => t.period),
                      y: result.trend_series.map((t) =>
                        result.config.has_status
                          ? t.fail_rate_pct
                          : t.avg_value !== null
                          ? t.avg_value
                          : t.count
                      ),
                      text: result.trend_series.map((t) =>
                        result.config.has_status && t.fail_rate_pct !== null
                          ? `${t.fail_rate_pct.toFixed(1)}%`
                          : ''
                      ),
                      textposition: 'top center',
                      line: { color: '#2563EB', width: 2.5 },
                      marker: {
                        size: result.trend_series.map((t) => (t.is_anomaly ? 10 : 6)),
                        color: result.trend_series.map((t) => (t.is_anomaly ? '#E11D48' : '#2563EB')),
                      },
                      fill: 'tozeroy',
                      fillcolor: 'rgba(37, 99, 235, 0.08)',
                    },
                  ]}
                  layout={{
                    margin: { t: 28, r: 18, b: 46, l: 48 },
                    yaxis: { title: result.config.has_status ? 'Failure Rate (%)' : result.config.value_col || 'Count' },
                  }}
                />
              ) : (
                <div className="flex h-[285px] items-center justify-center text-xs text-slate-400">
                  N/A — Map a Date / Timestamp column to enable time-series trend analysis.
                </div>
              )}
            </Panel>
          </div>

          {/* ==================== ROW 2: COHORT MATRIX + DISTRIBUTION DONUT ==================== */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <Panel
              title={`Cohort Matrix — ${result.config.cohort_display_name}`}
              subtitle="Click any cohort row to drill down into records and trends"
              className="lg:col-span-8"
              right={
                <div className="flex flex-wrap items-center gap-2">
                  {result.survival_matrix && (
                    <div className="flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-[11px]">
                      <button
                        onClick={() => setMatrixTab('scorecard')}
                        className={`rounded px-2.5 py-1 font-semibold ${
                          matrixTab === 'scorecard' ? 'bg-white text-blue-700 shadow-2xs' : 'text-slate-600'
                        }`}
                      >
                        Cohort Scorecard
                      </button>
                      <button
                        onClick={() => setMatrixTab('retention')}
                        className={`rounded px-2.5 py-1 font-semibold ${
                          matrixTab === 'retention' ? 'bg-white text-blue-700 shadow-2xs' : 'text-slate-600'
                        }`}
                      >
                        Retention Matrix
                      </button>
                    </div>
                  )}
                  {matrixTab === 'scorecard' && (
                    <div className="relative">
                      <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
                      <input
                        type="text"
                        placeholder="Search cohorts..."
                        value={matrixSearch}
                        onChange={(e) => setMatrixSearch(e.target.value)}
                        className="rounded-lg border border-slate-200 bg-slate-50 py-1.5 pl-8 pr-2.5 text-xs text-slate-800 outline-none focus:border-blue-500 focus:bg-white"
                      />
                    </div>
                  )}
                </div>
              }
            >
              {matrixTab === 'scorecard' ? (
                <div className="max-h-[340px] overflow-auto rounded-xl border border-slate-200">
                  <table className="w-full text-left text-xs">
                    <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase tracking-wider text-slate-600">
                      <tr>
                        <th className="px-3 py-2.5">{result.config.cohort_display_name}</th>
                        <th className="px-3 py-2.5 text-right">Total</th>
                        {result.config.has_status && (
                          <>
                            <th className="px-3 py-2.5 text-center">Pass Rate</th>
                            <th className="px-3 py-2.5 text-center">Failure Rate</th>
                          </>
                        )}
                        {result.config.value_col && !result.data_quality.unit_warning && (
                          <>
                            <th className="px-3 py-2.5 text-right">Avg {result.config.value_col}</th>
                            <th className="px-3 py-2.5 text-right">Std Dev</th>
                          </>
                        )}
                        {result.config.has_spec_limits ? (
                          <th className="px-3 py-2.5 text-right">Out of Spec</th>
                        ) : (
                          <th className="px-3 py-2.5 text-right">Share %</th>
                        )}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 bg-white">
                      {filteredMatrixRows.map((row) => {
                        const isSelected = drilldownCohort === row.cohort;
                        return (
                          <tr
                            key={row.cohort}
                            onClick={() => handleDrilldown(row.cohort)}
                            className={`cursor-pointer transition ${
                              isSelected ? 'bg-blue-50/90' : 'hover:bg-slate-50'
                            }`}
                          >
                            <td className="px-3 py-2.5 font-mono font-bold text-slate-900">{row.cohort}</td>
                            <td className="tabular-nums px-3 py-2.5 text-right font-medium text-slate-700">
                              {row.total_count.toLocaleString()}
                            </td>
                            {result.config.has_status && (
                              <>
                                <td
                                  style={heatTintPass(row.pass_rate_pct)}
                                  className="tabular-nums px-3 py-2.5 text-center font-bold"
                                >
                                  {row.pass_rate_pct !== null ? `${row.pass_rate_pct.toFixed(1)}%` : 'N/A'}
                                </td>
                                <td
                                  style={heatTintFail(row.fail_rate_pct)}
                                  className="tabular-nums px-3 py-2.5 text-center font-bold"
                                >
                                  {row.fail_rate_pct !== null ? `${row.fail_rate_pct.toFixed(1)}%` : 'N/A'}
                                </td>
                              </>
                            )}
                            {result.config.value_col && !result.data_quality.unit_warning && (
                              <>
                                <td className="tabular-nums px-3 py-2.5 text-right font-mono text-slate-800">
                                  {row.avg_value !== null ? row.avg_value.toLocaleString() : 'N/A'}
                                </td>
                                <td className="tabular-nums px-3 py-2.5 text-right font-mono text-slate-500">
                                  {row.std_value !== null ? row.std_value.toLocaleString() : 'N/A'}
                                </td>
                              </>
                            )}
                            {result.config.has_spec_limits ? (
                              <td className="tabular-nums px-3 py-2.5 text-right font-semibold text-rose-700">
                                {row.oos_count !== null ? row.oos_count : 'N/A'}
                              </td>
                            ) : (
                              <td className="tabular-nums px-3 py-2.5 text-right font-semibold text-slate-600">
                                {row.share_pct}%
                              </td>
                            )}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                result.survival_matrix && (
                  <div className="max-h-[340px] overflow-auto rounded-xl border border-slate-200">
                    <table className="w-full border-collapse text-center text-xs">
                      <thead className="sticky top-0 z-10 bg-slate-100 text-[11px] font-semibold text-slate-600">
                        <tr>
                          <th className="sticky left-0 z-20 border-b border-r border-slate-200 bg-slate-100 px-3 py-2 text-left">
                            Cohort
                          </th>
                          <th className="border-b border-r border-slate-200 px-2 py-2">Size</th>
                          {result.survival_matrix.periods.map((p) => (
                            <th key={p} className="border-b border-slate-200 px-2.5 py-2 font-mono">
                              P{p}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200 bg-white">
                        {result.survival_matrix.cohorts.map((coh, rIdx) => (
                          <tr key={coh}>
                            <td className="sticky left-0 z-10 whitespace-nowrap border-r border-slate-200 bg-white px-3 py-2 text-left font-mono font-bold text-slate-800">
                              {coh}
                            </td>
                            <td className="tabular-nums border-r border-slate-200 bg-slate-50 px-2 py-2 font-semibold text-slate-700">
                              {result.survival_matrix!.cohort_sizes[rIdx]}
                            </td>
                            {result.survival_matrix!.matrix[rIdx].map((val, cIdx) => (
                              <td
                                key={cIdx}
                                style={survivalCellStyle(val)}
                                title={
                                  val !== null
                                    ? `${coh} · P${result.survival_matrix!.periods[cIdx]}: ${val}% (${result.survival_matrix!.counts_matrix[rIdx][cIdx]} active)`
                                    : ''
                                }
                                className="tabular-nums border border-white/60 px-2 py-2 font-semibold"
                              >
                                {val !== null ? `${val.toFixed(1)}%` : ''}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )
              )}
            </Panel>

            <Panel
              title={result.distribution_donut.mode === 'status' ? 'Pass / Fail Distribution' : 'Cohort Share Distribution'}
              subtitle="Proportional breakdown of filtered records"
              className="lg:col-span-4"
            >
              <PlotlyChart
                height={330}
                data={[
                  {
                    type: 'pie',
                    hole: 0.62,
                    labels: result.distribution_donut.slices.map((s) => s.label),
                    values: result.distribution_donut.slices.map((s) => s.count),
                    marker: { colors: result.distribution_donut.slices.map((s) => s.color) },
                    textinfo: 'percent',
                    hoverinfo: 'label+value+percent',
                  },
                ]}
                layout={{
                  margin: { t: 15, r: 15, b: 45, l: 15 },
                  showlegend: true,
                  legend: { orientation: 'h', y: -0.1, x: 0.5, xanchor: 'center' },
                  annotations: [
                    {
                      text: `<b>${result.distribution_donut.center_value}</b><br><span style="font-size:11px;color:#64748B">${result.distribution_donut.center_label}</span>`,
                      x: 0.5,
                      y: 0.5,
                      font: { size: 17, color: '#0F172A' },
                      showarrow: false,
                    },
                  ],
                }}
              />
            </Panel>
          </div>

          {/* ==================== ROW 3: KEY INSIGHTS + PROCESS CAPABILITY + TOP CONTRIBUTORS ==================== */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Key Insights */}
            <Panel title="Key Insights & Pattern Detection" subtitle="Statistical & anomaly findings" className="lg:col-span-4">
              <div className="space-y-2.5">
                {result.insights.map((ins, idx) => {
                  const icon =
                    ins.severity === 'alert' || ins.severity === 'warning' ? (
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                    ) : ins.severity === 'success' ? (
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                    ) : (
                      <Lightbulb className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
                    );
                  const bg =
                    ins.severity === 'alert'
                      ? 'border-rose-200 bg-rose-50/70'
                      : ins.severity === 'warning'
                      ? 'border-amber-200 bg-amber-50/70'
                      : ins.severity === 'success'
                      ? 'border-emerald-200 bg-emerald-50/70'
                      : 'border-slate-200 bg-slate-50/80';
                  return (
                    <div key={idx} className={`flex items-start gap-2.5 rounded-xl border p-3 text-xs leading-relaxed text-slate-700 ${bg}`}>
                      {icon}
                      <span>{ins.text}</span>
                    </div>
                  );
                })}
              </div>
            </Panel>

            {/* Process Capability & Distribution Histogram */}
            <Panel
              title="Process Capability & Distribution"
              subtitle={result.capability ? `Distribution of ${result.capability.value_col}` : 'Numeric metric required'}
              className="lg:col-span-4"
            >
              {result.capability ? (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-12 items-center">
                  <div className="sm:col-span-8">
                    {(() => {
                      const cap = result.capability!;
                      const labels = cap.histogram.counts.map(
                        (_, i) => (cap.histogram.edges[i] + cap.histogram.edges[i + 1]) / 2
                      );
                      const shapes: any[] = [];
                      if (cap.lsl !== null) {
                        shapes.push({
                          type: 'line',
                          x0: cap.lsl,
                          x1: cap.lsl,
                          y0: 0,
                          y1: 1,
                          yref: 'paper',
                          line: { color: '#EF4444', width: 2, dash: 'dash' },
                        });
                      }
                      if (cap.usl !== null) {
                        shapes.push({
                          type: 'line',
                          x0: cap.usl,
                          x1: cap.usl,
                          y0: 0,
                          y1: 1,
                          yref: 'paper',
                          line: { color: '#10B981', width: 2, dash: 'dash' },
                        });
                      }
                      return (
                        <PlotlyChart
                          height={230}
                          data={[
                            {
                              type: 'bar',
                              name: 'Data',
                              x: labels,
                              y: cap.histogram.counts,
                              marker: { color: '#3B82F6', opacity: 0.85 },
                            },
                          ]}
                          layout={{
                            margin: { t: 15, r: 10, b: 36, l: 38 },
                            showlegend: false,
                            shapes,
                          }}
                        />
                      );
                    })()}
                  </div>
                  <div className="space-y-2 sm:col-span-4">
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-2.5 text-center">
                      <div className="text-[10px] font-bold uppercase text-slate-400">Cp</div>
                      <div className="tabular-nums text-lg font-extrabold text-slate-900">
                        {result.capability.cp !== null ? result.capability.cp.toFixed(2) : 'N/A'}
                      </div>
                    </div>
                    <div className="rounded-xl border border-slate-200 bg-slate-50 p-2.5 text-center">
                      <div className="text-[10px] font-bold uppercase text-slate-400">Cpk</div>
                      <div className="tabular-nums text-lg font-extrabold text-slate-900">
                        {result.capability.cpk !== null ? result.capability.cpk.toFixed(2) : 'N/A'}
                      </div>
                    </div>
                    <div
                      className={`rounded-lg px-2 py-1 text-center text-xs font-bold ${
                        result.capability.rating === 'Excellent' || result.capability.rating === 'Good'
                          ? 'bg-emerald-100 text-emerald-800'
                          : result.capability.rating === 'Marginal'
                          ? 'bg-amber-100 text-amber-800'
                          : result.capability.rating === 'Needs Action'
                          ? 'bg-rose-100 text-rose-800'
                          : 'bg-slate-100 text-slate-600'
                      }`}
                    >
                      {result.capability.rating}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="flex h-[220px] flex-col items-center justify-center gap-1.5 text-center text-xs text-slate-400">
                  <Info className="h-5 w-5" />
                  <span>
                    {result.data_quality.unit_warning
                      ? 'N/A — Filter to a single unit to compute Cp/Cpk.'
                      : 'N/A — Map a numeric Value column & optional LSL/USL.'}
                  </span>
                </div>
              )}
            </Panel>

            {/* Top Failure / Risk Contributors */}
            <Panel
              title={result.config.has_status ? 'Top Failure Contributors' : 'Top Performance Variance'}
              subtitle="Click cohort entries to drill down"
              className="lg:col-span-4"
            >
              {result.top_contributors.length > 0 ? (
                <div className="space-y-2.5">
                  {(() => {
                    const maxScore = Math.max(
                      1,
                      ...result.top_contributors.map((c) => Math.abs(c.score))
                    );
                    return result.top_contributors.slice(0, 5).map((item, idx) => {
                      const pctWidth = result.config.has_status
                        ? Math.min(100, Math.max(6, item.score))
                        : Math.min(100, Math.max(8, (Math.abs(item.score) / maxScore) * 100));
                      return (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => item.is_cohort && handleDrilldown(item.value_key)}
                          className={`w-full rounded-lg p-1.5 text-left transition ${
                            item.is_cohort ? 'hover:bg-blue-50/70 cursor-pointer' : 'cursor-default'
                          }`}
                        >
                          <div className="mb-1 flex items-center justify-between text-xs">
                            <span className="truncate font-semibold text-slate-800">{item.label}</span>
                            <span className="tabular-nums font-bold text-slate-900">
                              {result.config.has_status
                                ? `${item.score.toFixed(1)}%`
                                : `${item.score.toLocaleString()} (${item.deviation_pct !== undefined && item.deviation_pct >= 0 ? '+' : ''}${item.deviation_pct ?? 0}%)`}
                            </span>
                          </div>
                          <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                            <div
                              className={`h-full rounded-full ${
                                result.config.has_status ? 'bg-blue-600' : 'bg-teal-600'
                              }`}
                              style={{ width: `${pctWidth}%` }}
                            />
                          </div>
                        </button>
                      );
                    });
                  })()}
                </div>
              ) : (
                <div className="flex h-[200px] items-center justify-center text-xs text-slate-400">
                  N/A — Insufficient slice volume for contributor ranking.
                </div>
              )}
            </Panel>
          </div>

          {/* ==================== COHORT DRILL-DOWN INSPECTOR ==================== */}
          {result.drilldown && (
            <Panel
              title={`Drill-Down Inspector · ${result.drilldown.cohort}`}
              subtitle={`Inspecting ${result.drilldown.records.length} sampled records for this cohort`}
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
                    onClick={() => setDrilldownCohort(null)}
                    className="rounded-lg border border-slate-200 p-1.5 text-slate-500 hover:bg-slate-100"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              }
            >
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                {result.drilldown.trend.length > 0 && (
                  <div className="lg:col-span-5">
                    <PlotlyChart
                      height={250}
                      data={[
                        {
                          type: 'scatter',
                          mode: 'lines+markers',
                          name: result.config.has_status ? 'Pass Rate %' : result.config.value_col || 'Count',
                          x: result.drilldown.trend.map((t) => t.period),
                          y: result.drilldown.trend.map((t) =>
                            result.config.has_status
                              ? t.pass_rate_pct
                              : t.avg_value !== null
                              ? t.avg_value
                              : t.count
                          ),
                          line: { color: '#0D9488', width: 2.5 },
                        },
                      ]}
                      layout={{
                        title: { text: `${result.drilldown.cohort} Trend`, font: { size: 12 } },
                        margin: { t: 32, r: 14, b: 40, l: 44 },
                      }}
                    />
                  </div>
                )}

                <div className={result.drilldown.trend.length > 0 ? 'lg:col-span-7' : 'lg:col-span-12'}>
                  <div className="max-h-64 overflow-auto rounded-xl border border-slate-200">
                    <table className="w-full text-left text-xs">
                      <thead className="sticky top-0 bg-slate-100 text-slate-600">
                        <tr>
                          {result.drilldown.columns.slice(0, 8).map((c) => (
                            <th key={c} className="whitespace-nowrap px-3 py-2 font-semibold">
                              {c}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 bg-white">
                        {result.drilldown.records.slice(0, 30).map((rec, i) => (
                          <tr key={i} className="hover:bg-slate-50">
                            {result.drilldown!.columns.slice(0, 8).map((c) => (
                              <td key={c} className="tabular-nums whitespace-nowrap px-3 py-1.5 text-slate-700">
                                {String(rec[c] ?? '')}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </Panel>
          )}
        </>
      )}
    </div>
  );
};
