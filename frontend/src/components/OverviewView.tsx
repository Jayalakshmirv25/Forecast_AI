import React, { useEffect, useMemo, useState } from 'react';
import {
  Search,
  Database,
  CheckCircle2,
  AlertTriangle,
  Rows3,
  Columns3,
  Sparkles,
  ArrowRight,
  Cpu,
} from 'lucide-react';
import { api } from '../api';
import type { ActiveDatasetPayload, NavTab } from '../types';
import { KpiCard, Panel } from './UI';
import { PlotlyChart } from './PlotlyChart';

export const OverviewView: React.FC<{
  dataset: ActiveDatasetPayload;
  onNavigate: (tab: NavTab) => void;
}> = ({ dataset, onNavigate }) => {
  const profile = dataset.profile!;
  const [schemaSearch, setSchemaSearch] = useState('');
  const [roleFilter, setRoleFilter] = useState<string>('all');
  const [selectedHistCol, setSelectedHistCol] = useState<string>(
    profile.column_details.find((c) => c.role === 'numeric' && c.stats?.histogram)?.name || ''
  );
  const [tableSearch, setTableSearch] = useState('');
  const [aiBrief, setAiBrief] = useState<{
    findings: {
      category: string;
      headline: string;
      detail: string;
      action_tab: string;
      action_label: string;
    }[];
  } | null>(null);

  useEffect(() => {
    let active = true;
    api
      .getAiBrief(dataset.dataset_id || undefined)
      .then((res) => {
        if (active) setAiBrief(res);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [dataset.dataset_id]);

  const filteredColumns = useMemo(() => {
    return profile.column_details.filter((c) => {
      const matchName = c.name.toLowerCase().includes(schemaSearch.toLowerCase());
      const matchRole = roleFilter === 'all' || c.role === roleFilter;
      return matchName && matchRole;
    });
  }, [profile.column_details, schemaSearch, roleFilter]);

  const numericWithHist = profile.column_details.filter((c) => c.role === 'numeric' && c.stats?.histogram);
  const activeHist = numericWithHist.find((c) => c.name === selectedHistCol) || numericWithHist[0];

  const filteredPreview = useMemo(() => {
    if (!tableSearch.trim()) return dataset.preview;
    const q = tableSearch.toLowerCase();
    return dataset.preview.filter((row) =>
      Object.values(row).some((v) => String(v ?? '').toLowerCase().includes(q))
    );
  }, [dataset.preview, tableSearch]);

  return (
    <div className="space-y-6">
      {/* Executive KPI Strip */}
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
        <KpiCard
          label="Total Records"
          value={profile.rows.toLocaleString()}
          sub={`Source: ${dataset.source_type?.toUpperCase()}`}
          accent="indigo"
          icon={<Rows3 className="h-4 w-4" />}
        />
        <KpiCard
          label="Total Features"
          value={profile.columns}
          sub={`${profile.roles.numeric.length} numeric · ${profile.roles.categorical.length} cat · ${profile.roles.datetime.length} date`}
          accent="cyan"
          icon={<Columns3 className="h-4 w-4" />}
        />
        <KpiCard
          label="Data Quality Score"
          value={`${profile.quality_score}/100`}
          sub={`${profile.completeness_pct}% complete`}
          accent="emerald"
          icon={<CheckCircle2 className="h-4 w-4" />}
        />
        <KpiCard
          label="Missing Values"
          value={profile.missing_cells.toLocaleString()}
          sub="Across all columns"
          accent="amber"
          icon={<AlertTriangle className="h-4 w-4" />}
        />
        <KpiCard
          label="Duplicate Rows"
          value={profile.duplicate_rows.toLocaleString()}
          sub={`Footprint: ${profile.memory_mb} MB`}
          accent="rose"
          icon={<Database className="h-4 w-4" />}
        />
      </div>

      {/* Automated Forecast AI Intelligence Brief */}
      {aiBrief && aiBrief.findings.length > 0 && (
        <div className="rounded-2xl border border-blue-200/80 bg-gradient-to-r from-blue-50/80 via-white to-teal-50/50 p-5 shadow-xs">
          <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-blue-600 text-white shadow-xs">
                <Cpu className="h-4 w-4" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-slate-900">Forecast AI Automated Diagnostics</h3>
                <p className="text-xs text-slate-500">
                  Real-time statistical &amp; ML scan synthesized for <span className="font-semibold text-slate-700">{dataset.name}</span>
                </p>
              </div>
            </div>
            <button
              onClick={() => onNavigate('assistant')}
              className="flex items-center gap-1.5 rounded-lg border border-blue-200 bg-white px-3 py-1.5 text-xs font-semibold text-blue-700 hover:bg-blue-50"
            >
              <Sparkles className="h-3.5 w-3.5" />
              Ask AI Copilot
            </button>
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-4">
            {aiBrief.findings.map((f, idx) => (
              <div
                key={idx}
                className="flex flex-col justify-between rounded-xl border border-slate-200/80 bg-white p-3.5 shadow-2xs"
              >
                <div>
                  <span className="inline-block rounded-md bg-blue-50 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-blue-700">
                    {f.category}
                  </span>
                  <div className="mt-2 text-xs font-bold text-slate-900">{f.headline}</div>
                  <p className="mt-1 text-[11.5px] leading-relaxed text-slate-500">{f.detail}</p>
                </div>
                <button
                  onClick={() => onNavigate(f.action_tab as NavTab)}
                  className="mt-3 inline-flex items-center gap-1 text-[11px] font-semibold text-blue-600 hover:text-blue-800"
                >
                  {f.action_label}
                  <ArrowRight className="h-3 w-3" />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Searchable Schema Profiler */}
        <Panel
          title="Schema & Data Quality Profiler"
          subtitle="Auto-detected feature roles, completeness bars, and summary statistics"
          badge={`${filteredColumns.length} cols`}
          className="lg:col-span-7"
          right={
            <div className="flex flex-wrap items-center gap-2">
              <div className="relative">
                <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
                <input
                  type="text"
                  placeholder="Filter columns..."
                  value={schemaSearch}
                  onChange={(e) => setSchemaSearch(e.target.value)}
                  className="rounded-lg border border-slate-200 bg-slate-50 py-1.5 pl-8 pr-2.5 text-xs text-slate-800 outline-none focus:border-blue-500 focus:bg-white"
                />
              </div>
              <select
                value={roleFilter}
                onChange={(e) => setRoleFilter(e.target.value)}
                className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-700 outline-none"
              >
                <option value="all">All Roles</option>
                <option value="numeric">Numeric</option>
                <option value="datetime">Datetime</option>
                <option value="categorical">Categorical</option>
                <option value="id">ID</option>
              </select>
            </div>
          }
        >
          <div className="max-h-[380px] overflow-auto rounded-xl border border-slate-200">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-3 py-2.5 font-semibold">Column</th>
                  <th className="px-3 py-2.5 font-semibold">Role</th>
                  <th className="px-3 py-2.5 font-semibold">Completeness</th>
                  <th className="px-3 py-2.5 font-semibold">Unique</th>
                  <th className="px-3 py-2.5 font-semibold">Profile Summary</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {filteredColumns.map((col) => {
                  const completePct = Math.max(0, 100 - col.missing_pct);
                  return (
                    <tr key={col.name} className="hover:bg-blue-50/30">
                      <td className="px-3 py-2.5 font-mono font-semibold text-slate-900">{col.name}</td>
                      <td className="px-3 py-2.5">
                        <span
                          className={`inline-flex rounded-md px-2 py-0.5 text-[10px] font-bold uppercase ${
                            col.role === 'numeric'
                              ? 'border border-blue-200 bg-blue-50 text-blue-700'
                              : col.role === 'datetime'
                              ? 'border border-teal-200 bg-teal-50 text-teal-700'
                              : col.role === 'categorical'
                              ? 'border border-emerald-200 bg-emerald-50 text-emerald-700'
                              : 'border border-slate-200 bg-slate-100 text-slate-600'
                          }`}
                        >
                          {col.role}
                        </span>
                      </td>
                      <td className="px-3 py-2.5">
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 w-16 overflow-hidden rounded-full bg-slate-100">
                            <div
                              className={`h-full rounded-full ${
                                completePct > 95 ? 'bg-emerald-500' : completePct > 75 ? 'bg-amber-500' : 'bg-rose-500'
                              }`}
                              style={{ width: `${completePct}%` }}
                            />
                          </div>
                          <span className="tabular-nums text-[11px] text-slate-600">{completePct.toFixed(0)}%</span>
                        </div>
                      </td>
                      <td className="tabular-nums px-3 py-2.5 text-slate-700">{col.unique_count.toLocaleString()}</td>
                      <td className="px-3 py-2.5 text-slate-500">
                        {col.role === 'numeric' && col.stats.mean !== undefined
                          ? `μ = ${Number(col.stats.mean).toLocaleString(undefined, { maximumFractionDigits: 2 })} · [${Number(col.stats.min).toFixed(1)} .. ${Number(col.stats.max).toFixed(1)}]`
                          : col.role === 'datetime' && col.stats.min
                          ? `${String(col.stats.min).slice(0, 10)} → ${String(col.stats.max).slice(0, 10)}`
                          : col.stats.top_values?.[0]
                          ? `Top: ${col.stats.top_values[0].value} (${col.stats.top_values[0].count})`
                          : col.dtype}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Panel>

        {/* Interactive Feature Distribution Explorer */}
        <Panel
          title="Feature Distribution Explorer"
          subtitle="Inspect numeric variable histograms & dispersion"
          className="lg:col-span-5"
          right={
            numericWithHist.length > 0 && (
              <select
                value={activeHist?.name || ''}
                onChange={(e) => setSelectedHistCol(e.target.value)}
                className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-800 outline-none focus:border-blue-500"
              >
                {numericWithHist.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name}
                  </option>
                ))}
              </select>
            )
          }
        >
          {activeHist ? (
            <div className="space-y-3">
              <PlotlyChart
                height={295}
                data={[
                  {
                    type: 'bar',
                    x: activeHist.stats.histogram.counts.map(
                      (_: any, i: number) =>
                        `${Number(activeHist.stats.histogram.edges[i]).toFixed(1)}–${Number(
                          activeHist.stats.histogram.edges[i + 1]
                        ).toFixed(1)}`
                    ),
                    y: activeHist.stats.histogram.counts,
                    marker: { color: '#2563EB', opacity: 0.9 },
                  },
                ]}
                layout={{
                  margin: { t: 18, r: 16, b: 56, l: 48 },
                  xaxis: { tickangle: -30 },
                  yaxis: { title: 'Count' },
                }}
              />
              <div className="grid grid-cols-4 gap-2 rounded-xl border border-slate-200 bg-slate-50 p-2.5 text-center text-xs">
                <div>
                  <div className="text-[10px] uppercase text-slate-400">Mean</div>
                  <div className="tabular-nums font-bold text-slate-800">
                    {Number(activeHist.stats.mean).toLocaleString(undefined, { maximumFractionDigits: 2 })}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-slate-400">Median</div>
                  <div className="tabular-nums font-bold text-slate-800">
                    {Number(activeHist.stats.median).toLocaleString(undefined, { maximumFractionDigits: 2 })}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-slate-400">Std Dev</div>
                  <div className="tabular-nums font-bold text-slate-800">
                    {Number(activeHist.stats.std).toLocaleString(undefined, { maximumFractionDigits: 2 })}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-slate-400">Skew</div>
                  <div className="tabular-nums font-bold text-slate-800">
                    {Number(activeHist.stats.skew).toFixed(2)}
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="py-16 text-center text-xs text-slate-400">No numeric distributions available.</div>
          )}
        </Panel>
      </div>

      {/* Data Explorer Table */}
      <Panel
        title={`Data Explorer · ${dataset.name}`}
        subtitle={`Inspecting top ${filteredPreview.length} of ${profile.rows.toLocaleString()} loaded records`}
        right={
          <div className="flex items-center gap-2">
            <div className="relative">
              <Search className="absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
              <input
                type="text"
                placeholder="Search preview rows..."
                value={tableSearch}
                onChange={(e) => setTableSearch(e.target.value)}
                className="rounded-lg border border-slate-200 bg-slate-50 py-1.5 pl-8 pr-3 text-xs text-slate-800 outline-none focus:border-blue-500 focus:bg-white"
              />
            </div>
            <button
              onClick={() => onNavigate('assistant')}
              className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-700"
            >
              <Sparkles className="h-3.5 w-3.5" />
              Query with AI
            </button>
          </div>
        }
      >
        <div className="max-h-80 overflow-auto rounded-xl border border-slate-200">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] uppercase tracking-wider text-slate-500">
              <tr>
                {profile.column_details.map((c) => (
                  <th key={c.name} className="whitespace-nowrap px-3 py-2.5 font-semibold">
                    {c.name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {filteredPreview.map((row, idx) => (
                <tr key={idx} className="hover:bg-blue-50/30">
                  {profile.column_details.map((c) => (
                    <td key={c.name} className="tabular-nums whitespace-nowrap px-3 py-2 text-slate-700">
                      {row[c.name] !== null && row[c.name] !== undefined ? (
                        String(row[c.name])
                      ) : (
                        <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] text-slate-400">null</span>
                      )}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
};
