import React, { useEffect, useState } from 'react';
import {
  Database,
  LayoutDashboard,
  Grid3X3,
  Activity,
  BarChart3,
  GitBranch,
  TrendingUp,
  Bot,
  Sparkles,
  PlusCircle,
  CheckCircle2,
} from 'lucide-react';
import { api } from './api';
import type { ActiveDatasetPayload, DatasetSummary, NavTab } from './types';
import { DataHubView } from './components/DataHubView';
import { OverviewView } from './components/OverviewView';
import { CohortView } from './components/CohortView';
import { TrendsAnomaliesView } from './components/TrendsAnomaliesView';
import { SegmentView } from './components/SegmentView';
import { RelationshipView } from './components/RelationshipView';
import { ForecastPredictView } from './components/ForecastPredictView';
import { AssistantView } from './components/AssistantView';

const NAV_GROUPS: {
  group: string;
  items: { id: NavTab; label: string; icon: React.ComponentType<any> }[];
}[] = [
  {
    group: 'Data',
    items: [
      { id: 'data', label: 'Data Connections', icon: Database },
      { id: 'overview', label: 'Executive Profiler', icon: LayoutDashboard },
    ],
  },
  {
    group: 'Analytics',
    items: [
      { id: 'cohort', label: 'Cohort Evaluation', icon: Grid3X3 },
      { id: 'trends', label: 'Trends & Anomalies', icon: Activity },
      { id: 'segments', label: 'Segment Comparison', icon: BarChart3 },
      { id: 'relationships', label: 'Relationship Perf.', icon: GitBranch },
    ],
  },
  {
    group: 'Intelligence',
    items: [
      { id: 'forecast', label: 'Forecast & Predict', icon: TrendingUp },
      { id: 'assistant', label: 'AI Assistant', icon: Bot },
    ],
  },
];

const ALL_ITEMS = NAV_GROUPS.flatMap((g) => g.items);

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('data');
  const [activeDataset, setActiveDataset] = useState<ActiveDatasetPayload | null>(null);
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);

  const refreshDatasets = async () => {
    try {
      const listRes = await api.getDatasets();
      setDatasets(listRes.datasets);
      const act = await api.getActiveDataset();
      setActiveDataset(act);
    } catch {
      // Backend starting
    }
  };

  useEffect(() => {
    refreshDatasets();
  }, []);

  const hasData = Boolean(activeDataset?.dataset_id && activeDataset?.profile);
  const currentMeta = ALL_ITEMS.find((n) => n.id === activeTab);

  return (
    <div className="flex min-h-screen bg-[#F4F6FA] text-slate-900">
      {/* Clean Enterprise Sidebar */}
      <aside className="sticky top-0 flex h-screen w-60 shrink-0 flex-col border-r border-slate-200 bg-white">
        <div className="flex items-center gap-2.5 border-b border-slate-200 px-5 py-4">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-blue-600 to-teal-500 shadow-xs">
            <Sparkles className="h-4 w-4 text-white" />
          </div>
          <span className="font-display text-base font-extrabold tracking-tight text-slate-900">
            Forecast <span className="text-blue-600">AI</span>
          </span>
        </div>

        <nav className="flex-1 space-y-5 overflow-y-auto px-3 py-4">
          {NAV_GROUPS.map((grp) => (
            <div key={grp.group}>
              <div className="mb-1.5 px-3 text-[10px] font-bold uppercase tracking-wider text-slate-400">
                {grp.group}
              </div>
              <div className="space-y-0.5">
                {grp.items.map((item) => {
                  const Icon = item.icon;
                  const disabled = item.id !== 'data' && !hasData;
                  const isActive = activeTab === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => !disabled && setActiveTab(item.id)}
                      disabled={disabled}
                      className={`group flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left text-[13px] font-medium transition ${
                        isActive
                          ? 'bg-blue-50 font-semibold text-blue-700'
                          : disabled
                          ? 'cursor-not-allowed opacity-40 text-slate-400'
                          : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                      }`}
                    >
                      <Icon
                        className={`h-4 w-4 shrink-0 ${
                          isActive ? 'text-blue-600' : 'text-slate-400 group-hover:text-slate-700'
                        }`}
                      />
                      <span className="truncate">{item.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        <div className="border-t border-slate-200 p-3">
          {hasData ? (
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs">
              <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-emerald-700">
                <CheckCircle2 className="h-3 w-3 text-emerald-600" />
                Active Dataset
              </div>
              <div className="mt-1 truncate font-semibold text-slate-900">{activeDataset?.name}</div>
              <div className="tabular-nums mt-0.5 text-[11px] text-slate-500">
                {activeDataset?.profile?.rows.toLocaleString()} rows × {activeDataset?.profile?.columns} cols
              </div>
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50 p-3 text-center text-[11px] text-slate-500">
              No active dataset connected
            </div>
          )}
        </div>
      </aside>

      {/* Main Workspace */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white/95 px-6 py-3.5 backdrop-blur-md">
          <div>
            <div className="flex items-center gap-2 text-[11px] font-medium text-slate-400">
              <span>Forecast AI</span>
              <span>/</span>
              <span className="text-blue-600">{currentMeta?.label}</span>
            </div>
            <h1 className="font-display text-lg font-bold tracking-tight text-slate-900">
              {currentMeta?.label}
            </h1>
          </div>

          <div className="flex items-center gap-2.5">
            {hasData && (
              <>
                <select
                  value={activeDataset?.dataset_id || ''}
                  onChange={async (e) => {
                    if (!e.target.value) return;
                    const res = await api.activateDataset(e.target.value);
                    setActiveDataset(res);
                    refreshDatasets();
                  }}
                  className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-800 outline-none hover:border-slate-300"
                >
                  {datasets.map((d) => (
                    <option key={d.dataset_id} value={d.dataset_id}>
                      {d.name} ({d.rows.toLocaleString()} rows)
                    </option>
                  ))}
                </select>
                <div className="hidden items-center gap-1.5 rounded-lg border border-emerald-200 bg-emerald-50 px-2.5 py-1.5 text-xs font-semibold text-emerald-700 md:flex">
                  <span>Quality {activeDataset?.profile?.quality_score}/100</span>
                </div>
              </>
            )}
            <button
              onClick={() => setActiveTab('data')}
              className="flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-xs transition hover:bg-blue-700"
            >
              <PlusCircle className="h-3.5 w-3.5" />
              Connect Data
            </button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] flex-1 p-6">
          {activeTab === 'data' && (
            <DataHubView
              datasets={datasets}
              onDatasetLoaded={(payload) => {
                setActiveDataset(payload);
                if (payload?.dataset_id) {
                  setActiveTab('overview');
                }
              }}
              onRefreshList={refreshDatasets}
            />
          )}
          {activeTab === 'overview' && hasData && (
            <OverviewView
              key={`ov_${activeDataset!.dataset_id}`}
              dataset={activeDataset!}
              onNavigate={(tab) => setActiveTab(tab)}
            />
          )}
          {activeTab === 'cohort' && hasData && (
            <CohortView key={`coh_${activeDataset!.dataset_id}`} dataset={activeDataset!} />
          )}
          {activeTab === 'trends' && hasData && (
            <TrendsAnomaliesView key={`tr_${activeDataset!.dataset_id}`} dataset={activeDataset!} />
          )}
          {activeTab === 'segments' && hasData && (
            <SegmentView key={`seg_${activeDataset!.dataset_id}`} dataset={activeDataset!} />
          )}
          {activeTab === 'relationships' && hasData && (
            <RelationshipView key={`rel_${activeDataset!.dataset_id}`} dataset={activeDataset!} />
          )}
          {activeTab === 'forecast' && hasData && (
            <ForecastPredictView key={`fc_${activeDataset!.dataset_id}`} dataset={activeDataset!} />
          )}
          {activeTab === 'assistant' && hasData && (
            <AssistantView key={`ai_${activeDataset!.dataset_id}`} dataset={activeDataset!} />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
