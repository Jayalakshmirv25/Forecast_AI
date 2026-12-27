import React, { useState } from 'react';
import {
  Database,
  Upload,
  FileSpreadsheet,
  CheckCircle2,
  Play,
  Trash2,
  RefreshCw,
  Table as TableIcon,
  Sparkles,
  Server,
  HardDrive,
  Layers,
} from 'lucide-react';
import { api } from '../api';
import type {
  ActiveDatasetPayload,
  DBConnectionConfig,
  DBTableInfo,
  DatasetSummary,
} from '../types';
import { ErrorAlert, Panel } from './UI';

interface DataHubViewProps {
  datasets: DatasetSummary[];
  onDatasetLoaded: (payload: ActiveDatasetPayload) => void;
  onRefreshList: () => void;
}

const DB_ENGINES: {
  id: DBConnectionConfig['db_type'];
  label: string;
  desc: string;
  port?: number;
}[] = [
    { id: 'postgresql', label: 'PostgreSQL', desc: 'Enterprise RDBMS', port: 5432 },
    { id: 'mysql', label: 'MySQL / MariaDB', desc: 'Transactional SQL', port: 3306 },
    { id: 'sqlite', label: 'SQLite', desc: 'Local .db / .sqlite' },
    { id: 'duckdb', label: 'DuckDB', desc: 'Columnar OLAP' },
    { id: 'mssql', label: 'SQL Server', desc: 'Microsoft T-SQL', port: 1433 },
    { id: 'custom', label: 'Custom URI', desc: 'Any SQLAlchemy URL' },
  ];

export const DataHubView: React.FC<DataHubViewProps> = ({
  datasets,
  onDatasetLoaded,
  onRefreshList,
}) => {
  const [sourceMode, setSourceMode] = useState<'file' | 'database'>('file');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [successMsg, setSuccessMsg] = useState<string | null>(null);

  const [pendingFile, setPendingFile] = useState<File | null>(null);
  const [excelSheets, setExcelSheets] = useState<string[]>([]);
  const [selectedSheet, setSelectedSheet] = useState<string>('');

  const [dbConfig, setDbConfig] = useState<DBConnectionConfig>({
    db_type: 'postgresql',
    host: '',
    port: 5432,
    database: '',
    username: '',
    password: '',
    file_path: '',
    connection_url: '',
  });
  const [tables, setTables] = useState<DBTableInfo[]>([]);
  const [selectedTable, setSelectedTable] = useState<string>('');
  const [sqlQuery, setSqlQuery] = useState<string>('');
  const [datasetAlias, setDatasetAlias] = useState<string>('');
  const [rowLimit, setRowLimit] = useState<number>(50000);
  const [dbPreview, setDbPreview] = useState<{ columns: string[]; rows: Record<string, any>[] } | null>(null);

  const handleFileChange = async (file: File | null) => {
    if (!file) return;
    setError(null);
    setSuccessMsg(null);
    const lower = file.name.toLowerCase();

    if (lower.endsWith('.xlsx') || lower.endsWith('.xls')) {
      setLoading(true);
      try {
        const res = await api.inspectExcelSheets(file);
        if (res.sheets.length > 1) {
          setPendingFile(file);
          setExcelSheets(res.sheets);
          setSelectedSheet(res.sheets[0]);
          setLoading(false);
          return;
        }
      } catch (e: any) {
        setError(e.message);
        setLoading(false);
        return;
      }
    }

    await uploadSelectedFile(file);
  };

  const uploadSelectedFile = async (file: File, sheet?: string) => {
    setLoading(true);
    setError(null);
    setSuccessMsg(null);
    try {
      const res = await api.uploadDataset(file, sheet);
      if (res.requires_table_selection && res.tables) {
        setSourceMode('database');
        setDbConfig({
          db_type: (res.db_type as any) || 'sqlite',
          file_path: res.file_path || '',
        });
        setTables(res.tables);
        if (res.tables.length > 0) setSelectedTable(res.tables[0].full_name);
        setSuccessMsg(`Loaded ${res.db_type?.toUpperCase()} file. Select a table or write SQL below to import.`);
      } else {
        setPendingFile(null);
        setExcelSheets([]);
        onDatasetLoaded(res);
        onRefreshList();
        setSuccessMsg(`Loaded '${res.name}' (${res.profile?.rows.toLocaleString()} rows).`);
      }
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleTestConnection = async () => {
    setLoading(true);
    setError(null);
    setSuccessMsg(null);
    setDbPreview(null);
    try {
      const res = await api.testConnection(dbConfig);
      setTables(res.tables);
      if (res.tables.length > 0) {
        setSelectedTable(res.tables[0].full_name);
      }
      setSuccessMsg(`Connected to ${res.dialect.toUpperCase()} successfully! Discovered ${res.tables.length} tables/views.`);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handlePreviewDb = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.previewDbQuery({
        connection: dbConfig,
        table_name: sqlQuery.trim() ? undefined : selectedTable,
        sql_query: sqlQuery.trim() || undefined,
        limit: 50,
      });
      setDbPreview({ columns: res.columns, rows: res.rows });
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleImportDb = async () => {
    setLoading(true);
    setError(null);
    setSuccessMsg(null);
    try {
      const res = await api.importDbDataset({
        connection: dbConfig,
        table_name: sqlQuery.trim() ? undefined : selectedTable,
        sql_query: sqlQuery.trim() || undefined,
        dataset_name: datasetAlias.trim() || undefined,
        limit: rowLimit,
      });
      onDatasetLoaded(res);
      onRefreshList();
      setSuccessMsg(`Imported '${res.name}' (${res.profile?.rows.toLocaleString()} rows) into workspace.`);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleLoadDemo = async (kind: 'retail_multivariate' | 'saas_revenue') => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.loadDemoDataset(kind);
      onDatasetLoaded(res);
      onRefreshList();
      setSuccessMsg(`Loaded sample dataset '${res.name}'.`);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Panel
          title="Enterprise Data Connector"
          subtitle="Connect live SQL databases dynamically or ingest CSV / Excel workbooks — zero hardcoded connections"
          badge=""
          className="lg:col-span-8"
          right={
            <div className="flex rounded-xl border border-slate-200 bg-slate-100 p-1 text-xs">
              <button
                onClick={() => setSourceMode('file')}
                className={`flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${sourceMode === 'file' ? 'bg-white text-blue-700 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                  }`}
              >
                <FileSpreadsheet className="h-3.5 w-3.5" />
                File Upload (CSV / XLSX)
              </button>
              <button
                onClick={() => setSourceMode('database')}
                className={`flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${sourceMode === 'database' ? 'bg-white text-blue-700 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                  }`}
              >
                <Database className="h-3.5 w-3.5" />
                Live Database Connector
              </button>
            </div>
          }
        >
          <div className="space-y-5">
            <ErrorAlert message={error} />
            {successMsg && (
              <div className="flex items-center gap-2.5 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">
                <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
                <span>{successMsg}</span>
              </div>
            )}

            {sourceMode === 'file' ? (
              <div className="space-y-4">
                <label className="group flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-300 bg-slate-50/70 p-10 text-center transition hover:border-blue-500 hover:bg-blue-50/40">
                  <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-blue-50 text-blue-600 transition group-hover:scale-105 group-hover:bg-blue-600 group-hover:text-white">
                    <Upload className="h-6 w-6" />
                  </div>
                  <div className="text-sm font-bold text-slate-800">
                    Drop your dataset here or click to browse
                  </div>
                  <div className="mt-1.5 flex flex-wrap items-center justify-center gap-1.5 text-xs text-slate-500">
                    {['.csv', '.xlsx', '.xls', '.sqlite', '.db', '.duckdb'].map((ext) => (
                      <span key={ext} className="rounded-md border border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] text-slate-700">
                        {ext}
                      </span>
                    ))}
                  </div>
                  <input
                    type="file"
                    accept=".csv,.xlsx,.xls,.db,.sqlite,.sqlite3,.duckdb"
                    className="hidden"
                    onChange={(e) => handleFileChange(e.target.files?.[0] || null)}
                  />
                </label>

                {pendingFile && excelSheets.length > 1 && (
                  <div className="flex flex-wrap items-end gap-3 rounded-xl border border-blue-200 bg-blue-50/70 p-4">
                    <div className="flex-1">
                      <div className="text-xs font-bold text-blue-800">
                        Multi-Sheet Excel Workbook: {pendingFile.name}
                      </div>
                      <select
                        value={selectedSheet}
                        onChange={(e) => setSelectedSheet(e.target.value)}
                        className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                      >
                        {excelSheets.map((s) => (
                          <option key={s} value={s}>
                            Worksheet: {s}
                          </option>
                        ))}
                      </select>
                    </div>
                    <button
                      onClick={() => uploadSelectedFile(pendingFile, selectedSheet)}
                      disabled={loading}
                      className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
                    >
                      Import Worksheet
                    </button>
                  </div>
                )}

                <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-xs">
                  <span className="flex items-center gap-2 font-medium text-slate-600">
                    <Sparkles className="h-4 w-4 text-amber-500" />
                    Benchmark the studio immediately with an optional synthetic dataset:
                  </span>
                  <div className="flex flex-wrap gap-2">
                    <button
                      onClick={() => handleLoadDemo('retail_multivariate')}
                      disabled={loading}
                      className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-semibold text-slate-700 shadow-2xs transition hover:border-blue-500 hover:text-blue-700"
                    >
                      Retail Multivariate (2,400 rows)
                    </button>
                    <button
                      onClick={() => handleLoadDemo('saas_revenue')}
                      disabled={loading}
                      className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-semibold text-slate-700 shadow-2xs transition hover:border-blue-500 hover:text-blue-700"
                    >
                      SaaS Subscription Cohorts
                    </button>
                  </div>
                </div>
              </div>
            ) : (
              <div className="space-y-4">
                {/* Engine Selector Cards */}
                <div>
                  <div className="mb-2 text-xs font-semibold text-slate-600">1. Select Database Engine</div>
                  <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
                    {DB_ENGINES.map((eng) => {
                      const active = dbConfig.db_type === eng.id;
                      return (
                        <button
                          key={eng.id}
                          type="button"
                          onClick={() => {
                            setDbConfig({ ...dbConfig, db_type: eng.id, port: eng.port });
                            setTables([]);
                          }}
                          className={`rounded-xl border p-2.5 text-left transition ${active
                              ? 'border-blue-600 bg-blue-50/70 ring-2 ring-blue-600/15'
                              : 'border-slate-200 bg-white hover:border-slate-300'
                            }`}
                        >
                          <div className={`text-xs font-bold ${active ? 'text-blue-700' : 'text-slate-800'}`}>
                            {eng.label}
                          </div>
                          <div className="mt-0.5 text-[10px] text-slate-500">{eng.desc}</div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Dynamic Credentials Form */}
                <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
                  <div className="mb-3 text-xs font-semibold text-slate-600">2. Connection Parameters</div>
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                    {dbConfig.db_type === 'sqlite' || dbConfig.db_type === 'duckdb' ? (
                      <label className="flex flex-col gap-1 text-xs sm:col-span-3">
                        <span className="font-medium text-slate-600">Database File Path</span>
                        <input
                          type="text"
                          placeholder="C:\path\to\analytics.db (or upload via File Upload tab)"
                          value={dbConfig.file_path || ''}
                          onChange={(e) => setDbConfig({ ...dbConfig, file_path: e.target.value })}
                          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                        />
                      </label>
                    ) : dbConfig.db_type === 'custom' ? (
                      <label className="flex flex-col gap-1 text-xs sm:col-span-3">
                        <span className="font-medium text-slate-600">SQLAlchemy Connection URI</span>
                        <input
                          type="text"
                          placeholder="dialect+driver://user:pass@host:port/dbname"
                          value={dbConfig.connection_url || ''}
                          onChange={(e) => setDbConfig({ ...dbConfig, connection_url: e.target.value })}
                          className="rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-sm text-slate-900"
                        />
                      </label>
                    ) : (
                      <>
                        <label className="flex flex-col gap-1 text-xs">
                          <span className="font-medium text-slate-600">Host / Endpoint</span>
                          <input
                            type="text"
                            placeholder="db.company.com or localhost"
                            value={dbConfig.host || ''}
                            onChange={(e) => setDbConfig({ ...dbConfig, host: e.target.value })}
                            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                          />
                        </label>
                        <label className="flex flex-col gap-1 text-xs">
                          <span className="font-medium text-slate-600">Port</span>
                          <input
                            type="number"
                            value={dbConfig.port || ''}
                            onChange={(e) => setDbConfig({ ...dbConfig, port: Number(e.target.value) })}
                            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                          />
                        </label>
                        <label className="flex flex-col gap-1 text-xs">
                          <span className="font-medium text-slate-600">Database Name</span>
                          <input
                            type="text"
                            placeholder="analytics_prod"
                            value={dbConfig.database || ''}
                            onChange={(e) => setDbConfig({ ...dbConfig, database: e.target.value })}
                            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                          />
                        </label>
                        <label className="flex flex-col gap-1 text-xs">
                          <span className="font-medium text-slate-600">Username</span>
                          <input
                            type="text"
                            placeholder="readonly_user"
                            value={dbConfig.username || ''}
                            onChange={(e) => setDbConfig({ ...dbConfig, username: e.target.value })}
                            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                          />
                        </label>
                        <label className="flex flex-col gap-1 text-xs sm:col-span-2">
                          <span className="font-medium text-slate-600">Password</span>
                          <input
                            type="password"
                            placeholder="••••••••"
                            value={dbConfig.password || ''}
                            onChange={(e) => setDbConfig({ ...dbConfig, password: e.target.value })}
                            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                          />
                        </label>
                      </>
                    )}
                  </div>

                  <div className="mt-4">
                    <button
                      onClick={handleTestConnection}
                      disabled={loading}
                      className="flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white shadow-xs hover:bg-blue-700 disabled:opacity-50"
                    >
                      <Server className="h-4 w-4" />
                      {loading ? 'Connecting...' : 'Test Connection & Discover Tables'}
                    </button>
                  </div>
                </div>

                {tables.length > 0 && (
                  <div className="space-y-3 rounded-xl border border-slate-200 bg-white p-4">
                    <div className="text-xs font-semibold text-slate-700">3. Select Table or Execute Custom Read-Only SQL</div>
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                      <label className="flex flex-col gap-1 text-xs">
                        <span className="font-medium text-slate-600">Table / View</span>
                        <select
                          value={selectedTable}
                          onChange={(e) => setSelectedTable(e.target.value)}
                          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                        >
                          {tables.map((t) => (
                            <option key={t.full_name} value={t.full_name}>
                              {t.full_name} ({t.type}
                              {t.row_count !== null ? ` · ${t.row_count.toLocaleString()} rows` : ''})
                            </option>
                          ))}
                        </select>
                      </label>
                      <label className="flex flex-col gap-1 text-xs">
                        <span className="font-medium text-slate-600">Workspace Alias</span>
                        <input
                          type="text"
                          placeholder={selectedTable || 'Optional dataset name'}
                          value={datasetAlias}
                          onChange={(e) => setDatasetAlias(e.target.value)}
                          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                        />
                      </label>
                      <label className="flex flex-col gap-1 text-xs">
                        <span className="font-medium text-slate-600">Row Limit</span>
                        <input
                          type="number"
                          value={rowLimit}
                          onChange={(e) => setRowLimit(Number(e.target.value))}
                          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                        />
                      </label>
                    </div>

                    <label className="flex flex-col gap-1 text-xs">
                      <span className="font-medium text-slate-600">Custom SQL Query (Optional — overrides table dropdown)</span>
                      <textarea
                        rows={2}
                        placeholder="SELECT * FROM orders WHERE order_date >= '2025-01-01'"
                        value={sqlQuery}
                        onChange={(e) => setSqlQuery(e.target.value)}
                        className="rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-xs text-slate-900 focus:bg-white"
                      />
                    </label>

                    <div className="flex flex-wrap gap-2">
                      <button
                        onClick={handlePreviewDb}
                        disabled={loading}
                        className="flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                      >
                        <TableIcon className="h-3.5 w-3.5" />
                        Preview 50 Rows
                      </button>
                      <button
                        onClick={handleImportDb}
                        disabled={loading}
                        className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-700"
                      >
                        <Play className="h-3.5 w-3.5" />
                        Load Into Studio
                      </button>
                    </div>

                    {dbPreview && (
                      <div className="max-h-56 overflow-auto rounded-lg border border-slate-200">
                        <table className="w-full text-left text-xs">
                          <thead className="sticky top-0 bg-slate-100 text-slate-600">
                            <tr>
                              {dbPreview.columns.map((c) => (
                                <th key={c} className="whitespace-nowrap px-3 py-2 font-semibold">
                                  {c}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100 bg-white">
                            {dbPreview.rows.slice(0, 10).map((row, idx) => (
                              <tr key={idx} className="hover:bg-slate-50">
                                {dbPreview.columns.map((c) => (
                                  <td key={c} className="whitespace-nowrap px-3 py-1.5 text-slate-700">
                                    {String(row[c] ?? '')}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </Panel>

        {/* Dataset Registry Sidebar Card */}
        <Panel
          title="Workspace Registry"
          subtitle="Loaded datasets in memory"
          badge={`${datasets.length}`}
          className="lg:col-span-4"
          right={
            <button
              onClick={onRefreshList}
              className="rounded-lg border border-slate-200 p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
              title="Refresh registry"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          }
        >
          {datasets.length === 0 ? (
            <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 p-8 text-center">
              <HardDrive className="mb-2 h-7 w-7 text-slate-400" />
              <div className="text-xs font-semibold text-slate-700">No Datasets Connected</div>
              <div className="mt-1 text-[11px] text-slate-500">
                Upload a CSV/Excel file or connect a SQL database on the left to begin.
              </div>
            </div>
          ) : (
            <div className="max-h-[380px] space-y-2.5 overflow-y-auto pr-1">
              {datasets.map((ds) => (
                <div
                  key={ds.dataset_id}
                  onClick={async () => {
                    const res = await api.activateDataset(ds.dataset_id);
                    onDatasetLoaded(res);
                    onRefreshList();
                  }}
                  className={`cursor-pointer rounded-xl border p-3.5 transition ${ds.is_active
                      ? 'border-blue-500 bg-blue-50/70 ring-2 ring-blue-500/15'
                      : 'border-slate-200 bg-slate-50/60 hover:border-slate-300 hover:bg-white'
                    }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <Layers className={`h-3.5 w-3.5 shrink-0 ${ds.is_active ? 'text-blue-600' : 'text-slate-400'}`} />
                        <span className="truncate text-sm font-bold text-slate-900">{ds.name}</span>
                      </div>
                      <div className="mt-1 flex items-center gap-2 text-[11px] text-slate-500">
                        <span className="rounded bg-white px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase text-blue-700 border border-slate-200">
                          {ds.source_type}
                        </span>
                        <span className="tabular-nums">
                          {ds.rows.toLocaleString()} rows × {ds.columns} cols
                        </span>
                      </div>
                    </div>
                    <button
                      onClick={async (e) => {
                        e.stopPropagation();
                        await api.deleteDataset(ds.dataset_id);
                        const next = await api.getActiveDataset();
                        onDatasetLoaded(next);
                        onRefreshList();
                      }}
                      className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-50 hover:text-rose-600"
                      title="Remove dataset"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
};
