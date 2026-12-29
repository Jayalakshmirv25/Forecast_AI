import React, { useEffect, useRef, useState } from 'react';
import {
  Bot,
  CheckCheck,
  Download,
  RefreshCw,
  RotateCcw,
  Send,
  Table2,
  BarChart3,
  TrendingUp,
  TrendingDown,
  User,
  AlertCircle,
} from 'lucide-react';
import { api } from '../api';
import type {
  ActiveDatasetPayload,
  AssistantResponse,
  DynamicSuggestion,
  OllamaModelInfo,
} from '../types';
import { ErrorAlert, MarkdownText } from './UI';
import { PlotlyChart } from './PlotlyChart';

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  timestamp: string;
  prompt?: string;
  response?: AssistantResponse;
}

const CHART_PALETTE = ['#4F46E5', '#2563EB', '#0D9488', '#7C3AED', '#D97706', '#E11D48'];

function downloadCsv(rows: Record<string, any>[], filename: string) {
  if (!rows || rows.length === 0) return;
  const cols = Object.keys(rows[0]);
  const esc = (v: any) => {
    const s = String(v ?? '');
    return s.includes(',') || s.includes('"') || s.includes('\n') ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const csv = [cols.join(','), ...rows.map((r) => cols.map((c) => esc(r[c])).join(','))].join('\n');
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export const AssistantView: React.FC<{ dataset: ActiveDatasetPayload }> = ({ dataset }) => {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [dynamicPrompts, setDynamicPrompts] = useState<DynamicSuggestion[]>([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tableViewIds, setTableViewIds] = useState<Record<string, boolean>>({});

  // Ollama-only local model discovery
  const [ollamaOnline, setOllamaOnline] = useState(false);
  const [ollamaModels, setOllamaModels] = useState<OllamaModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>('');
  const [loadingModels, setLoadingModels] = useState(false);

  const threadEndRef = useRef<HTMLDivElement | null>(null);

  const discoverOllama = async (autoSelect = false) => {
    setLoadingModels(true);
    try {
      const res = await api.getOllamaModels();
      setOllamaOnline(res.available);
      const list = res.models || [];
      setOllamaModels(list);
      if (res.available && list.length > 0) {
        if (autoSelect || !selectedModel || !list.some((m) => m.name === selectedModel)) {
          setSelectedModel(list[0].name);
        }
      } else {
        setSelectedModel('');
      }
    } catch {
      setOllamaOnline(false);
      setOllamaModels([]);
      setSelectedModel('');
    } finally {
      setLoadingModels(false);
    }
  };

  useEffect(() => {
    discoverOllama(true);
  }, []);

  useEffect(() => {
    let active = true;
    api
      .getAssistantSuggestions(dataset.dataset_id || undefined)
      .then((res) => {
        if (active) setDynamicPrompts(res.suggestions || []);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [dataset.dataset_id]);

  useEffect(() => {
    threadEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const sendPrompt = async (promptText: string) => {
    const trimmed = promptText.trim();
    if (!trimmed || loading) return;
    setError(null);
    setInput('');

    const now = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const userMsg: ChatMessage = {
      id: `u_${Date.now()}`,
      role: 'user',
      text: trimmed,
      timestamp: now,
    };
    const nextHistory = [...messages, userMsg].map((m) => ({ role: m.role, content: m.text }));
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    try {
      const res = await api.askAssistant({
        dataset_id: dataset.dataset_id || undefined,
        prompt: trimmed,
        llm_config: { provider: 'ollama', model: selectedModel },
        history: nextHistory.slice(-4),
      });
      setMessages((prev) => [
        ...prev,
        {
          id: `a_${Date.now()}`,
          role: 'assistant',
          text: res.answer,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          prompt: trimmed,
          response: res,
        },
      ]);
    } catch (e: any) {
      setError(e.message || 'Failed to reach AI Assistant');
    } finally {
      setLoading(false);
    }
  };

  const renderChart = (chart: any) => {
    if (!chart) return null;
    if (chart.type === 'area') {
      return (
        <PlotlyChart
          height={230}
          data={[
            {
              type: 'scatter',
              mode: 'lines+markers',
              x: chart.x,
              y: chart.y,
              line: { color: '#4361EE', width: 2.2, shape: 'spline' },
              marker: { color: '#4361EE', size: 6 },
              fill: 'tozeroy',
              fillcolor: 'rgba(67, 97, 238, 0.10)',
            },
          ]}
          layout={{
            margin: { l: 42, r: 16, t: 10, b: 32 },
            xaxis: { showgrid: false },
            yaxis: { gridcolor: '#F1F5F9' },
          }}
        />
      );
    }
    if (chart.type === 'line') {
      return (
        <PlotlyChart
          height={230}
          data={[
            {
              type: 'scatter',
              mode: 'lines+markers',
              x: chart.x,
              y: chart.y,
              line: { color: '#4361EE', width: 2.2 },
              marker: { color: '#4361EE', size: 6 },
            },
          ]}
          layout={{
            margin: { l: 42, r: 16, t: 10, b: 32 },
            xaxis: { showgrid: false },
            yaxis: { gridcolor: '#F1F5F9' },
          }}
        />
      );
    }
    if (chart.type === 'bar') {
      return (
        <PlotlyChart
          height={230}
          data={[
            {
              type: 'bar',
              x: chart.x,
              y: chart.y,
              marker: {
                color: (chart.x || []).map((_: any, i: number) => CHART_PALETTE[i % CHART_PALETTE.length]),
                borderRadius: 6,
              },
            },
          ]}
          layout={{
            margin: { l: 42, r: 16, t: 10, b: 42 },
            xaxis: { showgrid: false },
            yaxis: { gridcolor: '#F1F5F9' },
          }}
        />
      );
    }
    if (chart.type === 'pie') {
      return (
        <PlotlyChart
          height={240}
          data={[
            {
              type: 'pie',
              labels: chart.x,
              values: chart.y,
              hole: 0.56,
              marker: { colors: CHART_PALETTE },
            },
          ]}
          layout={{ margin: { l: 10, r: 10, t: 10, b: 10 } }}
        />
      );
    }
    if (chart.type === 'scatter') {
      return (
        <PlotlyChart
          height={230}
          data={[
            {
              type: 'scatter',
              mode: 'markers',
              x: chart.x,
              y: chart.y,
              marker: { color: '#4361EE', size: 7, opacity: 0.8 },
            },
          ]}
          layout={{
            margin: { l: 46, r: 16, t: 10, b: 38 },
            xaxis: { title: chart.x_label },
            yaxis: { title: chart.y_label, gridcolor: '#F1F5F9' },
          }}
        />
      );
    }
    if (chart.type === 'trend_anomaly') {
      return (
        <PlotlyChart
          height={240}
          data={[
            { type: 'scatter', mode: 'lines', name: 'Actual', x: chart.dates, y: chart.values, line: { color: '#4361EE', width: 2 }, fill: 'tozeroy', fillcolor: 'rgba(67,97,238,0.08)' },
            { type: 'scatter', mode: 'lines', name: 'Baseline', x: chart.dates, y: chart.rolling_mean, line: { color: '#94A3B8', dash: 'dot' } },
            {
              type: 'scatter',
              mode: 'markers',
              name: 'Anomaly',
              x: (chart.anomalies || []).map((a: any) => a.date),
              y: (chart.anomalies || []).map((a: any) => a.value),
              marker: { color: '#E11D48', size: 8, symbol: 'diamond' },
            },
          ]}
          layout={{ margin: { l: 42, r: 16, t: 10, b: 32 }, yaxis: { gridcolor: '#F1F5F9' } }}
        />
      );
    }
    if (chart.type === 'retention_curve') {
      return (
        <PlotlyChart
          height={230}
          data={[
            {
              type: 'scatter',
              mode: 'lines+markers',
              x: (chart.data || []).map((d: any) => `P${d.period}`),
              y: (chart.data || []).map((d: any) => d.avg_retention_pct),
              line: { color: '#0D9488', width: 2.3 },
              fill: 'tozeroy',
              fillcolor: 'rgba(13,148,136,0.1)',
            },
          ]}
          layout={{ margin: { l: 42, r: 16, t: 10, b: 32 }, yaxis: { title: '%', range: [0, 105] } }}
        />
      );
    }
    if (chart.type === 'forecast') {
      return (
        <PlotlyChart
          height={240}
          data={[
            { type: 'scatter', mode: 'lines', name: 'History', x: chart.hist_dates, y: chart.hist_values, line: { color: '#4361EE', width: 2 } },
            { type: 'scatter', mode: 'lines+markers', name: 'Forecast', x: chart.fc_dates, y: chart.fc_values, line: { color: '#059669', width: 2.3 } },
          ]}
          layout={{ margin: { l: 42, r: 16, t: 10, b: 32 }, yaxis: { gridcolor: '#F1F5F9' } }}
        />
      );
    }
    if (chart.type === 'multi_line' && Array.isArray(chart.traces)) {
      return (
        <PlotlyChart
          height={240}
          data={chart.traces.map((t: any, i: number) => ({
            type: 'scatter',
            mode: t.dash === 'dash' ? 'lines+markers' : 'lines',
            name: t.name,
            x: t.dates,
            y: t.values,
            line: { color: CHART_PALETTE[Math.floor(i / 2) % CHART_PALETTE.length], width: 2, dash: t.dash === 'dash' ? 'dash' : 'solid' },
            marker: { size: 4 },
          }))}
          layout={{ margin: { l: 42, r: 16, t: 10, b: 32 }, yaxis: { gridcolor: '#F1F5F9' } }}
        />
      );
    }
    return null;
  };

  const renderTable = (rows: Record<string, any>[]) => {
    if (!rows || rows.length === 0) return null;
    const cols = Object.keys(rows[0]).slice(0, 8);
    return (
      <div className="max-h-60 overflow-auto rounded-lg border border-slate-100">
        <table className="w-full text-left text-xs">
          <thead className="sticky top-0 bg-slate-50 text-slate-500">
            <tr>
              {cols.map((c) => (
                <th key={c} className="whitespace-nowrap px-3 py-2 font-semibold">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 bg-white">
            {rows.slice(0, 20).map((r, i) => (
              <tr key={i} className="hover:bg-slate-50/80">
                {cols.map((c) => (
                  <td key={c} className="tabular-nums whitespace-nowrap px-3 py-2 text-slate-700">
                    {typeof r[c] === 'object' && r[c] !== null ? JSON.stringify(r[c]) : String(r[c] ?? '—')}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  };

  return (
    <div className="flex h-[calc(100vh-140px)] min-h-[620px] flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xs">
      {/* Minimal Header matching reference */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 px-6 py-4">
        <div>
          <h2 className="font-display text-lg font-bold tracking-tight text-slate-900">AI Assistant</h2>
          <div className="mt-0.5 flex items-center gap-1.5 text-xs text-slate-500">
            <span
              className={`h-2 w-2 rounded-full ${
                ollamaOnline && selectedModel ? 'bg-emerald-500' : 'bg-amber-400'
              }`}
            />
            <span>
              {loadingModels
                ? 'Checking local Ollama models...'
                : ollamaOnline && selectedModel
                ? `Your data, just a question away · Ollama (${selectedModel})`
                : 'Start local Ollama to enable dynamic AI answers'}
            </span>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => {
              setMessages([]);
              setError(null);
              setTableViewIds({});
            }}
            disabled={messages.length === 0}
            className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 disabled:opacity-40"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            New Chat
          </button>
        </div>
      </div>

      {/* Conversational Thread */}
      <div className="flex-1 space-y-6 overflow-y-auto bg-[#FCFDFF] px-6 py-6">
        {messages.length === 0 ? (
          <div className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-blue-600 to-indigo-600 text-white shadow-sm">
              <Bot className="h-6 w-6" />
            </div>
            <h3 className="mt-4 font-display text-lg font-bold text-slate-900">
              Ask anything about {dataset.name}
            </h3>
            <p className="mt-1 max-w-md text-xs leading-relaxed text-slate-500">
              Powered directly by your local Ollama model and live computations on your active dataset — charts, KPIs, and answers update dynamically.
            </p>

            {loadingModels ? (
              <div className="mt-4 flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs text-slate-600">
                <RefreshCw className="h-3.5 w-3.5 shrink-0 animate-spin text-indigo-600" />
                <span>Detecting local Ollama models...</span>
              </div>
            ) : !ollamaOnline ? (
              <div className="mt-4 flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2 text-xs text-amber-800">
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>Ollama was not detected on localhost:11434. Start it, then click refresh below.</span>
              </div>
            ) : null}

            <div className="mt-6 flex flex-wrap justify-center gap-2">
              {dynamicPrompts.map((p) => (
                <button
                  key={p.title}
                  onClick={() => sendPrompt(p.prompt)}
                  disabled={loading}
                  className="rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 shadow-2xs transition hover:border-indigo-300 hover:bg-indigo-50/50 hover:text-indigo-700"
                >
                  {p.title}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-4xl space-y-6">
            {messages.map((m) => {
              const showTable = Boolean(tableViewIds[m.id]);
              const resp = m.response;
              const hasChart = Boolean(resp?.chart);
              const hasTable = Boolean(resp?.table && resp.table.length > 0);
              const kpi = resp?.kpi;

              return (
                <div
                  key={m.id}
                  className={`flex items-start gap-3 ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}
                >
                  {m.role === 'assistant' && (
                    <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 text-white shadow-xs">
                      <Bot className="h-4.5 w-4.5" />
                    </div>
                  )}

                  {m.role === 'user' ? (
                    <div className="flex max-w-[78%] items-end gap-2 rounded-2xl rounded-tr-sm bg-[#EEF2FA] px-4 py-3 text-sm text-slate-800">
                      <span className="whitespace-pre-wrap leading-relaxed">{m.text}</span>
                      <span className="flex shrink-0 items-center gap-1 self-end text-[10px] text-slate-400">
                        {m.timestamp}
                        <CheckCheck className="h-3 w-3 text-blue-500" />
                      </span>
                    </div>
                  ) : (
                    <div
                      className={`rounded-2xl border bg-white p-4 text-sm text-slate-800 shadow-2xs ${
                        resp?.llm_error ? 'border-amber-200 bg-amber-50/40' : 'border-slate-200/90'
                      } ${hasChart || hasTable ? 'w-full max-w-2xl' : 'max-w-xl'}`}
                    >
                      <MarkdownText content={m.text} />

                      {resp?.llm_warning && (
                        <div className="mt-2 rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] text-amber-800">
                          {resp.llm_warning}
                        </div>
                      )}

                      {/* Embedded KPI + Chart / Table Card matching reference */}
                      {(hasChart || hasTable) && (
                        <div className="mt-3.5 rounded-xl border border-slate-200/80 bg-white p-4">
                          {(kpi || hasTable) && (
                            <div className="mb-3 flex items-start justify-between gap-2">
                              <div>
                                {kpi && (
                                  <>
                                    <div className="text-[11px] font-medium text-slate-500">{kpi.label}</div>
                                    <div className="mt-0.5 font-display text-xl font-bold tracking-tight text-slate-900">
                                      {kpi.formatted}
                                    </div>
                                    {kpi.delta_pct !== null && kpi.delta_pct !== undefined && (
                                      <div
                                        className={`mt-0.5 inline-flex items-center gap-1 text-[11px] font-semibold ${
                                          kpi.delta_pct >= 0 ? 'text-emerald-600' : 'text-rose-600'
                                        }`}
                                      >
                                        {kpi.delta_pct >= 0 ? (
                                          <TrendingUp className="h-3 w-3" />
                                        ) : (
                                          <TrendingDown className="h-3 w-3" />
                                        )}
                                        <span>
                                          {kpi.delta_pct >= 0 ? '+' : ''}
                                          {kpi.delta_pct}% {kpi.delta_label || ''}
                                        </span>
                                      </div>
                                    )}
                                  </>
                                )}
                              </div>

                              {hasTable && (
                                <button
                                  type="button"
                                  onClick={() => downloadCsv(resp!.table!, `${dataset.name}_insight.csv`)}
                                  title="Download data as CSV"
                                  className="rounded-lg border border-slate-200 p-1.5 text-slate-500 transition hover:bg-slate-50 hover:text-slate-800"
                                >
                                  <Download className="h-3.5 w-3.5" />
                                </button>
                              )}
                            </div>
                          )}

                          {showTable && hasTable
                            ? renderTable(resp!.table!)
                            : hasChart
                            ? renderChart(resp!.chart)
                            : hasTable
                            ? renderTable(resp!.table!)
                            : null}

                          {/* Action Chips Row */}
                          <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3">
                            {(resp?.suggestions || []).map((s) => (
                              <button
                                key={s}
                                type="button"
                                onClick={() => sendPrompt(s)}
                                className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50/50 hover:text-indigo-700"
                              >
                                {s}
                              </button>
                            ))}

                            {hasChart && hasTable && (
                              <button
                                type="button"
                                onClick={() =>
                                  setTableViewIds((prev) => ({ ...prev, [m.id]: !prev[m.id] }))
                                }
                                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50"
                              >
                                {showTable ? (
                                  <>
                                    <BarChart3 className="h-3.5 w-3.5" />
                                    Show as chart
                                  </>
                                ) : (
                                  <>
                                    <Table2 className="h-3.5 w-3.5" />
                                    Show as table
                                  </>
                                )}
                              </button>
                            )}

                            {m.prompt && (
                              <button
                                type="button"
                                onClick={() => sendPrompt(m.prompt!)}
                                title="Regenerate answer"
                                className="rounded-lg border border-slate-200 bg-white p-1.5 text-slate-500 transition hover:bg-slate-50 hover:text-slate-800"
                              >
                                <RefreshCw className="h-3.5 w-3.5" />
                              </button>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  {m.role === 'user' && (
                    <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-slate-200 bg-slate-50 text-slate-500">
                      <User className="h-4 w-4" />
                    </div>
                  )}
                </div>
              );
            })}

            {loading && (
              <div className="flex items-start gap-3">
                <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 text-white">
                  <Bot className="h-4.5 w-4.5 animate-pulse" />
                </div>
                <div className="rounded-2xl border border-slate-200 bg-white px-4 py-3 text-xs font-medium text-slate-500 shadow-2xs">
                  Analyzing {dataset.name} with {selectedModel || 'Ollama'}...
                </div>
              </div>
            )}
            <div ref={threadEndRef} />
          </div>
        )}
      </div>

      {/* Clean Bottom Input Bar with Ollama Model Selector */}
      <div className="border-t border-slate-100 bg-white px-6 py-4">
        <ErrorAlert message={error} />
        <form
          onSubmit={(e) => {
            e.preventDefault();
            sendPrompt(input);
          }}
          className="mx-auto flex max-w-4xl items-center gap-2 rounded-2xl border border-slate-200 bg-white p-1.5 pl-4 shadow-xs transition focus-within:border-indigo-400 focus-within:ring-2 focus-within:ring-indigo-100"
        >
          <input
            type="text"
            placeholder="Ask anything about your data..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            className="min-w-0 flex-1 bg-transparent py-2 text-sm text-slate-900 outline-none placeholder:text-slate-400"
          />

          <div className="flex items-center gap-1 rounded-xl border border-slate-200 bg-slate-50 px-2.5 py-1.5">
            <span
              className={`h-2 w-2 shrink-0 rounded-full ${
                ollamaOnline && ollamaModels.length > 0 ? 'bg-emerald-500' : 'bg-slate-300'
              }`}
            />
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              title="Select local Ollama model"
              className="max-w-[160px] truncate bg-transparent text-xs font-semibold text-slate-700 outline-none"
            >
              {ollamaModels.length > 0 ? (
                ollamaModels.map((m) => (
                  <option key={m.name} value={m.name}>
                    {m.name}
                  </option>
                ))
              ) : (
                <option value="">No Ollama model</option>
              )}
            </select>
            <button
              type="button"
              onClick={() => discoverOllama(true)}
              disabled={loadingModels}
              title="Refresh Ollama models"
              className="rounded p-0.5 text-slate-500 hover:bg-slate-200/70 hover:text-slate-800"
            >
              <RefreshCw className={`h-3 w-3 ${loadingModels ? 'animate-spin' : ''}`} />
            </button>
          </div>

          <button
            type="submit"
            disabled={loading || !input.trim()}
            title="Send question"
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 text-white shadow-xs transition hover:opacity-95 disabled:opacity-45"
          >
            <Send className="h-4 w-4" />
          </button>
        </form>
      </div>
    </div>
  );
};
