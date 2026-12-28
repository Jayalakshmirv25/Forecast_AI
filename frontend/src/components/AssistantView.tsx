import React, { useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  Bot,
  Check,
  Copy,
  Cpu,
  RefreshCw,
  RotateCcw,
  Send,
  Sparkles,
  Terminal,
  User,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { api } from '../api';
import type { ActiveDatasetPayload, AssistantResponse, DynamicSuggestion, OllamaModelInfo } from '../types';
import { ErrorAlert, MarkdownText } from './UI';
import { PlotlyChart } from './PlotlyChart';

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  timestamp: string;
  response?: AssistantResponse;
}

const CHART_PALETTE = ['#2563EB', '#0D9488', '#7C3AED', '#D97706', '#E11D48'];

export const AssistantView: React.FC<{ dataset: ActiveDatasetPayload }> = ({ dataset }) => {
  const profile = dataset.profile!;
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [dynamicPrompts, setDynamicPrompts] = useState<DynamicSuggestion[]>([]);
  const [input, setInput] = useState('');
  const [queryMode, setQueryMode] = useState<'ai' | 'sql'>('ai');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [expandedEvidence, setExpandedEvidence] = useState<Record<string, boolean>>({});

  // Local System Ollama Model Discovery (Ollama-only + Built-in Analytical Engine fallback)
  const [ollamaOnline, setOllamaOnline] = useState(false);
  const [ollamaModels, setOllamaModels] = useState<OllamaModelInfo[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>('__builtin__');
  const [loadingModels, setLoadingModels] = useState(false);

  const threadEndRef = useRef<HTMLDivElement | null>(null);

  const discoverOllama = async (autoSelect = false) => {
    setLoadingModels(true);
    try {
      const res = await api.getOllamaModels();
      setOllamaOnline(res.available);
      setOllamaModels(res.models || []);
      if (res.available && res.models.length > 0) {
        if (autoSelect || (selectedModel !== '__builtin__' && !res.models.some((m) => m.name === selectedModel))) {
          setSelectedModel(res.models[0].name);
        }
      } else {
        setSelectedModel('__builtin__');
      }
    } catch {
      setOllamaOnline(false);
      setOllamaModels([]);
      setSelectedModel('__builtin__');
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

    const llmConfig =
      selectedModel && selectedModel !== '__builtin__'
        ? { provider: 'ollama', model: selectedModel }
        : { provider: 'builtin' };

    try {
      const res = await api.askAssistant({
        dataset_id: dataset.dataset_id || undefined,
        prompt: trimmed,
        llm_config: llmConfig,
        history: nextHistory.slice(-4),
      });
      setMessages((prev) => [
        ...prev,
        {
          id: `a_${Date.now()}`,
          role: 'assistant',
          text: res.answer,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
          response: res,
        },
      ]);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = (id: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1800);
  };

  const renderInlineChart = (chart: any) => {
    if (!chart) return null;
    if (chart.type === 'bar') {
      return (
        <PlotlyChart
          height={280}
          data={[{ type: 'bar', x: chart.x, y: chart.y, marker: { color: '#2563EB' } }]}
          layout={{
            title: { text: chart.title, font: { size: 12 } },
            xaxis: chart.x_label ? { title: chart.x_label } : undefined,
            yaxis: chart.y_label ? { title: chart.y_label } : undefined,
          }}
        />
      );
    }
    if (chart.type === 'line') {
      return (
        <PlotlyChart
          height={280}
          data={[{ type: 'scatter', mode: 'lines+markers', x: chart.x, y: chart.y, line: { color: '#2563EB', width: 2.5 } }]}
          layout={{
            title: { text: chart.title, font: { size: 12 } },
            xaxis: chart.x_label ? { title: chart.x_label } : undefined,
            yaxis: chart.y_label ? { title: chart.y_label } : undefined,
          }}
        />
      );
    }
    if (chart.type === 'scatter') {
      return (
        <PlotlyChart
          height={280}
          data={[{ type: 'scatter', mode: 'markers', x: chart.x, y: chart.y, marker: { color: '#0D9488', size: 7, opacity: 0.78 } }]}
          layout={{
            title: { text: chart.title, font: { size: 12 } },
            xaxis: chart.x_label ? { title: chart.x_label } : undefined,
            yaxis: chart.y_label ? { title: chart.y_label } : undefined,
          }}
        />
      );
    }
    if (chart.type === 'multi_line' && Array.isArray(chart.traces)) {
      return (
        <PlotlyChart
          height={300}
          data={chart.traces.map((t: any, idx: number) => ({
            type: 'scatter',
            mode: t.dash === 'dash' ? 'lines+markers' : 'lines',
            name: t.name,
            x: t.dates,
            y: t.values,
            line: {
              color: CHART_PALETTE[Math.floor(idx / 2) % CHART_PALETTE.length],
              width: 2.2,
              dash: t.dash === 'dash' ? 'dash' : 'solid',
            },
            marker: { size: 4 },
          }))}
          layout={{ title: { text: chart.title, font: { size: 12 } }, yaxis: { title: 'Standardized Z-Score' } }}
        />
      );
    }
    if (chart.type === 'retention_curve') {
      return (
        <PlotlyChart
          height={280}
          data={[
            {
              type: 'scatter',
              mode: 'lines+markers',
              x: chart.data.map((d: any) => `P${d.period}`),
              y: chart.data.map((d: any) => d.avg_retention_pct),
              line: { color: '#0D9488', width: 2.5 },
              fill: 'tozeroy',
              fillcolor: 'rgba(13, 148, 136, 0.1)',
            },
          ]}
          layout={{ title: { text: chart.title, font: { size: 12 } }, yaxis: { title: 'Retention %', range: [0, 105] } }}
        />
      );
    }
    if (chart.type === 'trend_anomaly') {
      return (
        <PlotlyChart
          height={290}
          data={[
            { type: 'scatter', mode: 'lines', name: 'Actual', x: chart.dates, y: chart.values, line: { color: '#2563EB' } },
            { type: 'scatter', mode: 'lines', name: 'Baseline', x: chart.dates, y: chart.rolling_mean, line: { color: '#64748B', dash: 'dot' } },
            {
              type: 'scatter',
              mode: 'markers',
              name: 'Anomalies',
              x: chart.anomalies.map((a: any) => a.date),
              y: chart.anomalies.map((a: any) => a.value),
              marker: { color: '#E11D48', size: 9, symbol: 'diamond' },
            },
          ]}
          layout={{ title: { text: chart.title, font: { size: 12 } } }}
        />
      );
    }
    if (chart.type === 'forecast') {
      return (
        <PlotlyChart
          height={290}
          data={[
            { type: 'scatter', mode: 'lines', name: 'History', x: chart.hist_dates, y: chart.hist_values, line: { color: '#2563EB' } },
            { type: 'scatter', mode: 'lines+markers', name: 'Forecast', x: chart.fc_dates, y: chart.fc_values, line: { color: '#059669', width: 2.5 } },
          ]}
          layout={{ title: { text: chart.title, font: { size: 12 } } }}
        />
      );
    }
    return null;
  };

  const activeEngineLabel =
    selectedModel !== '__builtin__' ? `Ollama · ${selectedModel}` : 'Built-in Statistical AI';

  return (
    <div className="enterprise-card flex h-[calc(100vh-145px)] min-h-[620px] flex-col overflow-hidden rounded-2xl">
      {/* Clean Executive Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white px-6 py-3.5">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-blue-600 to-teal-500 text-white shadow-xs">
            <Bot className="h-4.5 w-4.5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-bold text-slate-900">Forecast AI Copilot</h2>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[10.5px] font-semibold ${
                  selectedModel !== '__builtin__'
                    ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                    : 'border-blue-200 bg-blue-50 text-blue-700'
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    selectedModel !== '__builtin__' ? 'bg-emerald-500' : 'bg-blue-600'
                  }`}
                />
                {activeEngineLabel}
              </span>
            </div>
            <p className="text-xs text-slate-500">
              Connected to <span className="font-semibold text-slate-700">{dataset.name}</span> ({profile.rows.toLocaleString()} rows × {profile.columns} cols)
            </p>
          </div>
        </div>

        <button
          onClick={() => {
            setMessages([]);
            setError(null);
          }}
          disabled={messages.length === 0}
          className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-600 hover:bg-slate-50 disabled:opacity-40"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          New Chat
        </button>
      </div>

      {/* Main Chat Stream */}
      <div className="flex-1 space-y-5 overflow-y-auto bg-[#FAFBFD] px-6 py-5">
        {messages.length === 0 ? (
          <div className="mx-auto max-w-3xl py-6">
            <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-blue-600">
                <Sparkles className="h-4 w-4" />
                <span>Dynamic AI Insight &amp; Theory Engine</span>
              </div>
              <h3 className="mt-2 font-display text-lg font-bold text-slate-900">
                Ask for insights on {dataset.name}
              </h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-500">
                Every question dynamically extracts verified statistics from your dataset, renders an interactive chart, and explains the underlying statistical/ML theory
                {selectedModel !== '__builtin__' ? ` using local Ollama (${selectedModel})` : ''}.
              </p>

              <div className="mt-5 grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                {dynamicPrompts.map((sp) => (
                  <button
                    key={sp.title}
                    onClick={() => sendPrompt(sp.prompt)}
                    className="group rounded-xl border border-slate-200 bg-slate-50/70 p-3.5 text-left transition hover:border-blue-400 hover:bg-blue-50/40"
                  >
                    <span className="inline-block rounded border border-slate-200 bg-white px-1.5 py-0.5 text-[10px] font-bold uppercase text-blue-700">
                      {sp.tag}
                    </span>
                    <div className="mt-1.5 text-xs font-bold text-slate-800 group-hover:text-blue-700">{sp.title}</div>
                    <div className="mt-0.5 line-clamp-2 text-[11px] text-slate-500">{sp.prompt}</div>
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="mx-auto max-w-4xl space-y-5">
            {messages.map((m) => (
              <div key={m.id} className={`flex gap-3 ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                {m.role === 'assistant' && (
                  <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-blue-200 bg-blue-50 text-blue-600">
                    <Bot className="h-4 w-4" />
                  </div>
                )}

                <div
                  className={`max-w-[88%] rounded-2xl px-4 py-3.5 text-sm ${
                    m.role === 'user'
                      ? 'bg-blue-600 text-white shadow-xs'
                      : 'w-full border border-slate-200 bg-white text-slate-800 shadow-2xs'
                  }`}
                >
                  {m.role === 'assistant' && (
                    <div className="mb-2 flex items-center justify-between gap-2 border-b border-slate-100 pb-2 text-[11px]">
                      <div className="flex items-center gap-2">
                        <span className="font-bold text-slate-800">
                          {m.response?.llm_enhanced
                            ? `Ollama · ${m.response.llm_model}`
                            : 'Forecast AI Engine'}
                        </span>
                        <span className="text-slate-400">· {m.timestamp}</span>
                      </div>
                      <button
                        onClick={() => handleCopy(m.id, m.text)}
                        className="flex items-center gap-1 rounded-md px-1.5 py-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                        title="Copy answer"
                      >
                        {copiedId === m.id ? <Check className="h-3 w-3 text-emerald-600" /> : <Copy className="h-3 w-3" />}
                        <span>{copiedId === m.id ? 'Copied' : 'Copy'}</span>
                      </button>
                    </div>
                  )}

                  {m.role === 'user' ? (
                    <div className="whitespace-pre-wrap leading-relaxed">{m.text}</div>
                  ) : (
                    <MarkdownText content={m.text} />
                  )}

                  {m.response?.llm_warning && (
                    <div className="mt-2.5 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                      {m.response.llm_warning}
                    </div>
                  )}

                  {/* Statistical / Data Science Theory Card */}
                  {m.response?.theory && (
                    <div className="mt-3 rounded-xl border border-indigo-200/80 bg-indigo-50/60 p-3.5 text-xs leading-relaxed text-slate-700">
                      <div className="mb-1 flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-indigo-700">
                        <BookOpen className="h-3.5 w-3.5" />
                        <span>Theory &amp; Methodology</span>
                      </div>
                      <MarkdownText content={m.response.theory} />
                    </div>
                  )}

                  {/* Generated / Executed SQL Badge */}
                  {m.response?.sql_used && (
                    <div className="mt-2.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-[11px] text-slate-700">
                      <span className="mr-2 font-bold text-blue-700">SQL:</span>
                      {m.response.sql_used}
                    </div>
                  )}

                  {m.response?.llm_enhanced && m.response.computed_summary && (
                    <div className="mt-2.5">
                      <button
                        onClick={() =>
                          setExpandedEvidence((prev) => ({ ...prev, [m.id]: !prev[m.id] }))
                        }
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-semibold text-slate-600 hover:bg-slate-100"
                      >
                        <Cpu className="h-3 w-3 text-blue-600" />
                        Verified Statistical Evidence
                        {expandedEvidence[m.id] ? (
                          <ChevronUp className="h-3 w-3" />
                        ) : (
                          <ChevronDown className="h-3 w-3" />
                        )}
                      </button>
                      {expandedEvidence[m.id] && (
                        <div className="mt-2 rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs">
                          <MarkdownText content={m.response.computed_summary} />
                        </div>
                      )}
                    </div>
                  )}

                  {m.response?.chart && (
                    <div className="mt-3 rounded-xl border border-slate-200 bg-white p-2">
                      {renderInlineChart(m.response.chart)}
                    </div>
                  )}

                  {m.response?.table && m.response.table.length > 0 && (
                    <div className="mt-3 max-h-56 overflow-auto rounded-xl border border-slate-200">
                      <table className="w-full text-left text-xs">
                        <thead className="sticky top-0 bg-slate-100 text-slate-600">
                          <tr>
                            {Object.keys(m.response.table[0])
                              .slice(0, 8)
                              .map((k) => (
                                <th key={k} className="whitespace-nowrap px-2.5 py-1.5 font-semibold">
                                  {k}
                                </th>
                              ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 bg-white">
                          {m.response.table.slice(0, 12).map((row, rIdx) => (
                            <tr key={rIdx} className="hover:bg-slate-50">
                              {Object.keys(m.response!.table![0])
                                .slice(0, 8)
                                .map((k) => (
                                  <td key={k} className="tabular-nums whitespace-nowrap px-2.5 py-1.5 text-slate-700">
                                    {typeof row[k] === 'object' && row[k] !== null
                                      ? JSON.stringify(row[k])
                                      : String(row[k] ?? '')}
                                  </td>
                                ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}

                  {m.response?.suggestions && m.response.suggestions.length > 0 && (
                    <div className="mt-3 flex flex-wrap gap-1.5 border-t border-slate-100 pt-2.5">
                      {m.response.suggestions.map((s) => (
                        <button
                          key={s}
                          onClick={() => sendPrompt(s)}
                          className="rounded-lg border border-blue-200 bg-blue-50 px-2.5 py-1 text-[11px] font-semibold text-blue-700 hover:bg-blue-100"
                        >
                          {s}
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                {m.role === 'user' && (
                  <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-slate-200 text-slate-700">
                    <User className="h-4 w-4" />
                  </div>
                )}
              </div>
            ))}

            {loading && (
              <div className="flex items-center gap-3">
                <div className="flex h-8 w-8 items-center justify-center rounded-xl border border-blue-200 bg-blue-50 text-blue-600">
                  <Bot className="h-4 w-4 animate-pulse" />
                </div>
                <div className="rounded-2xl border border-slate-200 bg-white px-4 py-2.5 text-xs font-medium text-slate-600 shadow-2xs">
                  Extracting insights, generating chart &amp; theory
                  {selectedModel !== '__builtin__' ? ` via Ollama (${selectedModel})` : ''}...
                </div>
              </div>
            )}
            <div ref={threadEndRef} />
          </div>
        )}
      </div>

      {/* Bottom Prompt Composer with Ollama Model Selector next to Ask AI */}
      <div className="border-t border-slate-200 bg-white px-6 py-4">
        <ErrorAlert message={error} />
        <div className="mx-auto max-w-4xl">
          <div className="mb-2 flex items-center justify-between text-[11px]">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setQueryMode('ai')}
                className={`flex items-center gap-1 rounded-md px-2.5 py-1 font-semibold transition ${
                  queryMode === 'ai' ? 'bg-blue-50 text-blue-700' : 'text-slate-500 hover:bg-slate-100'
                }`}
              >
                <Sparkles className="h-3 w-3" />
                Ask AI
              </button>
              <button
                type="button"
                onClick={() => {
                  setQueryMode('sql');
                  if (!input.trim().toLowerCase().startsWith('select')) {
                    setInput('SELECT * FROM data LIMIT 15');
                  }
                }}
                className={`flex items-center gap-1 rounded-md px-2.5 py-1 font-semibold transition ${
                  queryMode === 'sql' ? 'bg-blue-50 text-blue-700' : 'text-slate-500 hover:bg-slate-100'
                }`}
              >
                <Terminal className="h-3 w-3" />
                DuckDB SQL
              </button>
            </div>
            <span className="hidden text-slate-400 sm:inline">Enter to send · Ollama local LLM</span>
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendPrompt(input);
            }}
            className="flex flex-wrap items-center gap-2"
          >
            <input
              type="text"
              placeholder={
                queryMode === 'sql'
                  ? 'Write DuckDB SQL against table `data`...'
                  : `Ask for insights, theory & charts on ${dataset.name}...`
              }
              value={input}
              onChange={(e) => setInput(e.target.value)}
              className={`min-w-[240px] flex-1 rounded-xl border border-slate-300 bg-slate-50/70 px-4 py-2.5 text-sm text-slate-900 outline-none transition focus:border-blue-600 focus:bg-white focus:ring-2 focus:ring-blue-600/15 ${
                queryMode === 'sql' ? 'font-mono text-xs' : ''
              }`}
            />

            {/* Ollama Model Selector right next to Ask AI button */}
            <div className="flex items-center gap-1 rounded-xl border border-slate-300 bg-slate-50 px-2.5 py-1.5">
              <Cpu className={`h-3.5 w-3.5 shrink-0 ${ollamaOnline ? 'text-emerald-600' : 'text-slate-400'}`} />
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                title="Select system Ollama LLM model"
                className="bg-transparent py-1 text-xs font-semibold text-slate-800 outline-none"
              >
                {ollamaModels.length > 0 ? (
                  ollamaModels.map((m) => (
                    <option key={m.name} value={m.name}>
                      Ollama: {m.name} {m.parameter_size ? `(${m.parameter_size})` : ''}
                    </option>
                  ))
                ) : (
                  <option value="__builtin__" disabled>
                    Ollama: No local models
                  </option>
                )}
                <option value="__builtin__">Built-in AI Engine</option>
              </select>
              <button
                type="button"
                onClick={() => discoverOllama(false)}
                disabled={loadingModels}
                title="Refresh local Ollama models"
                className="rounded-md p-1 text-slate-500 hover:bg-slate-200/70 hover:text-slate-800"
              >
                <RefreshCw className={`h-3 w-3 ${loadingModels ? 'animate-spin' : ''}`} />
              </button>
            </div>

            <button
              type="submit"
              disabled={loading || !input.trim()}
              className="flex items-center gap-2 rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-blue-700 disabled:opacity-50"
            >
              <Send className="h-4 w-4" />
              Ask AI
            </button>
          </form>
        </div>
      </div>
    </div>
  );
};
