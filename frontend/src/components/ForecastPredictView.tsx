import React, { useState } from 'react';
import { Cpu, TrendingUp, Layers, Play, Sparkles, Download } from 'lucide-react';
import { api } from '../api';
import type {
  ActiveDatasetPayload,
  MultivariateForecastResult,
  TrainMLResult,
  UnivariateForecastResult,
} from '../types';
import { ErrorAlert, InsightBanner, KpiCard, LoadingOverlay, Panel, SelectField } from './UI';
import { PlotlyChart } from './PlotlyChart';

const PALETTE = ['#0284c7', '#7c3aed', '#059669', '#d97706', '#e11d48', '#0891b2'];

export const ForecastPredictView: React.FC<{ dataset: ActiveDatasetPayload }> = ({ dataset }) => {
  const profile = dataset.profile!;
  const allCols = profile.column_details.map((c) => c.name);
  const numCols = profile.roles.numeric;
  const dtCols = profile.roles.datetime.length ? profile.roles.datetime : allCols;

  const [subTab, setSubTab] = useState<'ml' | 'univariate' | 'multivariate'>('ml');

  // --- Tabular ML State ---
  const [mlTarget, setMlTarget] = useState(profile.recommended.target_col || allCols[allCols.length - 1] || '');
  const [mlFeatures, setMlFeatures] = useState<string[]>(
    allCols.filter((c) => c !== (profile.recommended.target_col || allCols[allCols.length - 1]) && !profile.roles.id.includes(c))
  );
  const [mlTask, setMlTask] = useState('auto');
  const [mlModel, setMlModel] = useState('compare_all');
  const [testSize, setTestSize] = useState(0.2);
  const [cvFolds, setCvFolds] = useState(5);
  const [mlResult, setMlResult] = useState<TrainMLResult | null>(null);
  const [whatIfValues, setWhatIfValues] = useState<Record<string, any>>({});
  const [whatIfPred, setWhatIfPred] = useState<any>(null);

  // --- Univariate Forecast State ---
  const [uniDate, setUniDate] = useState(profile.recommended.datetime_col || dtCols[0] || '');
  const [uniTarget, setUniTarget] = useState(profile.recommended.target_col || numCols[0] || '');
  const [uniHorizon, setUniHorizon] = useState(14);
  const [uniFreq, setUniFreq] = useState('auto');
  const [uniModel, setUniModel] = useState('ensemble');
  const [uniAgg, setUniAgg] = useState('sum');
  const [uniResult, setUniResult] = useState<UnivariateForecastResult | null>(null);

  // --- Multivariate Forecast State ---
  const [mvDate, setMvDate] = useState(profile.recommended.datetime_col || dtCols[0] || '');
  const [mvTargets, setMvTargets] = useState<string[]>(
    profile.recommended.multivariate_cols.length >= 2
      ? profile.recommended.multivariate_cols
      : numCols.slice(0, Math.min(3, numCols.length))
  );
  const [mvHorizon, setMvHorizon] = useState(14);
  const [mvFreq, setMvFreq] = useState('auto');
  const [mvModel, setMvModel] = useState('lstm');
  const [mvAgg, setMvAgg] = useState('sum');
  const [mvLags, setMvLags] = useState(5);
  const [mvNormalize, setMvNormalize] = useState(false);
  const [mvResult, setMvResult] = useState<MultivariateForecastResult | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleTrainML = async () => {
    if (!mlTarget) return;
    setLoading(true);
    setError(null);
    setWhatIfPred(null);
    try {
      const res = await api.trainML({
        dataset_id: dataset.dataset_id || undefined,
        target_col: mlTarget,
        feature_cols: mlFeatures,
        task_type: mlTask,
        model_type: mlModel,
        test_size: testSize,
        cv_folds: cvFolds,
      });
      setMlResult(res);
      const defaults: Record<string, any> = {};
      res.input_schema.forEach((f) => {
        defaults[f.name] = f.default;
      });
      setWhatIfValues(defaults);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleWhatIfPredict = async () => {
    if (!mlResult) return;
    setError(null);
    try {
      const res = await api.predictRow(mlResult.model_id, whatIfValues);
      setWhatIfPred(res);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const handleUnivariateForecast = async () => {
    if (!uniDate || !uniTarget) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.forecastUnivariate({
        dataset_id: dataset.dataset_id || undefined,
        date_col: uniDate,
        target_col: uniTarget,
        horizon: uniHorizon,
        freq: uniFreq,
        model_type: uniModel,
        agg: uniAgg,
        confidence: 0.95,
      });
      setUniResult(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleMultivariateForecast = async () => {
    if (!mvDate || mvTargets.length < 2) {
      setError('Select at least 2 numeric variables together for multivariate time-series forecasting.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await api.forecastMultivariate({
        dataset_id: dataset.dataset_id || undefined,
        date_col: mvDate,
        target_cols: mvTargets,
        horizon: mvHorizon,
        freq: mvFreq,
        model_type: mvModel,
        agg: mvAgg,
        lags: mvLags,
        confidence: 0.95,
      });
      setMvResult(res);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const toggleMlFeature = (col: string) => {
    setMlFeatures((prev) =>
      prev.includes(col) ? (prev.length > 1 ? prev.filter((c) => c !== col) : prev) : [...prev, col]
    );
  };

  const toggleMvTarget = (col: string) => {
    setMvTargets((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  };

  const downloadMultivariateCsv = () => {
    if (!mvResult || !mvResult.forecast_table.length) return;
    const cols = Object.keys(mvResult.forecast_table[0]);
    const csv = [
      cols.join(','),
      ...mvResult.forecast_table.map((row) => cols.map((c) => row[c] ?? '').join(',')),
    ].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `multivariate_forecast_${mvResult.model}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* Sub-navigation */}
      <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-slate-200 bg-white p-2 shadow-xs">
        <button
          onClick={() => { setSubTab('ml'); setError(null); }}
          className={`flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold transition ${
            subTab === 'ml' ? 'bg-indigo-600 text-white shadow-sm' : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
          }`}
        >
          <Cpu className="h-4 w-4" />
          1. Train Predictive Model (Select Target)
        </button>
        <button
          onClick={() => { setSubTab('univariate'); setError(null); }}
          className={`flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold transition ${
            subTab === 'univariate' ? 'bg-indigo-600 text-white shadow-sm' : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
          }`}
        >
          <TrendingUp className="h-4 w-4" />
          2. Univariate Time-Series Forecast
        </button>
        <button
          onClick={() => { setSubTab('multivariate'); setError(null); }}
          className={`flex items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-semibold transition ${
            subTab === 'multivariate' ? 'bg-cyan-600 text-white shadow-sm' : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
          }`}
        >
          <Layers className="h-4 w-4" />
          3. Multivariate Time-Series Forecast (Multi-Variable Together)
        </button>
      </div>

      <ErrorAlert message={error} />

      {/* ==================== 1. TABULAR ML TRAINING & PREDICTION ==================== */}
      {subTab === 'ml' && (
        <div className="space-y-6">
          <Panel
            title="AutoML Model Training Studio"
            subtitle="Select any target column from your dataset, benchmark XGBoost, Random Forest, LSTM, GRU, and run live What-If predictions"
            right={
              <button
                onClick={handleTrainML}
                disabled={loading}
                className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                Train Model(s)
              </button>
            }
          >
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <SelectField
                label="Target Column to Predict"
                value={mlTarget}
                onChange={(v) => {
                  setMlTarget(v);
                  setMlFeatures(allCols.filter((c) => c !== v && !profile.roles.id.includes(c)));
                }}
                options={allCols.map((c) => ({ label: c, value: c }))}
                className="lg:col-span-3"
              />
              <SelectField
                label="Task Type"
                value={mlTask}
                onChange={setMlTask}
                options={[
                  { label: 'Auto-Detect', value: 'auto' },
                  { label: 'Regression (Continuous)', value: 'regression' },
                  { label: 'Classification (Discrete)', value: 'classification' },
                ]}
                className="lg:col-span-2"
              />
              <SelectField
                label="Algorithm"
                value={mlModel}
                onChange={setMlModel}
                options={[
                  { label: 'Compare All (XGB + RF + LSTM + GRU)', value: 'compare_all' },
                  { label: 'XGBoost', value: 'xgboost' },
                  { label: 'Random Forest', value: 'random_forest' },
                  { label: 'LSTM (PyTorch Deep Learning)', value: 'lstm' },
                  { label: 'GRU (PyTorch Deep Learning)', value: 'gru' },
                  { label: 'Hist Gradient Boosting', value: 'gradient_boosting' },
                  { label: 'Extra Trees', value: 'extra_trees' },
                  { label: 'Ridge / Logistic Linear', value: 'linear' },
                ]}
                className="lg:col-span-3"
              />
              <label className="flex flex-col gap-1 text-xs lg:col-span-2">
                <span className="font-medium text-slate-600">Test Split ({Math.round(testSize * 100)}%)</span>
                <input
                  type="range"
                  min={0.1}
                  max={0.4}
                  step={0.05}
                  value={testSize}
                  onChange={(e) => setTestSize(Number(e.target.value))}
                  className="mt-2 accent-indigo-600"
                />
              </label>
              <SelectField
                label="CV Folds"
                value={cvFolds}
                onChange={(v) => setCvFolds(Number(v))}
                options={[3, 5, 10].map((k) => ({ label: `${k}-Fold CV`, value: String(k) }))}
                className="lg:col-span-2"
              />
            </div>

            <div className="mt-4">
              <div className="mb-1.5 text-xs font-medium text-slate-600">
                Selected Feature Columns ({mlFeatures.length} selected)
              </div>
              <div className="flex flex-wrap gap-1.5">
                {allCols
                  .filter((c) => c !== mlTarget)
                  .map((col) => (
                    <button
                      key={col}
                      type="button"
                      onClick={() => toggleMlFeature(col)}
                      className={`rounded-lg border px-2.5 py-1 text-xs transition ${
                        mlFeatures.includes(col)
                          ? 'border-indigo-500 bg-indigo-50 font-medium text-indigo-700'
                          : 'border-slate-300 bg-white text-slate-600 hover:border-slate-400'
                      }`}
                    >
                      {col}
                    </button>
                  ))}
              </div>
            </div>
          </Panel>

          {loading && <LoadingOverlay label="Training XGBoost, Random Forest, LSTM & GRU pipelines..." />}

          {mlResult && !loading && (
            <>
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-5">
                <KpiCard label="Winning Model" value={mlResult.best_model} sub={`${mlResult.task_type.toUpperCase()}`} accent="indigo" />
                {mlResult.task_type === 'regression' ? (
                  <>
                    <KpiCard label="Test R² Score" value={mlResult.best_metrics.r2} sub={`CV R²: ${mlResult.best_metrics.cv_score}`} accent="emerald" />
                    <KpiCard label="Test RMSE" value={mlResult.best_metrics.rmse} accent="cyan" />
                    <KpiCard label="Test MAE" value={mlResult.best_metrics.mae} accent="amber" />
                    <KpiCard label="MAPE" value={mlResult.best_metrics.mape !== null ? `${mlResult.best_metrics.mape}%` : 'N/A'} accent="rose" />
                  </>
                ) : (
                  <>
                    <KpiCard label="Accuracy" value={`${(mlResult.best_metrics.accuracy * 100).toFixed(1)}%`} accent="emerald" />
                    <KpiCard label="Weighted F1" value={mlResult.best_metrics.f1_weighted} sub={`CV F1: ${mlResult.best_metrics.cv_score}`} accent="cyan" />
                    <KpiCard label="ROC-AUC" value={mlResult.best_metrics.roc_auc ?? 'N/A'} accent="amber" />
                    <KpiCard label="Test Rows" value={mlResult.test_rows} sub={`Train: ${mlResult.train_rows}`} accent="indigo" />
                  </>
                )}
              </div>

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                <Panel title="Model Benchmark Leaderboard" className="lg:col-span-6">
                  <div className="overflow-x-auto rounded-xl border border-slate-200">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-100 text-slate-600">
                        <tr>
                          <th className="px-3 py-2.5 font-semibold">Algorithm</th>
                          {mlResult.task_type === 'regression' ? (
                            <>
                              <th className="px-3 py-2.5 font-semibold">R²</th>
                              <th className="px-3 py-2.5 font-semibold">RMSE</th>
                              <th className="px-3 py-2.5 font-semibold">MAE</th>
                              <th className="px-3 py-2.5 font-semibold">CV R²</th>
                            </>
                          ) : (
                            <>
                              <th className="px-3 py-2.5 font-semibold">Accuracy</th>
                              <th className="px-3 py-2.5 font-semibold">F1</th>
                              <th className="px-3 py-2.5 font-semibold">ROC-AUC</th>
                              <th className="px-3 py-2.5 font-semibold">CV F1</th>
                            </>
                          )}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200 bg-white">
                        {mlResult.leaderboard.map((row, idx) => (
                          <tr key={row.key} className={idx === 0 ? 'bg-indigo-50/70' : 'hover:bg-slate-50'}>
                            <td className="px-3 py-2.5 font-semibold text-slate-900">
                              {row.model} {idx === 0 && <span className="ml-1 rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] text-emerald-700">BEST</span>}
                            </td>
                            {mlResult.task_type === 'regression' ? (
                              <>
                                <td className="px-3 py-2.5 font-mono font-semibold text-emerald-700">{row.r2}</td>
                                <td className="px-3 py-2.5 font-mono text-slate-700">{row.rmse}</td>
                                <td className="px-3 py-2.5 font-mono text-slate-700">{row.mae}</td>
                                <td className="px-3 py-2.5 font-mono text-cyan-700">{row.cv_score}</td>
                              </>
                            ) : (
                              <>
                                <td className="px-3 py-2.5 font-mono font-semibold text-emerald-700">{(row.accuracy * 100).toFixed(1)}%</td>
                                <td className="px-3 py-2.5 font-mono text-slate-700">{row.f1_weighted}</td>
                                <td className="px-3 py-2.5 font-mono text-slate-700">{row.roc_auc ?? 'N/A'}</td>
                                <td className="px-3 py-2.5 font-mono text-cyan-700">{row.cv_score}</td>
                              </>
                            )}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </Panel>

                <Panel title={`Feature Importance (${mlResult.best_model})`} className="lg:col-span-6">
                  <PlotlyChart
                    height={270}
                    data={[
                      {
                        type: 'bar',
                        orientation: 'h',
                        y: [...mlResult.feature_importances].reverse().map((f) => f.feature),
                        x: [...mlResult.feature_importances].reverse().map((f) => f.importance_pct),
                        marker: { color: '#4f46e5' },
                      },
                    ]}
                    layout={{
                      margin: { t: 15, r: 20, b: 35, l: 120 },
                      xaxis: { title: 'Importance %' },
                    }}
                  />
                </Panel>

                <Panel
                  title={mlResult.task_type === 'regression' ? 'Actual vs Predicted Values (Holdout Test Set)' : 'Confusion Matrix (Holdout Test Set)'}
                  className="lg:col-span-6"
                >
                  {mlResult.task_type === 'regression' ? (
                    <PlotlyChart
                      height={330}
                      data={[
                        {
                          type: 'scatter',
                          mode: 'markers',
                          name: 'Test Samples',
                          x: mlResult.diagnostics.actual,
                          y: mlResult.diagnostics.predicted,
                          marker: { color: '#0284c7', size: 6, opacity: 0.7 },
                        },
                        {
                          type: 'scatter',
                          mode: 'lines',
                          name: 'Ideal 1:1 Line',
                          x: [Math.min(...mlResult.diagnostics.actual), Math.max(...mlResult.diagnostics.actual)],
                          y: [Math.min(...mlResult.diagnostics.actual), Math.max(...mlResult.diagnostics.actual)],
                          line: { color: '#059669', dash: 'dash', width: 2 },
                        },
                      ]}
                      layout={{ xaxis: { title: `Actual ${mlResult.target_col}` }, yaxis: { title: `Predicted ${mlResult.target_col}` } }}
                    />
                  ) : (
                    <PlotlyChart
                      height={330}
                      data={[
                        {
                          type: 'heatmap',
                          z: mlResult.diagnostics.confusion_matrix,
                          x: mlResult.diagnostics.class_names,
                          y: mlResult.diagnostics.class_names,
                          colorscale: 'Blues',
                          text: mlResult.diagnostics.confusion_matrix.map((r: number[]) => r.map(String)),
                          texttemplate: '%{text}',
                        },
                      ]}
                      layout={{ xaxis: { title: 'Predicted Class' }, yaxis: { title: 'Actual Class' } }}
                    />
                  )}
                </Panel>

                <Panel
                  title="Live What-If Prediction Simulator"
                  subtitle={`Run real-time inference against trained ${mlResult.best_model} (${mlResult.target_col})`}
                  className="lg:col-span-6"
                  right={
                    <button
                      onClick={handleWhatIfPredict}
                      className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      Predict Outcome
                    </button>
                  }
                >
                  <div className="grid max-h-56 grid-cols-1 gap-2.5 overflow-y-auto pr-1 sm:grid-cols-2">
                    {mlResult.input_schema.map((field) => (
                      <label key={field.name} className="flex flex-col gap-1 text-xs">
                        <span className="font-medium text-slate-600">{field.name}</span>
                        {field.type === 'select' ? (
                          <select
                            value={whatIfValues[field.name] ?? field.default}
                            onChange={(e) => setWhatIfValues({ ...whatIfValues, [field.name]: e.target.value })}
                            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900"
                          >
                            {(field.options || []).map((opt) => (
                              <option key={opt} value={opt}>
                                {opt}
                              </option>
                            ))}
                          </select>
                        ) : field.type === 'date' ? (
                          <input
                            type="date"
                            value={whatIfValues[field.name] ?? field.default}
                            onChange={(e) => setWhatIfValues({ ...whatIfValues, [field.name]: e.target.value })}
                            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900"
                          />
                        ) : (
                          <input
                            type="number"
                            step="any"
                            value={whatIfValues[field.name] ?? field.default}
                            onChange={(e) => setWhatIfValues({ ...whatIfValues, [field.name]: Number(e.target.value) })}
                            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900"
                          />
                        )}
                      </label>
                    ))}
                  </div>

                  {whatIfPred && (
                    <div className="mt-4 rounded-xl border border-emerald-300 bg-emerald-50 p-3.5">
                      <div className="text-xs font-medium text-emerald-700">Predicted {whatIfPred.target_col}</div>
                      <div className="mt-1 text-2xl font-bold text-slate-900">
                        {typeof whatIfPred.prediction === 'number'
                          ? whatIfPred.prediction.toLocaleString(undefined, { maximumFractionDigits: 3 })
                          : String(whatIfPred.prediction)}
                      </div>
                      {whatIfPred.probabilities && (
                        <div className="mt-2 flex flex-wrap gap-2">
                          {whatIfPred.probabilities.map((p: any) => (
                            <span key={p.class} className="rounded-md border border-slate-200 bg-white px-2 py-1 text-[11px] text-slate-700">
                              {p.class}: <span className="font-semibold text-indigo-700">{p.probability}%</span>
                            </span>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </Panel>
              </div>
            </>
          )}
        </div>
      )}

      {/* ==================== 2. UNIVARIATE TIME-SERIES FORECAST ==================== */}
      {subTab === 'univariate' && (
        <div className="space-y-6">
          <Panel
            title="Univariate Time-Series Forecasting"
            subtitle="Backtest & forecast a single KPI with LSTM, GRU, XGBoost, Random Forest, Ensemble, Holt-Winters, or SARIMAX"
            right={
              <button
                onClick={handleUnivariateForecast}
                disabled={loading}
                className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                Run Forecast
              </button>
            }
          >
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              <SelectField label="Date Column" value={uniDate} onChange={setUniDate} options={dtCols.map((c) => ({ label: c, value: c }))} />
              <SelectField label="Target Series" value={uniTarget} onChange={setUniTarget} options={numCols.map((c) => ({ label: c, value: c }))} />
              <SelectField
                label="Forecast Model"
                value={uniModel}
                onChange={setUniModel}
                options={[
                  { label: 'Ensemble (LSTM + GRU + XGB + RF)', value: 'ensemble' },
                  { label: 'LSTM (PyTorch Sequence)', value: 'lstm' },
                  { label: 'GRU (PyTorch Sequence)', value: 'gru' },
                  { label: 'XGBoost (Lag + Fourier)', value: 'xgboost' },
                  { label: 'Random Forest (Lag + Fourier)', value: 'random_forest' },
                  { label: 'Holt-Winters Seasonal', value: 'holt_winters' },
                  { label: 'SARIMAX (ARIMA)', value: 'sarimax' },
                ]}
              />
              <SelectField
                label="Frequency"
                value={uniFreq}
                onChange={setUniFreq}
                options={[
                  { label: 'Auto-Detect', value: 'auto' },
                  { label: 'Daily (D)', value: 'D' },
                  { label: 'Weekly (W)', value: 'W' },
                  { label: 'Monthly (M)', value: 'M' },
                ]}
              />
              <SelectField
                label="Aggregation"
                value={uniAgg}
                onChange={setUniAgg}
                options={[
                  { label: 'Sum', value: 'sum' },
                  { label: 'Mean', value: 'mean' },
                ]}
              />
              <label className="flex flex-col gap-1 text-xs">
                <span className="font-medium text-slate-600">Horizon (Periods)</span>
                <input
                  type="number"
                  min={2}
                  max={120}
                  value={uniHorizon}
                  onChange={(e) => setUniHorizon(Number(e.target.value))}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                />
              </label>
            </div>
          </Panel>

          {loading && <LoadingOverlay label="Training sequence models & running time-series backtest..." />}

          {uniResult && !loading && (
            <>
              <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
                <KpiCard label="Model & Frequency" value={uniResult.model.toUpperCase()} sub={`Freq: ${uniResult.freq}`} accent="indigo" />
                <KpiCard label="Backtest RMSE" value={uniResult.backtest.rmse.toLocaleString()} accent="cyan" />
                <KpiCard label="Backtest MAE" value={uniResult.backtest.mae.toLocaleString()} accent="amber" />
                <KpiCard
                  label="Backtest MAPE"
                  value={uniResult.backtest.mape !== null ? `${uniResult.backtest.mape}%` : 'N/A'}
                  accent="emerald"
                />
              </div>

              <InsightBanner insights={uniResult.insights} title="Time-Series Forecast Insights" />

              <Panel title={`${uniResult.target_col} — Historical, Holdout Validation & ${uniResult.horizon}-Step Forecast`}>
                <PlotlyChart
                  height={430}
                  data={[
                    {
                      type: 'scatter',
                      mode: 'lines',
                      name: '95% Upper Bound',
                      x: uniResult.forecast.dates,
                      y: uniResult.forecast.upper,
                      line: { width: 0 },
                      showlegend: false,
                    },
                    {
                      type: 'scatter',
                      mode: 'lines',
                      name: '95% Confidence Band',
                      x: uniResult.forecast.dates,
                      y: uniResult.forecast.lower,
                      fill: 'tonexty',
                      fillcolor: 'rgba(5, 150, 105, 0.14)',
                      line: { width: 0 },
                    },
                    {
                      type: 'scatter',
                      mode: 'lines',
                      name: 'Historical Actuals',
                      x: uniResult.history.dates,
                      y: uniResult.history.values,
                      line: { color: '#0284c7', width: 2 },
                    },
                    {
                      type: 'scatter',
                      mode: 'lines+markers',
                      name: 'Holdout Backtest Pred',
                      x: uniResult.backtest.dates,
                      y: uniResult.backtest.predicted,
                      line: { color: '#d97706', width: 2, dash: 'dot' },
                      marker: { size: 5 },
                    },
                    {
                      type: 'scatter',
                      mode: 'lines+markers',
                      name: 'Future Forecast',
                      x: uniResult.forecast.dates,
                      y: uniResult.forecast.values,
                      line: { color: '#059669', width: 3 },
                      marker: { size: 5 },
                    },
                  ]}
                  layout={{ yaxis: { title: uniResult.target_col } }}
                />
              </Panel>
            </>
          )}
        </div>
      )}

      {/* ==================== 3. MULTIVARIATE TIME-SERIES FORECAST ==================== */}
      {subTab === 'multivariate' && (
        <div className="space-y-6">
          <Panel
            title="Multivariate Time-Series Forecasting (Multiple Variables Together)"
            subtitle="Jointly model cross-variable dependencies & forecast 2+ KPIs simultaneously via LSTM, GRU, XGBoost, Random Forest, or VAR"
            right={
              <div className="flex gap-2">
                {mvResult && (
                  <button
                    onClick={downloadMultivariateCsv}
                    className="flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:border-slate-400"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Export Forecast CSV
                  </button>
                )}
                <button
                  onClick={handleMultivariateForecast}
                  disabled={loading}
                  className="flex items-center gap-1.5 rounded-lg bg-cyan-600 px-4 py-2 text-xs font-semibold text-white hover:bg-cyan-500 disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5" />
                  Forecast Together
                </button>
              </div>
            }
          >
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              <SelectField label="Date Column" value={mvDate} onChange={setMvDate} options={dtCols.map((c) => ({ label: c, value: c }))} />
              <SelectField
                label="Multivariate Model"
                value={mvModel}
                onChange={setMvModel}
                options={[
                  { label: 'Multivariate LSTM (PyTorch)', value: 'lstm' },
                  { label: 'Multivariate GRU (PyTorch)', value: 'gru' },
                  { label: 'Multivariate XGBoost', value: 'multi_output_xgboost' },
                  { label: 'Multivariate Random Forest', value: 'multi_output_rf' },
                  { label: 'Ensemble (LSTM+GRU+XGB+RF)', value: 'ensemble' },
                  { label: 'VAR (Vector Autoregression)', value: 'var' },
                ]}
              />
              <SelectField
                label="Frequency"
                value={mvFreq}
                onChange={setMvFreq}
                options={[
                  { label: 'Auto-Detect', value: 'auto' },
                  { label: 'Daily (D)', value: 'D' },
                  { label: 'Weekly (W)', value: 'W' },
                  { label: 'Monthly (M)', value: 'M' },
                ]}
              />
              <SelectField
                label="Aggregation"
                value={mvAgg}
                onChange={setMvAgg}
                options={[
                  { label: 'Sum', value: 'sum' },
                  { label: 'Mean', value: 'mean' },
                ]}
              />
              <label className="flex flex-col gap-1 text-xs">
                <span className="font-medium text-slate-600">Horizon (Periods)</span>
                <input
                  type="number"
                  min={2}
                  max={90}
                  value={mvHorizon}
                  onChange={(e) => setMvHorizon(Number(e.target.value))}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                />
              </label>
              <label className="flex flex-col gap-1 text-xs">
                <span className="font-medium text-slate-600">Sequence Window / Lags</span>
                <input
                  type="number"
                  min={1}
                  max={12}
                  value={mvLags}
                  onChange={(e) => setMvLags(Number(e.target.value))}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
                />
              </label>
            </div>

            <div className="mt-4">
              <div className="mb-1.5 text-xs font-medium text-slate-600">
                Select 2 or More Numeric Variables to Forecast Together ({mvTargets.length} selected)
              </div>
              <div className="flex flex-wrap gap-1.5">
                {numCols.map((col) => (
                  <button
                    key={col}
                    type="button"
                    onClick={() => toggleMvTarget(col)}
                    className={`rounded-lg border px-2.5 py-1 text-xs transition ${
                      mvTargets.includes(col)
                        ? 'border-cyan-600 bg-cyan-50 font-medium text-cyan-800'
                        : 'border-slate-300 bg-white text-slate-600 hover:border-slate-400'
                    }`}
                  >
                    {col}
                  </button>
                ))}
              </div>
            </div>
          </Panel>

          {loading && <LoadingOverlay label="Training joint multivariate sequence model & testing Granger causality..." />}

          {mvResult && !loading && (
            <>
              <InsightBanner insights={mvResult.insights} title="Joint Multivariate Forecast & Granger Causality" />

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {mvResult.metrics.map((m, idx) => (
                  <KpiCard
                    key={m.variable}
                    label={`${m.variable} (Backtest)`}
                    value={m.mape !== null ? `${m.mape}% MAPE` : `MAE ${m.mae}`}
                    sub={`RMSE: ${m.rmse.toLocaleString()} · MAE: ${m.mae.toLocaleString()}`}
                    accent={(['cyan', 'indigo', 'emerald', 'amber'] as const)[idx % 4]}
                  />
                ))}
              </div>

              <Panel
                title="Synchronized Multi-Variable Trajectory (History + Joint Forecast)"
                subtitle="Toggle Z-Score Normalization to compare variables with different scales on one canvas"
                right={
                  <button
                    onClick={() => setMvNormalize(!mvNormalize)}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                      mvNormalize
                        ? 'border-cyan-600 bg-cyan-50 text-cyan-800'
                        : 'border-slate-300 bg-white text-slate-700 hover:border-slate-400'
                    }`}
                  >
                    {mvNormalize ? 'Normalized (Z-Score) ON' : 'Normalize Scales (Z-Score)'}
                  </button>
                }
              >
                {(() => {
                  const traces: any[] = [];
                  mvResult.variables.forEach((v, idx) => {
                    const color = PALETTE[idx % PALETTE.length];
                    const s = mvResult.series[v];
                    const hist = s.history_values;
                    const fc = s.forecast_values;
                    const mean = hist.reduce((a, b) => a + b, 0) / Math.max(hist.length, 1);
                    const std = Math.sqrt(hist.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(hist.length, 1)) || 1;
                    const norm = (arr: number[]) => (mvNormalize ? arr.map((x) => (x - mean) / std) : arr);

                    traces.push({
                      type: 'scatter',
                      mode: 'lines',
                      name: `${v} (Hist)`,
                      x: mvResult.history_dates,
                      y: norm(hist),
                      line: { color, width: 2 },
                    });
                    traces.push({
                      type: 'scatter',
                      mode: 'lines+markers',
                      name: `${v} (Joint FC)`,
                      x: mvResult.forecast_dates,
                      y: norm(fc),
                      line: { color, width: 2.5, dash: 'dash' },
                      marker: { size: 5 },
                    });
                  });
                  return (
                    <PlotlyChart
                      height={410}
                      data={traces}
                      layout={{ yaxis: { title: mvNormalize ? 'Standardized Z-Score' : 'Value' } }}
                    />
                  );
                })()}
              </Panel>

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                {mvResult.variables.map((v, idx) => {
                  const color = PALETTE[idx % PALETTE.length];
                  const s = mvResult.series[v];
                  return (
                    <Panel key={v} title={`${v} — Joint Forecast & 95% Prediction Interval`}>
                      <PlotlyChart
                        height={300}
                        data={[
                          {
                            type: 'scatter',
                            mode: 'lines',
                            x: mvResult.forecast_dates,
                            y: s.forecast_upper,
                            line: { width: 0 },
                            showlegend: false,
                          },
                          {
                            type: 'scatter',
                            mode: 'lines',
                            name: '95% CI',
                            x: mvResult.forecast_dates,
                            y: s.forecast_lower,
                            fill: 'tonexty',
                            fillcolor: 'rgba(2, 132, 199, 0.14)',
                            line: { width: 0 },
                          },
                          {
                            type: 'scatter',
                            mode: 'lines',
                            name: 'History',
                            x: mvResult.history_dates,
                            y: s.history_values,
                            line: { color, width: 2 },
                          },
                          {
                            type: 'scatter',
                            mode: 'lines',
                            name: 'Backtest',
                            x: mvResult.backtest_dates,
                            y: s.backtest_predicted,
                            line: { color: '#d97706', width: 1.5, dash: 'dot' },
                          },
                          {
                            type: 'scatter',
                            mode: 'lines+markers',
                            name: 'Forecast',
                            x: mvResult.forecast_dates,
                            y: s.forecast_values,
                            line: { color: '#059669', width: 2.5 },
                            marker: { size: 4 },
                          },
                        ]}
                      />
                    </Panel>
                  );
                })}
              </div>

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                <Panel
                  title="Granger Causality P-Value Matrix"
                  subtitle="Cell (row, col) tests if Column variable Granger-causes Row variable (p < 0.05 = statistically predictive)"
                  className="lg:col-span-5"
                >
                  <PlotlyChart
                    height={330}
                    data={[
                      {
                        type: 'heatmap',
                        z: mvResult.granger_causality.p_value_matrix.map((row) =>
                          row.map((v) => (v === null ? 1 : v))
                        ),
                        x: mvResult.granger_causality.variables,
                        y: mvResult.granger_causality.variables,
                        zmin: 0,
                        zmax: 0.25,
                        colorscale: [
                          [0, '#059669'],
                          [0.2, '#22d3ee'],
                          [1, '#f1f5f9'],
                        ],
                        text: mvResult.granger_causality.p_value_matrix.map((row) =>
                          row.map((v) => (v === null ? '—' : `p=${v.toFixed(3)}`))
                        ),
                        texttemplate: '%{text}',
                      },
                    ]}
                    layout={{
                      margin: { t: 20, r: 15, b: 65, l: 105 },
                      xaxis: { title: 'Cause (Leading Variable)' },
                      yaxis: { title: 'Effect (Target)' },
                    }}
                  />
                </Panel>

                <Panel title="Joint Multivariate Forecast Table" className="lg:col-span-7">
                  <div className="max-h-80 overflow-auto rounded-xl border border-slate-200">
                    <table className="w-full text-left text-xs">
                      <thead className="sticky top-0 bg-slate-100 text-slate-600">
                        <tr>
                          <th className="px-3 py-2 font-semibold">Date</th>
                          {mvResult.variables.map((v) => (
                            <th key={v} className="px-3 py-2 font-semibold">
                              {v} (Forecast)
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-200 bg-white">
                        {mvResult.forecast_table.map((row, idx) => (
                          <tr key={idx} className="hover:bg-slate-50">
                            <td className="px-3 py-2 font-mono text-slate-900">{String(row.date).slice(0, 10)}</td>
                            {mvResult.variables.map((v) => (
                              <td key={v} className="px-3 py-2 font-mono font-medium text-cyan-700">
                                {Number(row[v]).toLocaleString(undefined, { maximumFractionDigits: 2 })}
                                <span className="ml-1.5 text-[10px] text-slate-400">
                                  [{Number(row[`${v}_lower`]).toFixed(1)}..{Number(row[`${v}_upper`]).toFixed(1)}]
                                </span>
                              </td>
                            ))}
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
      )}
    </div>
  );
};
