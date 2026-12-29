import type {
  ActiveDatasetPayload,
  AssistantResponse,
  CohortResult,
  CohortSchemaInspect,
  DBConnectionConfig,
  DBTableInfo,
  DatasetSummary,
  DynamicCohortResult,
  DynamicTrendResult,
  MultivariateForecastResult,
  RelationshipResult,
  SegmentRelationshipSchemaInspect,
  SegmentResult,
  TrainMLResult,
  TrendAnomalyResult,
  TrendSchemaInspect,
  UnifiedSegmentRelationshipResult,
  UnivariateForecastResult,
} from './types';

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(options?.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data as T;
}

export const api = {
  getDatasets: () =>
    requestJson<{ datasets: DatasetSummary[]; active_dataset_id: string | null }>('/api/datasets'),

  getActiveDataset: () => requestJson<ActiveDatasetPayload>('/api/datasets/active'),

  activateDataset: (datasetId: string) =>
    requestJson<ActiveDatasetPayload>(`/api/datasets/${datasetId}/activate`, { method: 'POST' }),

  deleteDataset: (datasetId: string) =>
    requestJson<{ datasets: DatasetSummary[]; active_dataset_id: string | null }>(
      `/api/datasets/${datasetId}`,
      { method: 'DELETE' }
    ),

  inspectExcelSheets: async (file: File): Promise<{ filename: string; sheets: string[] }> => {
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch('/api/datasets/excel-sheets', { method: 'POST', body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || 'Failed to inspect Excel workbook');
    return data;
  },

  uploadDataset: async (file: File, sheetName?: string): Promise<ActiveDatasetPayload> => {
    const fd = new FormData();
    fd.append('file', file);
    if (sheetName) fd.append('sheet_name', sheetName);
    const res = await fetch('/api/datasets/upload', { method: 'POST', body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || 'File upload failed');
    return data;
  },

  loadDemoDataset: (kind: 'retail_multivariate' | 'saas_revenue' = 'retail_multivariate') =>
    requestJson<ActiveDatasetPayload>(`/api/datasets/demo?kind=${kind}`, { method: 'POST' }),

  testConnection: (config: DBConnectionConfig) =>
    requestJson<{ status: string; dialect: string; tables: DBTableInfo[] }>('/api/connections/test', {
      method: 'POST',
      body: JSON.stringify(config),
    }),

  previewDbQuery: (payload: {
    connection: DBConnectionConfig;
    table_name?: string;
    sql_query?: string;
    limit?: number;
  }) =>
    requestJson<{ columns: string[]; rows: Record<string, any>[]; row_count: number }>(
      '/api/connections/preview',
      { method: 'POST', body: JSON.stringify(payload) }
    ),

  importDbDataset: (payload: {
    connection: DBConnectionConfig;
    table_name?: string;
    sql_query?: string;
    dataset_name?: string;
    limit?: number;
  }) =>
    requestJson<ActiveDatasetPayload>('/api/connections/import', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  inspectCohortSchema: (datasetId?: string) =>
    requestJson<CohortSchemaInspect>(
      `/api/analytics/cohort/inspect${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ''}`
    ),

  evaluateDynamicCohort: (payload: {
    dataset_id?: string;
    date_col?: string | null;
    entity_col?: string | null;
    cohort_col: string;
    dimension_col?: string | null;
    value_col?: string | null;
    status_col?: string | null;
    positive_value?: string | null;
    period: string;
    lsl?: number | null;
    usl?: number | null;
    lsl_col?: string | null;
    usl_col?: string | null;
    unit_col?: string | null;
    filters?: Record<string, any>;
    deduplicate?: boolean;
    drilldown_cohort?: string | null;
  }) =>
    requestJson<DynamicCohortResult>('/api/analytics/cohort/evaluate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  computeCohort: (payload: {
    dataset_id?: string;
    entity_col: string;
    date_col: string;
    value_col?: string;
    period: string;
    metric: string;
  }) =>
    requestJson<CohortResult>('/api/analytics/cohort', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  inspectTrendSchema: (datasetId?: string) =>
    requestJson<TrendSchemaInspect>(
      `/api/analytics/trends/inspect${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ''}`
    ),

  evaluateDynamicTrends: (payload: {
    dataset_id?: string;
    date_col: string;
    metric: string;
    granularity: string;
    agg: string;
    algorithm: string;
    sensitivity_pct: number;
    rolling_window: number;
    decomposition_mode: string;
    category_col?: string | null;
    secondary_col?: string | null;
    entity_col?: string | null;
    status_col?: string | null;
    positive_value?: string | null;
    unit_col?: string | null;
    date_preset?: string;
    date_start?: string | null;
    date_end?: string | null;
    filters?: Record<string, any>;
    deduplicate?: boolean;
  }) =>
    requestJson<DynamicTrendResult>('/api/analytics/trends/evaluate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  computeTrendsAnomalies: (payload: {
    dataset_id?: string;
    date_col: string;
    target_col: string;
    granularity: string;
    agg: string;
    method: string;
    sensitivity: number;
    rolling_window: number;
  }) =>
    requestJson<TrendAnomalyResult>('/api/analytics/trends-anomalies', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  inspectSegmentRelationshipSchema: (datasetId?: string) =>
    requestJson<SegmentRelationshipSchemaInspect>(
      `/api/analytics/segment-relationship/inspect${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ''}`
    ),

  evaluateSegmentRelationship: (payload: {
    dataset_id?: string;
    segment_col: string;
    metric_col?: string | null;
    secondary_col?: string | null;
    date_col?: string | null;
    entity_col?: string | null;
    status_col?: string | null;
    positive_value?: string | null;
    unit_col?: string | null;
    agg?: string;
    view_metric_mode?: string;
    corr_method?: string;
    x_col?: string | null;
    y_col?: string | null;
    granularity?: string;
    date_preset?: string;
    date_start?: string | null;
    date_end?: string | null;
    filters?: Record<string, any>;
    deduplicate?: boolean;
    drilldown_segment?: string | null;
  }) =>
    requestJson<UnifiedSegmentRelationshipResult>('/api/analytics/segment-relationship/evaluate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  computeSegments: (payload: {
    dataset_id?: string;
    segment_col: string;
    metric_cols: string[];
    agg: string;
    secondary_col?: string;
  }) =>
    requestJson<SegmentResult>('/api/analytics/segments', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  computeRelationships: (payload: {
    dataset_id?: string;
    target_col?: string;
    method: string;
    x_col?: string;
    y_col?: string;
    color_col?: string;
  }) =>
    requestJson<RelationshipResult>('/api/analytics/relationships', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  trainML: (payload: {
    dataset_id?: string;
    target_col: string;
    feature_cols?: string[];
    task_type: string;
    model_type: string;
    test_size: number;
    cv_folds: number;
  }) =>
    requestJson<TrainMLResult>('/api/ml/train', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  predictRow: (model_id: string, features: Record<string, any>) =>
    requestJson<{
      model_id: string;
      model_name: string;
      target_col: string;
      task_type: string;
      prediction: any;
      probabilities?: { class: string; probability: number }[];
    }>('/api/ml/predict', {
      method: 'POST',
      body: JSON.stringify({ model_id, features }),
    }),

  forecastUnivariate: (payload: {
    dataset_id?: string;
    date_col: string;
    target_col: string;
    horizon: number;
    freq: string;
    model_type: string;
    agg: string;
    confidence: number;
  }) =>
    requestJson<UnivariateForecastResult>('/api/forecast/univariate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  forecastMultivariate: (payload: {
    dataset_id?: string;
    date_col: string;
    target_cols: string[];
    horizon: number;
    freq: string;
    model_type: string;
    agg: string;
    lags: number;
    confidence: number;
  }) =>
    requestJson<MultivariateForecastResult>('/api/forecast/multivariate', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getAiBrief: (datasetId?: string) =>
    requestJson<{
      dataset_id: string;
      dataset_name: string;
      recommended_target: string | null;
      recommended_date: string | null;
      recommended_multivariate: string[];
      findings: {
        category: string;
        headline: string;
        detail: string;
        action_tab: string;
        action_label: string;
      }[];
    }>(`/api/analytics/ai-brief${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ''}`),

  getOllamaModels: () =>
    requestJson<{
      available: boolean;
      base_url: string;
      models: import('./types').OllamaModelInfo[];
      error?: string;
    }>('/api/assistant/ollama-models'),

  getAssistantSuggestions: (datasetId?: string) =>
    requestJson<{
      suggestions: import('./types').DynamicSuggestion[];
    }>(`/api/assistant/suggestions${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ''}`),

  askAssistant: (payload: {
    dataset_id?: string;
    prompt: string;
    llm_config?: Record<string, any>;
    history?: { role: string; content: string }[];
  }) =>
    requestJson<AssistantResponse>('/api/assistant/chat', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
