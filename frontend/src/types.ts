export type NavTab =
  | 'data'
  | 'overview'
  | 'cohort'
  | 'trends'
  | 'segments'
  | 'relationships'
  | 'forecast'
  | 'assistant';

export interface ColumnDetail {
  name: string;
  dtype: string;
  role: 'datetime' | 'numeric' | 'categorical' | 'boolean' | 'id';
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  stats: Record<string, any>;
}

export interface DatasetProfile {
  rows: number;
  columns: number;
  memory_mb: number;
  missing_cells: number;
  completeness_pct: number;
  duplicate_rows: number;
  quality_score: number;
  roles: {
    datetime: string[];
    numeric: string[];
    categorical: string[];
    boolean: string[];
    id: string[];
  };
  recommended: {
    datetime_col: string | null;
    target_col: string | null;
    segment_col: string | null;
    entity_col: string | null;
    multivariate_cols: string[];
  };
  column_details: ColumnDetail[];
}

export interface DatasetSummary {
  dataset_id: string;
  name: string;
  source_type: string;
  source_detail: string;
  rows: number;
  columns: number;
  created_at: string;
  is_active: boolean;
}

export interface ActiveDatasetPayload {
  dataset_id: string | null;
  name?: string;
  source_type?: string;
  source_detail?: string;
  profile: DatasetProfile | null;
  preview: Record<string, any>[];
  available_sheets?: string[];
  loaded_sheet?: string;
  requires_table_selection?: boolean;
  db_type?: string;
  file_path?: string;
  tables?: DBTableInfo[];
}

export interface DBConnectionConfig {
  db_type: 'postgresql' | 'mysql' | 'sqlite' | 'duckdb' | 'mssql' | 'custom';
  host?: string;
  port?: number;
  database?: string;
  username?: string;
  password?: string;
  file_path?: string;
  sslmode?: string;
  driver?: string;
  connection_url?: string;
}

export interface DBTableInfo {
  schema: string;
  table: string;
  full_name: string;
  type: string;
  row_count: number | null;
}

export interface CohortResult {
  cohorts: string[];
  cohort_sizes: number[];
  periods: number[];
  metric: string;
  matrix: (number | null)[][];
  counts_matrix: (number | null)[][];
  avg_retention_curve: { period: number; avg_retention_pct: number | null }[];
  summary: {
    total_entities: number;
    num_cohorts: number;
    avg_period_1_retention: number | null;
    best_cohort: string | null;
    worst_cohort: string | null;
  };
  insights: string[];
}

export interface TrendAnomalyResult {
  dates: string[];
  values: number[];
  rolling_mean: number[];
  trend_line: number[];
  upper_band: number[];
  lower_band: number[];
  anomalies: {
    index: number;
    date: string;
    value: number;
    expected: number;
    score: number;
    direction: string;
    deviation_pct: number;
  }[];
  summary: {
    points: number;
    mean: number;
    std: number;
    min: number;
    max: number;
    slope: number;
    r_squared: number;
    p_value: number;
    trend_direction: string;
    half_growth_pct: number;
    latest_change_pct: number;
    anomaly_count: number;
  };
  insights: string[];
}

export interface SegmentResult {
  segment_col: string;
  primary_metric: string;
  metrics: string[];
  agg: string;
  summary_rows: Record<string, any>[];
  pareto: { segment: string; value: number; share_pct: number; cumulative_pct: number }[];
  distributions: Record<string, number[]>;
  cross_tab: { rows: string[]; cols: string[]; values: number[][] } | null;
  radar: { segment: string; scores: Record<string, number> }[];
  tests: {
    anova_p_value: number | null;
    kruskal_p_value: number | null;
    is_significant: boolean;
  };
  insights: string[];
}

export interface RelationshipResult {
  method: string;
  columns: string[];
  correlation_matrix: number[][];
  top_pairs: {
    var_a: string;
    var_b: string;
    correlation: number;
    abs_correlation: number;
    p_value: number | null;
  }[];
  scatter: {
    x_col: string;
    y_col: string;
    color_col: string | null;
    x: number[];
    y: number[];
    color: string[] | null;
    regression: {
      x_line: number[];
      y_line: number[];
      slope: number;
      intercept: number;
      r_squared: number;
      correlation: number;
      p_value: number;
    };
  };
  target_col: string;
  drivers: {
    feature: string;
    rf_importance: number;
    mutual_info_pct: number;
    linear_beta: number;
    correlation: number;
  }[];
  insights: string[];
}

export interface TrainMLResult {
  model_id: string;
  task_type: 'regression' | 'classification';
  target_col: string;
  best_model: string;
  train_rows: number;
  test_rows: number;
  best_metrics: Record<string, any>;
  leaderboard: Record<string, any>[];
  feature_importances: { feature: string; importance_pct: number }[];
  diagnostics: Record<string, any>;
  input_schema: {
    name: string;
    type: 'number' | 'select' | 'date';
    default: any;
    min?: number;
    max?: number;
    options?: string[];
  }[];
}

export interface UnivariateForecastResult {
  target_col: string;
  freq: string;
  model: string;
  horizon: number;
  history: { dates: string[]; values: number[] };
  backtest: {
    dates: string[];
    actual: number[];
    predicted: number[];
    rmse: number;
    mae: number;
    mape: number | null;
  };
  forecast: {
    dates: string[];
    values: number[];
    lower: number[];
    upper: number[];
  };
  insights: string[];
}

export interface MultivariateForecastResult {
  model: string;
  freq: string;
  horizon: number;
  variables: string[];
  history_dates: string[];
  backtest_dates: string[];
  forecast_dates: string[];
  series: Record<
    string,
    {
      history_values: number[];
      backtest_predicted: number[];
      forecast_values: number[];
      forecast_lower: number[];
      forecast_upper: number[];
    }
  >;
  metrics: { variable: string; rmse: number; mae: number; mape: number | null }[];
  granger_causality: {
    variables: string[];
    p_value_matrix: (number | null)[][];
    significant_links: { cause: string; effect: string; p_value: number }[];
  };
  forecast_table: Record<string, any>[];
  insights: string[];
}

export interface OllamaModelInfo {
  name: string;
  family: string;
  parameter_size: string;
  quantization_level: string;
  size_gb: number | null;
}

export interface DynamicSuggestion {
  title: string;
  tag: string;
  prompt: string;
}

export interface AssistantResponse {
  mode: string;
  answer: string;
  theory?: string;
  sql_used?: string;
  computed_summary?: string;
  chart: any;
  table: Record<string, any>[] | null;
  suggestions: string[];
  llm_enhanced?: boolean;
  llm_provider?: string;
  llm_model?: string;
  llm_warning?: string;
}
