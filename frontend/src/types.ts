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

export interface CohortSchemaInspect {
  all_columns: string[];
  candidates: {
    date: string[];
    entity: string[];
    cohort: string[];
    dimension: string[];
    value: string[];
    status: string[];
  };
  recommended: {
    date_col: string;
    entity_col: string;
    cohort_col: string;
    dimension_col: string;
    value_col: string;
    status_col: string;
    positive_value: string;
    lsl_col: string;
    usl_col: string;
    lsl: number | null;
    usl: number | null;
    unit_col: string;
  };
  status_values: Record<string, string[]>;
  filter_facets: Record<string, string[]>;
  date_bounds: { min: string; max: string } | null;
}

export interface DynamicCohortResult {
  config: {
    cohort_display_name: string;
    dimension_col: string | null;
    value_col: string | null;
    status_col: string | null;
    positive_value: string | null;
    date_col: string | null;
    entity_col: string | null;
    period: string;
    has_status: boolean;
    has_spec_limits: boolean;
  };
  data_quality: {
    raw_rows: number;
    filtered_rows: number;
    invalid_dates_coerced: number;
    invalid_values_coerced: number;
    duplicates_removed: number;
    unit_warning: string | null;
    distinct_units: string[];
  };
  kpis: {
    total_records: number;
    unique_cohorts: number;
    unique_entities: number | null;
    pass_rate_pct: number | null;
    fail_rate_pct: number | null;
    passed_count: number | null;
    failed_count: number | null;
    pass_rate_delta_pct: number | null;
    avg_value: number | null;
    median_value: number | null;
    std_value: number | null;
    total_value: number | null;
    value_growth_pct: number | null;
    oos_count: number | null;
    oos_pct: number | null;
    avg_period_1_retention: number | null;
  };
  dimension_performance: {
    dimension: string;
    count: number;
    share_pct: number;
    pass_rate_pct: number | null;
    fail_rate_pct: number | null;
    avg_value: number | null;
    median_value: number | null;
    std_value: number | null;
    oos_count: number | null;
  }[];
  trend_series: {
    period: string;
    count: number;
    unique_entities: number | null;
    pass_rate_pct: number | null;
    fail_rate_pct: number | null;
    avg_value: number | null;
    sum_value: number | null;
    is_anomaly: boolean;
  }[];
  cohort_matrix: {
    cohort: string;
    total_count: number;
    share_pct: number;
    unique_entities: number | null;
    pass_rate_pct: number | null;
    fail_rate_pct: number | null;
    passed_count: number | null;
    failed_count: number | null;
    avg_value: number | null;
    median_value: number | null;
    std_value: number | null;
    min_value: number | null;
    max_value: number | null;
    oos_count: number | null;
    oos_pct: number | null;
    growth_pct: number | null;
  }[];
  survival_matrix: {
    cohorts: string[];
    cohort_sizes: number[];
    periods: number[];
    matrix: (number | null)[][];
    counts_matrix: (number | null)[][];
    avg_retention_curve: { period: number; avg_retention_pct: number | null }[];
    avg_period_1_retention: number | null;
  } | null;
  distribution_donut: {
    mode: string;
    center_value: string;
    center_label: string;
    slices: { label: string; count: number; color: string }[];
  };
  capability: {
    value_col: string;
    histogram: { counts: number[]; edges: number[] };
    lsl: number | null;
    usl: number | null;
    cp: number | null;
    cpk: number | null;
    rating: string;
    mean: number;
    median: number;
    std: number;
    skew: number;
  } | null;
  top_contributors: {
    dimension: string;
    label: string;
    value_key: string;
    count: number;
    metric_label: string;
    score: number;
    deviation_pct?: number;
    is_cohort: boolean;
  }[];
  statistics: {
    chi2_p_value: number | null;
    anova_p_value: number | null;
  };
  insights: { severity: 'info' | 'warning' | 'alert' | 'success'; text: string }[];
  drilldown: {
    cohort: string;
    summary: Record<string, any> | null;
    trend: { period: string; count: number; pass_rate_pct: number | null; avg_value: number | null }[];
    records: Record<string, any>[];
    columns: string[];
  } | null;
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

export interface TrendSchemaInspect {
  all_columns: string[];
  candidates: {
    date: string[];
    numeric: string[];
    category: string[];
    entity: string[];
    status: string[];
  };
  metric_options: { id: string; label: string; kind: 'rate' | 'numeric' | 'count' }[];
  recommended: {
    date_col: string;
    metric: string;
    category_col: string;
    secondary_col: string;
    entity_col: string;
    status_col: string;
    positive_value: string;
    unit_col: string;
  };
  status_values: Record<string, string[]>;
  filter_facets: Record<string, string[]>;
  date_bounds: { min: string; max: string; span_days: number } | null;
}

export interface DynamicTrendResult {
  config: {
    date_col: string;
    metric: string;
    primary_label: string;
    secondary_label: string | null;
    is_rate_metric: boolean;
    granularity: string;
    algorithm: string;
    sensitivity_pct: number;
    threshold_used: number;
    category_col: string | null;
    secondary_col: string | null;
    has_status: boolean;
  };
  data_quality: {
    raw_rows: number;
    filtered_rows: number;
    invalid_dates_coerced: number;
    invalid_values_coerced: number;
    duplicates_removed: number;
    data_health_pct: number;
    data_health_label: string;
    unit_warning: string | null;
  };
  kpis: {
    total_observations: number;
    periods_evaluated: number;
    anomalies_detected: number;
    anomaly_rate_pct: number;
    anomaly_rate_delta: number;
    trend_direction: 'Increasing' | 'Decreasing' | 'Seasonal' | 'Stable';
    growth_pct: number;
    latest_delta: number;
    r_squared: number;
    seasonal_strength: number;
    data_health_pct: number;
    data_health_label: string;
  };
  series: {
    dates: string[];
    periods: string[];
    values: number[];
    secondary_values: number[] | null;
    counts: number[];
    rolling_mean: number[];
    trend_line: number[];
    lower_band: number[];
    upper_band: number[];
    is_anomaly: boolean[];
  };
  decomposition: {
    mode: string;
    available: boolean;
    period_used?: number;
    fallback_note?: string | null;
    observed: number[];
    trend: number[];
    seasonal: number[];
    residual: number[];
    seasonal_strength: number;
  };
  anomalies: {
    index: number;
    date: string;
    period: string;
    metric: string;
    value: number;
    expected: number;
    expected_low: number;
    expected_high: number;
    expected_range: string;
    score: number;
    direction: string;
    deviation_pct: number;
    severity: 'Critical' | 'High' | 'Medium' | 'Low';
  }[];
  severity_distribution: { severity: string; count: number; pct: number }[];
  category_analysis: {
    category: string;
    count: number;
    pass_rate_pct: number | null;
    fail_rate_pct: number | null;
    avg_value: number | null;
    sum_value: number | null;
  }[];
  insights: string[];
  recommended_actions: string[];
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

export interface SegmentRelationshipSchemaInspect {
  all_columns: string[];
  candidates: {
    segment: string[];
    numeric: string[];
    date: string[];
    entity: string[];
    status: string[];
  };
  recommended: {
    segment_col: string;
    secondary_col: string;
    metric_col: string;
    date_col: string;
    entity_col: string;
    status_col: string;
    positive_value: string;
    unit_col: string;
    x_col: string;
    y_col: string;
  };
  status_values: Record<string, string[]>;
  filter_facets: Record<string, string[]>;
  date_bounds: { min: string; max: string; span_days: number } | null;
}

export interface UnifiedSegmentRelationshipResult {
  config: {
    segment_col: string;
    secondary_col: string | null;
    metric_col: string | null;
    date_col: string | null;
    status_col: string | null;
    positive_value: string | null;
    resolved_mode: string;
    mode_label: string;
    is_pct: boolean;
    has_status: boolean;
    corr_method: string;
    granularity: string;
  };
  data_quality: {
    raw_rows: number;
    filtered_rows: number;
    invalid_dates_coerced: number;
    invalid_values_coerced: number;
    duplicates_removed: number;
    data_health_pct: number;
    data_health_label: string;
    unit_warning: string | null;
  };
  kpis: {
    total_segments: number;
    total_records: number;
    best_segment: string;
    best_segment_value: number;
    worst_segment: string;
    worst_segment_value: number;
    strongest_correlation: number | null;
    strongest_pair_label: string | null;
    data_health_pct: number;
    data_health_label: string;
  };
  segment_comparison: {
    segment: string;
    count: number;
    share_pct: number;
    unique_entities: number | null;
    pass_rate_pct: number | null;
    fail_rate_pct: number | null;
    passed_count: number | null;
    failed_count: number | null;
    avg_value: number | null;
    sum_value: number | null;
    median_value: number | null;
    std_value: number | null;
    ci95_half: number | null;
    value_share_pct: number | null;
    growth_pct: number | null;
    primary_score: number;
  }[];
  top_segments: any[];
  bottom_segments: any[];
  distributions: Record<string, number[]>;
  cross_tab: { rows: string[]; cols: string[]; values: number[][] } | null;
  relationships: {
    available: boolean;
    method: string;
    columns: string[];
    correlation_matrix: number[][];
    top_pairs: {
      var_a: string;
      var_b: string;
      correlation: number;
      abs_correlation: number;
      p_value: number | null;
      is_trivial?: boolean;
    }[];
    scatter: {
      x_col: string;
      y_col: string;
      note: string | null;
      x: number[];
      y: number[];
      segment: string[];
      regression: {
        x_line: number[];
        y_line: number[];
        slope: number;
        intercept: number;
        r_squared: number;
        r: number;
        p_value: number;
      };
    } | null;
    drivers: {
      feature: string;
      rf_importance: number;
      mutual_info_pct: number;
      linear_beta: number;
      correlation: number;
    }[];
  };
  segment_trends: {
    periods: string[];
    series: { segment: string; values: (number | null)[] }[];
  } | null;
  distribution_donut: {
    center_value: string;
    center_label: string;
    slices: { segment: string; count: number; share_pct: number; color: string }[];
  };
  statistics: {
    chi2_p_value: number | null;
    anova_p_value: number | null;
    kruskal_p_value: number | null;
  };
  insights: string[];
  recommended_actions: string[];
  drilldown: {
    segment: string;
    summary: Record<string, any> | null;
    records: Record<string, any>[];
    columns: string[];
  } | null;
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

export interface AssistantKPI {
  label: string;
  value: number | string;
  formatted: string;
  delta_pct?: number | null;
  delta_label?: string | null;
}

export interface AssistantResponse {
  mode: string;
  answer: string;
  kpi?: AssistantKPI | null;
  chart: any;
  table: Record<string, any>[] | null;
  suggestions: string[];
  llm_enhanced?: boolean;
  llm_provider?: string;
  llm_model?: string;
  llm_error?: boolean;
  llm_warning?: string;
}
