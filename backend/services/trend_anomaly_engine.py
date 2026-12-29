from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from backend.config import settings
from backend.services.cohort_engine import POSITIVE_TOKENS, _detect_status_column, _detect_unit_column, _to_dt
from backend.state import sanitize_for_json


def inspect_trend_schema(df: pd.DataFrame, profile: Dict[str, Any]) -> Dict[str, Any]:
    """
    Dynamically inspect any dataset (CSV, Excel, SQL) and propose smart defaults
    for Trend & Anomaly Analysis without hardcoding column names.
    """
    roles = profile["roles"]
    all_cols = [str(c) for c in df.columns]
    dt_cols = roles["datetime"]
    num_cols = roles["numeric"]
    cat_cols = roles["categorical"]
    bool_cols = roles["boolean"]
    id_cols = roles["id"]

    status_col, pos_val, status_vals = _detect_status_column(df)
    unit_col = _detect_unit_column(df)

    # Smart default metric: prefer Pass Rate if clear status column exists, else primary numeric KPI
    metric_options: List[Dict[str, str]] = []
    if status_col:
        metric_options.append({"id": "__pass_rate__", "label": f"Pass / Success Rate % ({status_col})", "kind": "rate"})
        metric_options.append({"id": "__fail_rate__", "label": f"Failure Rate % ({status_col})", "kind": "rate"})

    for c in num_cols:
        if c != status_col:
            metric_options.append({"id": c, "label": c, "kind": "numeric"})

    metric_options.append({"id": "__record_count__", "label": "Observation Count", "kind": "count"})

    # Default metric choice
    rec_target = profile["recommended"].get("target_col")
    if status_col and any(k in status_col.lower() for k in ["result", "status", "pass", "quality", "outcome"]):
        default_metric = "__pass_rate__"
    elif rec_target and rec_target in num_cols:
        default_metric = rec_target
    elif num_cols:
        default_metric = num_cols[0]
    else:
        default_metric = "__record_count__"

    # Category column candidates (exclude date & status)
    cat_candidates = [
        c for c in (cat_cols + bool_cols)
        if c != status_col and 2 <= int(df[c].nunique(dropna=True)) <= 40
    ]
    preferred_cat = None
    for c in cat_candidates:
        cl = c.lower()
        if any(k in cl for k in ["station", "line", "region", "segment", "category", "channel", "plan", "type", "location", "tester"]):
            preferred_cat = c
            break
    if not preferred_cat and cat_candidates:
        preferred_cat = cat_candidates[0]

    # Secondary contributor column (e.g., part_number, product, sku, customer)
    secondary_col = next((c for c in cat_candidates if c != preferred_cat), None)

    # Filter facets
    filter_facets: Dict[str, List[str]] = {}
    facet_cols = list(dict.fromkeys(cat_candidates + ([unit_col] if unit_col else [])))[:6]
    for col in facet_cols:
        vals = df[col].dropna().astype(str).value_counts().head(40).index.tolist()
        if vals:
            filter_facets[col] = vals

    date_bounds = None
    if dt_cols:
        dt_s = _to_dt(df[dt_cols[0]]).dropna()
        if len(dt_s):
            date_bounds = {
                "min": dt_s.min().strftime("%Y-%m-%d"),
                "max": dt_s.max().strftime("%Y-%m-%d"),
                "span_days": int((dt_s.max() - dt_s.min()).days),
            }

    return sanitize_for_json({
        "all_columns": all_cols,
        "candidates": {
            "date": dt_cols,
            "numeric": num_cols,
            "category": cat_candidates,
            "entity": id_cols[:15],
            "status": [c for c in all_cols if 2 <= int(df[c].nunique(dropna=True)) <= 10 and c not in dt_cols],
        },
        "metric_options": metric_options,
        "recommended": {
            "date_col": dt_cols[0] if dt_cols else "",
            "metric": default_metric,
            "category_col": preferred_cat or "",
            "secondary_col": secondary_col or "",
            "entity_col": id_cols[0] if id_cols else "",
            "status_col": status_col or "",
            "positive_value": pos_val or "",
            "unit_col": unit_col or "",
        },
        "status_values": {
            col: [str(v) for v in df[col].dropna().value_counts().head(10).index.tolist()]
            for col in all_cols
            if 2 <= int(df[col].nunique(dropna=True)) <= 10 and col not in dt_cols
        },
        "filter_facets": filter_facets,
        "date_bounds": date_bounds,
    })


def _format_bucket_labels(idx: pd.DatetimeIndex, granularity: str) -> List[str]:
    g = granularity.upper()
    if g == "W":
        return [d.strftime("%Y-%m-%d") for d in idx]
    if g == "M":
        return [d.strftime("%Y-%m") for d in idx]
    if g == "Q":
        return [f"{d.year}-Q{((d.month - 1) // 3) + 1}" for d in idx]
    if g == "Y":
        return [d.strftime("%Y") for d in idx]
    return [d.strftime("%Y-%m-%d") for d in idx]


def _decompose_series(values: np.ndarray, mode: str, granularity: str) -> Dict[str, Any]:
    """Compute Additive or Multiplicative trend/seasonal/residual decomposition safely."""
    n = len(values)
    period_map = {"D": 7, "W": 4, "M": 12, "Q": 4, "Y": 2}
    period = period_map.get(granularity.upper(), 7)
    if n < 6:
        return {
            "mode": mode,
            "available": False,
            "observed": values.tolist(),
            "trend": values.tolist(),
            "seasonal": [0.0] * n,
            "residual": [0.0] * n,
            "seasonal_strength": 0.0,
        }

    eff_period = min(period, max(2, n // 2))
    used_mode = mode if mode in ("additive", "multiplicative") else "additive"
    fallback_note = None

    if used_mode == "multiplicative" and np.any(values <= 0):
        used_mode = "additive"
        fallback_note = "Multiplicative decomposition requires strictly positive values; reverted to additive."

    try:
        if n >= eff_period * 2:
            from statsmodels.tsa.seasonal import seasonal_decompose
            res = seasonal_decompose(values, model=used_mode, period=eff_period, extrapolate_trend="freq")
            trend = np.asarray(res.trend, dtype=float)
            seasonal = np.asarray(res.seasonal, dtype=float)
            resid = np.asarray(res.resid, dtype=float)
        else:
            # Short-series centered moving average + periodic average fallback
            s = pd.Series(values)
            trend = s.rolling(window=max(2, min(3, n // 2)), center=True, min_periods=1).mean().values
            detrended = (values / np.where(np.abs(trend) < 1e-9, 1.0, trend)) if used_mode == "multiplicative" else (values - trend)
            seasonal = np.zeros(n, dtype=float)
            for p_i in range(eff_period):
                idxs = np.arange(p_i, n, eff_period)
                seasonal[idxs] = float(np.mean(detrended[idxs]))
            if used_mode == "multiplicative":
                seasonal = seasonal / (float(np.mean(seasonal)) or 1.0)
                resid = values / np.where(np.abs(trend * seasonal) < 1e-9, 1.0, trend * seasonal)
            else:
                seasonal = seasonal - float(np.mean(seasonal))
                resid = values - trend - seasonal
    except Exception:
        trend = pd.Series(values).rolling(window=max(2, n // 4), center=True, min_periods=1).mean().values
        seasonal = np.zeros(n, dtype=float)
        resid = values - trend

    # Seasonal strength per Hyndman & Athanasopoulos: max(0, 1 - Var(resid)/Var(seasonal + resid))
    if used_mode == "multiplicative":
        var_sr = float(np.var(np.log(np.maximum(seasonal, 1e-9)) + np.log(np.maximum(resid, 1e-9))))
        var_r = float(np.var(np.log(np.maximum(resid, 1e-9))))
    else:
        var_sr = float(np.var(seasonal + resid))
        var_r = float(np.var(resid))

    seasonal_strength = round(float(np.clip(1.0 - var_r / var_sr, 0.0, 1.0)), 3) if var_sr > 1e-12 else 0.0

    return {
        "mode": used_mode,
        "available": True,
        "period_used": int(eff_period),
        "fallback_note": fallback_note,
        "observed": np.round(values, 4).tolist(),
        "trend": np.round(trend, 4).tolist(),
        "seasonal": np.round(seasonal, 4).tolist(),
        "residual": np.round(resid, 4).tolist(),
        "seasonal_strength": seasonal_strength,
    }


def evaluate_trend_and_anomalies(
    df: pd.DataFrame,
    date_col: str,
    metric: str,
    granularity: str = "W",
    agg: str = "mean",
    algorithm: str = "isolation_forest",
    sensitivity_pct: float = 95.0,
    rolling_window: int = 5,
    decomposition_mode: str = "additive",
    category_col: Optional[str] = None,
    secondary_col: Optional[str] = None,
    entity_col: Optional[str] = None,
    status_col: Optional[str] = None,
    positive_value: Optional[str] = None,
    unit_col: Optional[str] = None,
    date_preset: str = "all",
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    deduplicate: bool = False,
) -> Dict[str, Any]:
    """
    Universal, explainable Trend & Anomaly Analysis engine supporting:
      - Daily, Weekly, Monthly, Quarterly, Yearly aggregation
      - Rate metrics (Pass/Fail Rate %), Numeric KPIs, or Observation Count
      - 5 detectors: zscore, rolling_stat, iqr, isolation_forest, lof
      - Additive & Multiplicative decomposition + Seasonal/Direction classification
      - Category breakdown, Severity distribution, Insights & Recommended Actions
    """
    if not date_col or date_col not in df.columns:
        raise ValueError("Please map a valid Date / Timestamp column for Trend & Anomaly Analysis.")

    work = df.copy()
    raw_rows = int(len(work))
    filters = filters or {}

    # Clean optional columns
    category_col = category_col if (category_col and category_col in work.columns) else None
    secondary_col = secondary_col if (secondary_col and secondary_col in work.columns) else None
    entity_col = entity_col if (entity_col and entity_col in work.columns) else None
    status_col = status_col if (status_col and status_col in work.columns) else None
    unit_col = unit_col if (unit_col and unit_col in work.columns) else None

    # Parse datetime safely
    parsed_dt = _to_dt(work[date_col])
    invalid_dates = int(parsed_dt.isna().sum() - work[date_col].isna().sum())
    work[date_col] = parsed_dt
    work = work.dropna(subset=[date_col]).sort_values(date_col)
    if len(work) < 4:
        raise ValueError("Insufficient valid timestamped records (need at least 4 rows).")

    # Deduplication option
    duplicates_removed = 0
    if deduplicate:
        before_d = len(work)
        sub_cols = [c for c in [entity_col, date_col, category_col] if c]
        work = work.drop_duplicates(subset=sub_cols or None)
        duplicates_removed = int(before_d - len(work))

    # Apply Date Preset / Range relative to dataset's max date
    max_dt = work[date_col].max()
    if date_preset == "last_30d":
        work = work[work[date_col] >= max_dt - pd.Timedelta(days=30)]
    elif date_preset == "last_90d":
        work = work[work[date_col] >= max_dt - pd.Timedelta(days=90)]
    elif date_preset == "last_180d":
        work = work[work[date_col] >= max_dt - pd.Timedelta(days=180)]
    elif date_preset == "last_365d":
        work = work[work[date_col] >= max_dt - pd.Timedelta(days=365)]

    if date_start:
        ds = pd.to_datetime(date_start, errors="coerce")
        if not pd.isna(ds):
            work = work[work[date_col] >= ds]
    if date_end:
        de = pd.to_datetime(date_end, errors="coerce")
        if not pd.isna(de):
            work = work[work[date_col] <= de + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)]

    # Dimension filters
    dim_filters = filters.get("dimensions") or {}
    for col_f, allowed in dim_filters.items():
        if col_f in work.columns and isinstance(allowed, list) and len(allowed) > 0:
            allowed_s = {str(v) for v in allowed}
            work = work[work[col_f].astype(str).isin(allowed_s)]

    filtered_rows = int(len(work))
    if filtered_rows < 4:
        raise ValueError("Insufficient observations after filtering (need at least 4 records). Relax date or category filters.")

    # Resolve metric mode
    is_rate_metric = metric in ("__pass_rate__", "__fail_rate__")
    is_count_metric = metric == "__record_count__"

    resolved_pos_label = None
    has_status = False
    if status_col and work[status_col].dropna().shape[0] > 0:
        has_status = True
        vals_str = [str(v).strip() for v in work[status_col].dropna().value_counts().index.tolist()]
        resolved_pos_label = (
            str(positive_value)
            if (positive_value and str(positive_value) != "")
            else next((v for v in vals_str if v.lower() in POSITIVE_TOKENS), vals_str[0])
        )
        work["_is_pass"] = np.where(
            work[status_col].isna(),
            np.nan,
            (work[status_col].astype(str).str.strip().str.lower() == resolved_pos_label.strip().lower()).astype(float),
        )

    if is_rate_metric and not has_status:
        raise ValueError("Pass/Fail Rate metric requires mapping a Status / Result column.")

    invalid_values = 0
    unit_warning = None
    distinct_units: List[str] = []
    if unit_col:
        distinct_units = [str(u) for u in work[unit_col].dropna().unique().tolist()]
        if not is_rate_metric and not is_count_metric and len(distinct_units) > 1:
            unit_warning = (
                f"Mixed measurement units detected in '{unit_col}' ({', '.join(distinct_units[:5])}). "
                "Filter to a single unit or test type for physically consistent numeric trend analysis."
            )

    if not is_rate_metric and not is_count_metric:
        if metric not in work.columns:
            raise ValueError(f"Selected metric column '{metric}' not found.")
        parsed_m = pd.to_numeric(work[metric], errors="coerce")
        invalid_values = int(parsed_m.isna().sum() - work[metric].isna().sum())
        work[metric] = parsed_m
        work = work.dropna(subset=[metric])
        if len(work) < 4:
            raise ValueError(f"Insufficient valid numeric values in '{metric}'.")

    # Data Health % calculation (strictly from real missingness, duplicates, and coerced types)
    relevant_cols = [c for c in [date_col, metric if (not is_rate_metric and not is_count_metric) else status_col, category_col] if c]
    total_cells = max(1, len(df) * len(relevant_cols))
    missing_cells = int(df[relevant_cols].isna().sum().sum())
    dup_rate = float(df.duplicated().mean())
    coerce_rate = float((invalid_dates + invalid_values) / max(1, raw_rows))
    data_health_pct = round(
        float(np.clip((1.0 - missing_cells / total_cells) * (1.0 - dup_rate * 0.5) * (1.0 - coerce_rate * 0.5) * 100.0, 0.0, 100.0)),
        1,
    )
    data_health_label = "Good" if data_health_pct >= 90 else ("Fair" if data_health_pct >= 75 else "Needs Review")

    # ==================== RESAMPLE SERIES ====================
    g = granularity.upper()
    freq_map = {"D": "D", "W": "W-MON", "M": "MS", "Q": "QS", "Y": "YS"}
    pd_freq = freq_map.get(g, "W-MON")

    idxed = work.set_index(date_col)
    if is_rate_metric:
        pass_rate_ts = (idxed["_is_pass"].resample(pd_freq).mean() * 100.0).dropna()
        fail_rate_ts = 100.0 - pass_rate_ts
        count_ts = idxed["_is_pass"].resample(pd_freq).count().reindex(pass_rate_ts.index).fillna(0)
        primary_ts = pass_rate_ts if metric == "__pass_rate__" else fail_rate_ts
        secondary_ts = fail_rate_ts if metric == "__pass_rate__" else pass_rate_ts
        primary_label = "Pass Rate (%)" if metric == "__pass_rate__" else "Failure Rate (%)"
        secondary_label = "Failure Rate (%)" if metric == "__pass_rate__" else "Pass Rate (%)"
    elif is_count_metric:
        primary_ts = idxed[date_col if date_col in idxed.columns else work.columns[0]].resample(pd_freq).count().astype(float)
        primary_ts = primary_ts[primary_ts > 0]
        secondary_ts = None
        count_ts = primary_ts
        primary_label = "Observation Count"
        secondary_label = None
    else:
        agg_fn = agg if agg in ("mean", "sum", "median", "max", "min") else "mean"
        primary_ts = idxed[metric].resample(pd_freq).agg(agg_fn).dropna()
        count_ts = idxed[metric].resample(pd_freq).count().reindex(primary_ts.index).fillna(0)
        secondary_ts = None
        primary_label = f"{metric} ({agg_fn})"
        secondary_label = None

    if len(primary_ts) < 4:
        # Fallback to finer granularity if coarse bucket has <4 periods
        primary_ts = work.groupby(date_col)["_is_pass" if is_rate_metric else (metric if not is_count_metric else work.columns[0])].agg(
            "mean" if is_rate_metric else ("count" if is_count_metric else agg)
        ).sort_index()
        if is_rate_metric:
            primary_ts = primary_ts * 100.0 if metric == "__pass_rate__" else (100.0 - primary_ts * 100.0)
            secondary_ts = 100.0 - primary_ts
        if len(primary_ts) < 4:
            raise ValueError(
                f"Only {len(primary_ts)} time periods found at '{g}' granularity (minimum 4 required). Switch to Daily or Weekly granularity."
            )

    dates_iso = [d.isoformat() for d in primary_ts.index]
    period_labels = _format_bucket_labels(primary_ts.index, g)
    values = primary_ts.values.astype(float)
    n = len(values)

    # ==================== TREND & DECOMPOSITION ====================
    win = max(2, min(int(rolling_window), max(2, n // 3)))
    s_val = pd.Series(values)
    rolling_mean = s_val.rolling(window=win, min_periods=1).mean().values
    rolling_std = s_val.rolling(window=win, min_periods=2).std().bfill().fillna(float(np.std(values) or 1.0)).values
    std_safe = np.where(rolling_std < 1e-9, float(np.std(values) or 1.0), rolling_std)

    x_idx = np.arange(n, dtype=float)
    slope, intercept, r_val, p_val, _ = stats.linregress(x_idx, values)
    trend_line = slope * x_idx + intercept

    decomp = _decompose_series(values, decomposition_mode, g)
    seasonal_strength = decomp["seasonal_strength"]

    half = max(1, n // 2)
    m1 = float(np.mean(values[:half]))
    m2 = float(np.mean(values[half:]))
    growth_pct = round((m2 - m1) / (abs(m1) + 1e-9) * 100.0, 2) if not is_rate_metric else round(m2 - m1, 2)
    latest_delta = round(values[-1] - values[-2], 2) if n >= 2 else 0.0

    # Classify trend into Increasing / Decreasing / Seasonal / Stable
    norm_slope = abs(slope * n) / (float(np.std(values)) + 1e-9)
    if p_val < 0.15 and slope > 0 and norm_slope >= 0.45:
        trend_direction = "Increasing"
    elif p_val < 0.15 and slope < 0 and norm_slope >= 0.45:
        trend_direction = "Decreasing"
    elif seasonal_strength >= 0.35:
        trend_direction = "Seasonal"
    elif slope > 0 and growth_pct > 2.0:
        trend_direction = "Increasing"
    elif slope < 0 and growth_pct < -2.0:
        trend_direction = "Decreasing"
    else:
        trend_direction = "Stable"

    # ==================== 5 ANOMALY DETECTION ALGORITHMS ====================
    sens = float(np.clip(sensitivity_pct, 50.0, 99.5))
    # Map sensitivity_pct (50%..99%) -> higher sensitivity_pct = tighter detection / higher recall OR confidence?
    # Convention: 95% -> z ~ 1.96..2.0, 99% -> z ~ 1.5 (more sensitive), 80% -> z ~ 2.6, 50% -> z ~ 3.2
    z_thresh = max(1.35, min(3.5, 3.5 - (sens - 50.0) / 24.0))
    contamination = float(np.clip(0.03 + (sens - 50.0) / 49.0 * 0.17, 0.02, 0.22))

    algo = algorithm.lower()
    residuals = values - rolling_mean
    global_mu = float(np.mean(values))
    global_sd = float(np.std(values)) or 1.0

    if algo == "zscore":
        scores = np.abs(values - global_mu) / global_sd
        is_anomaly = scores > z_thresh
        lower_band = np.full(n, global_mu - z_thresh * global_sd)
        upper_band = np.full(n, global_mu + z_thresh * global_sd)
        baseline_arr = np.full(n, global_mu)
    elif algo == "iqr":
        q1, q3 = float(np.percentile(values, 25)), float(np.percentile(values, 75))
        iqr_val = max(q3 - q1, global_sd * 0.5, 1e-6)
        k_mult = max(0.8, 2.2 - (sens - 50.0) / 45.0)
        low_lim, high_lim = q1 - k_mult * iqr_val, q3 + k_mult * iqr_val
        med = float(np.median(values))
        scores = np.maximum(0.0, np.maximum(low_lim - values, values - high_lim)) / iqr_val + np.abs(values - med) / iqr_val
        is_anomaly = (values < low_lim) | (values > high_lim)
        lower_band = np.full(n, low_lim)
        upper_band = np.full(n, high_lim)
        baseline_arr = np.full(n, med)
    elif algo == "isolation_forest":
        diff1 = np.gradient(values)
        feats = np.column_stack([values, residuals, diff1, std_safe])
        feats_sc = StandardScaler().fit_transform(feats)
        iso = IsolationForest(contamination=contamination, random_state=42, n_estimators=150)
        preds = iso.fit_predict(feats_sc)
        raw_s = -iso.decision_function(feats_sc)
        scores = (raw_s - raw_s.min()) / (raw_s.max() - raw_s.min() + 1e-9) * 4.5
        is_anomaly = preds == -1
        lower_band = rolling_mean - z_thresh * std_safe
        upper_band = rolling_mean + z_thresh * std_safe
        baseline_arr = rolling_mean
    elif algo == "lof":
        diff1 = np.gradient(values)
        feats = np.column_stack([values, residuals, diff1, std_safe])
        feats_sc = StandardScaler().fit_transform(feats)
        n_neighbors = max(2, min(15, n - 1, max(3, n // 3)))
        lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
        preds = lof.fit_predict(feats_sc)
        raw_s = -lof.negative_outlier_factor_
        scores = np.clip((raw_s - 1.0) * 2.5, 0.0, 6.0)
        is_anomaly = preds == -1
        lower_band = rolling_mean - z_thresh * std_safe
        upper_band = rolling_mean + z_thresh * std_safe
        baseline_arr = rolling_mean
    else:
        # rolling_stat (Rolling Statistical Control Bands)
        scores = np.abs(residuals) / std_safe
        is_anomaly = scores > z_thresh
        lower_band = rolling_mean - z_thresh * std_safe
        upper_band = rolling_mean + z_thresh * std_safe
        baseline_arr = rolling_mean

    if is_rate_metric:
        lower_band = np.clip(lower_band, 0.0, 100.0)
        upper_band = np.clip(upper_band, 0.0, 100.0)

    # Build detailed anomaly records + Severity categorization
    anomalies: List[Dict[str, Any]] = []
    severity_counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}

    anom_indices = [i for i in range(n) if bool(is_anomaly[i])]
    if anom_indices:
        anom_scores = np.array([scores[i] for i in anom_indices], dtype=float)
        # Also factor in z-magnitude relative to global spread for meaningful severity labels
        for idx_pos, i in enumerate(anom_indices):
            z_mag = abs(values[i] - baseline_arr[i]) / (global_sd if global_sd > 1e-9 else 1.0)
            comb = max(float(scores[i]), float(z_mag))
            if comb >= 3.0 or (len(anom_scores) >= 4 and scores[i] >= np.percentile(anom_scores, 82)):
                sev = "Critical"
            elif comb >= 2.2 or (len(anom_scores) >= 4 and scores[i] >= np.percentile(anom_scores, 55)):
                sev = "High"
            elif comb >= 1.5:
                sev = "Medium"
            else:
                sev = "Low"
            severity_counts[sev] += 1
            direction = "Spike" if values[i] >= baseline_arr[i] else "Drop"
            pct_dev = (values[i] - baseline_arr[i]) / (abs(baseline_arr[i]) + 1e-9) * 100.0
            anomalies.append({
                "index": i,
                "date": dates_iso[i],
                "period": period_labels[i],
                "metric": primary_label,
                "value": round(float(values[i]), 3),
                "expected": round(float(baseline_arr[i]), 3),
                "expected_low": round(float(lower_band[i]), 3),
                "expected_high": round(float(upper_band[i]), 3),
                "expected_range": f"{lower_band[i]:,.1f} – {upper_band[i]:,.1f}",
                "score": round(float(scores[i]), 3),
                "direction": direction,
                "deviation_pct": round(float(pct_dev), 1),
                "severity": sev,
            })

    sev_rank = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    anomalies.sort(key=lambda a: (sev_rank[a["severity"]], -a["score"]))

    anomaly_count = len(anomalies)
    anomaly_rate_pct = round(anomaly_count / n * 100.0, 2)
    # Anomaly rate delta (2nd half vs 1st half)
    half_anom_1 = sum(1 for i in range(half) if bool(is_anomaly[i])) / max(1, half) * 100.0
    half_anom_2 = sum(1 for i in range(half, n) if bool(is_anomaly[i])) / max(1, n - half) * 100.0
    anomaly_rate_delta = round(half_anom_2 - half_anom_1, 1)

    severity_distribution = [
        {"severity": sev, "count": cnt, "pct": round(cnt / anomaly_count * 100.0, 1) if anomaly_count > 0 else 0.0}
        for sev, cnt in severity_counts.items()
    ]

    # ==================== CATEGORY-WISE ANALYSIS ====================
    category_analysis: List[Dict[str, Any]] = []
    if category_col:
        cat_ser = work[category_col].fillna("Missing").astype(str)
        for cat_val in cat_ser.value_counts().head(settings.max_segment_categories).index.tolist():
            sub_c = work[cat_ser == cat_val]
            c_row: Dict[str, Any] = {
                "category": cat_val,
                "count": int(len(sub_c)),
                "pass_rate_pct": None,
                "fail_rate_pct": None,
                "avg_value": None,
                "sum_value": None,
            }
            if has_status:
                vst = sub_c["_is_pass"].dropna()
                if len(vst) > 0:
                    pr = float(vst.mean() * 100.0)
                    c_row["pass_rate_pct"] = round(pr, 2)
                    c_row["fail_rate_pct"] = round(100.0 - pr, 2)
            if not is_rate_metric and not is_count_metric:
                vv = sub_c[metric].dropna()
                if len(vv) > 0:
                    c_row["avg_value"] = round(float(vv.mean()), 3)
                    c_row["sum_value"] = round(float(vv.sum()), 2)
            category_analysis.append(c_row)

    # Secondary slice check (for insights/recommended actions)
    worst_secondary = None
    if secondary_col:
        sec_ser = work[secondary_col].fillna("Missing").astype(str)
        sec_stats = []
        for sv, cnt in sec_ser.value_counts().head(20).items():
            if cnt < max(3, filtered_rows // 30):
                continue
            sub_s = work[sec_ser == sv]
            if has_status and is_rate_metric:
                fr = (1.0 - float(sub_s["_is_pass"].dropna().mean())) * 100.0
                sec_stats.append((sv, fr, cnt))
            elif not is_rate_metric and not is_count_metric:
                mv = float(sub_s[metric].dropna().mean())
                sec_stats.append((sv, abs(mv - global_mu), cnt, mv))
        if sec_stats:
            sec_stats.sort(key=lambda x: x[1], reverse=True)
            worst_secondary = sec_stats[0]

    # ==================== INSIGHTS & RECOMMENDED ACTIONS ====================
    insights: List[str] = []
    actions: List[str] = []

    unit_suffix = "%" if is_rate_metric else ""
    growth_str = f"{growth_pct:+.1f}%" if not is_rate_metric else f"{growth_pct:+.1f} pts"
    insights.append(
        f"{primary_label} exhibits an {trend_direction} trend across {n} {granularity} periods ({growth_str} half-over-half, R² = {r_val**2:.2f})."
    )
    if seasonal_strength >= 0.35:
        insights.append(
            f"Strong cyclical seasonality detected (seasonal strength = {seasonal_strength:.2f} over period {decomp.get('period_used')})."
        )

    if anomalies:
        top_a = anomalies[0]
        insights.append(
            f"{top_a['severity']} anomaly detected at {top_a['period']}: {primary_label} {top_a['direction'].lower()}ed to {top_a['value']:,.2f}{unit_suffix} (expected {top_a['expected_range']})."
        )
        actions.append(
            f"Investigate {top_a['severity'].lower()} anomaly at {top_a['period']} ({primary_label}: {top_a['value']:,.2f}{unit_suffix})."
        )
    else:
        insights.append(
            f"No anomalies detected across {n} periods using '{algo}' at {sens:.0f}% sensitivity."
        )
        actions.append("Continue monitoring; series remains within expected statistical control limits.")

    if category_col and len(category_analysis) >= 2:
        if has_status and is_rate_metric:
            worst_cat = max(category_analysis, key=lambda c: c["fail_rate_pct"] or 0.0)
            best_cat = min(category_analysis, key=lambda c: c["fail_rate_pct"] or 100.0)
            insights.append(
                f"{category_col} '{worst_cat['category']}' has the highest failure rate ({worst_cat['fail_rate_pct']}% vs {best_cat['fail_rate_pct']}% for '{best_cat['category']}')."
            )
            actions.append(f"Review {category_col} '{worst_cat['category']}' for elevated failure rate ({worst_cat['fail_rate_pct']}%).")
        elif not is_rate_metric and not is_count_metric:
            top_cat = max(category_analysis, key=lambda c: c["avg_value"] or -1e18)
            low_cat = min(category_analysis, key=lambda c: c["avg_value"] or 1e18)
            insights.append(
                f"Across {category_col}, '{top_cat['category']}' averages highest {metric} ({top_cat['avg_value']:,.2f}) vs '{low_cat['category']}' ({low_cat['avg_value']:,.2f})."
            )
            actions.append(f"Audit variance between '{top_cat['category']}' and '{low_cat['category']}' across {category_col}.")

    if worst_secondary is not None:
        if has_status and is_rate_metric:
            insights.append(f"{secondary_col} '{worst_secondary[0]}' shows elevated failure rate ({worst_secondary[1]:.1f}% across n={worst_secondary[2]}).")
            actions.append(f"Inspect {secondary_col} '{worst_secondary[0]}' for recurring issues ({worst_secondary[1]:.1f}% failure).")
        else:
            insights.append(f"{secondary_col} '{worst_secondary[0]}' diverges furthest from overall mean ({worst_secondary[3]:,.2f} across n={worst_secondary[2]}).")
            actions.append(f"Investigate outlier behavior in {secondary_col} '{worst_secondary[0]}'.")

    if unit_warning:
        insights.append(unit_warning)

    return sanitize_for_json({
        "config": {
            "date_col": date_col,
            "metric": metric,
            "primary_label": primary_label,
            "secondary_label": secondary_label,
            "is_rate_metric": is_rate_metric,
            "granularity": g,
            "algorithm": algo,
            "sensitivity_pct": sens,
            "threshold_used": round(z_thresh, 3),
            "category_col": category_col,
            "secondary_col": secondary_col,
            "has_status": has_status,
        },
        "data_quality": {
            "raw_rows": raw_rows,
            "filtered_rows": filtered_rows,
            "invalid_dates_coerced": max(0, invalid_dates),
            "invalid_values_coerced": max(0, invalid_values),
            "duplicates_removed": duplicates_removed,
            "data_health_pct": data_health_pct,
            "data_health_label": data_health_label,
            "unit_warning": unit_warning,
        },
        "kpis": {
            "total_observations": filtered_rows,
            "periods_evaluated": n,
            "anomalies_detected": anomaly_count,
            "anomaly_rate_pct": anomaly_rate_pct,
            "anomaly_rate_delta": anomaly_rate_delta,
            "trend_direction": trend_direction,
            "growth_pct": growth_pct,
            "latest_delta": latest_delta,
            "r_squared": round(float(r_val ** 2), 3),
            "seasonal_strength": seasonal_strength,
            "data_health_pct": data_health_pct,
            "data_health_label": data_health_label,
        },
        "series": {
            "dates": dates_iso,
            "periods": period_labels,
            "values": np.round(values, 4).tolist(),
            "secondary_values": np.round(secondary_ts.values.astype(float), 4).tolist() if secondary_ts is not None else None,
            "counts": [int(c) for c in count_ts.values],
            "rolling_mean": np.round(rolling_mean, 4).tolist(),
            "trend_line": np.round(trend_line, 4).tolist(),
            "lower_band": np.round(lower_band, 4).tolist(),
            "upper_band": np.round(upper_band, 4).tolist(),
            "is_anomaly": [bool(x) for x in is_anomaly],
        },
        "decomposition": decomp,
        "anomalies": anomalies,
        "severity_distribution": severity_distribution,
        "category_analysis": category_analysis,
        "insights": insights,
        "recommended_actions": actions,
    })
