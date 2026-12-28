from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest, RandomForestRegressor, RandomForestClassifier
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from backend.config import settings
from backend.state import sanitize_for_json


def _ensure_datetime(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce", format="mixed")


def compute_cohort_evaluation(
    df: pd.DataFrame,
    entity_col: str,
    date_col: str,
    value_col: Optional[str] = None,
    period: str = "M",
    metric: str = "retention",
) -> Dict[str, Any]:
    """Compute industry-standard cohort retention, LTV, and active count matrices."""
    if entity_col not in df.columns or date_col not in df.columns:
        raise ValueError("Selected entity or date column does not exist in dataset.")

    cols = [entity_col, date_col] + ([value_col] if value_col and value_col in df.columns else [])
    work = df[cols].copy()
    work[date_col] = _ensure_datetime(work[date_col])
    work = work.dropna(subset=[entity_col, date_col])
    if work.empty:
        raise ValueError("No valid rows after parsing dates and entity IDs.")

    period_code = {"D": "D", "W": "W", "M": "M", "Q": "Q"}.get(period.upper(), "M")
    work["event_period"] = work[date_col].dt.to_period(period_code)
    work["cohort_period"] = work.groupby(entity_col)["event_period"].transform("min")

    # Period index: integer offset between event_period and cohort_period
    if period_code == "M":
        work["period_index"] = (work["event_period"].dt.year - work["cohort_period"].dt.year) * 12 + (
            work["event_period"].dt.month - work["cohort_period"].dt.month
        )
    elif period_code == "Q":
        work["period_index"] = (work["event_period"].dt.year - work["cohort_period"].dt.year) * 4 + (
            work["event_period"].dt.quarter - work["cohort_period"].dt.quarter
        )
    elif period_code == "W":
        work["period_index"] = ((work["event_period"].dt.start_time - work["cohort_period"].dt.start_time).dt.days // 7)
    else:
        work["period_index"] = (work["event_period"].dt.start_time - work["cohort_period"].dt.start_time).dt.days

    work = work[work["period_index"] >= 0]

    cohort_sizes = work.groupby("cohort_period")[entity_col].nunique().sort_index()
    active_counts = work.groupby(["cohort_period", "period_index"])[entity_col].nunique().unstack(fill_value=0)

    # Cap max columns at 24 periods for readable matrix while keeping summary stats
    all_periods = sorted(active_counts.columns.tolist())[: settings.max_cohort_periods]
    active_counts = active_counts[all_periods]
    retention_pct = active_counts.div(cohort_sizes, axis=0) * 100.0

    # Mask future (unobserved) cells where cohort_period + period_index > max(event_period)
    max_period = work["event_period"].max()
    cohort_labels = [str(c) for c in active_counts.index]

    matrix_values: List[List[Optional[float]]] = []
    count_matrix: List[List[Optional[int]]] = []

    if metric in ("revenue_sum", "cumulative_ltv", "avg_value") and value_col and value_col in work.columns:
        work[value_col] = pd.to_numeric(work[value_col], errors="coerce").fillna(0.0)
        val_table = work.groupby(["cohort_period", "period_index"])[value_col].sum().unstack(fill_value=0.0)
        val_table = val_table.reindex(index=active_counts.index, columns=all_periods, fill_value=0.0)
        if metric == "cumulative_ltv":
            val_table = val_table.cumsum(axis=1).div(cohort_sizes, axis=0)
        elif metric == "avg_value":
            val_table = val_table.div(active_counts.replace(0, np.nan))
        target_df = val_table
    elif metric == "active_count":
        target_df = active_counts.astype(float)
    else:
        target_df = retention_pct

    # Compute exact period distance from each cohort to max_period to mask unobserved future cells
    for idx_row, coh in enumerate(active_counts.index):
        if period_code == "M":
            max_obs = (max_period.year - coh.year) * 12 + (max_period.month - coh.month)
        elif period_code == "Q":
            max_obs = (max_period.year - coh.year) * 4 + (max_period.quarter - coh.quarter)
        elif period_code == "W":
            max_obs = (max_period.start_time - coh.start_time).days // 7
        else:
            max_obs = (max_period.start_time - coh.start_time).days

        row_vals: List[Optional[float]] = []
        row_cnts: List[Optional[int]] = []
        for p_idx in all_periods:
            if p_idx > max_obs:
                row_vals.append(None)
                row_cnts.append(None)
            else:
                v = target_df.iloc[idx_row][p_idx]
                row_vals.append(None if pd.isna(v) else round(float(v), 2))
                row_cnts.append(int(active_counts.iloc[idx_row][p_idx]))
        matrix_values.append(row_vals)
        count_matrix.append(row_cnts)

    # Average retention curve across observed cohorts
    avg_curve = []
    for col_i, p_idx in enumerate(all_periods):
        col_vals = [
            (retention_pct.iloc[r_i][p_idx])
            for r_i in range(len(cohort_labels))
            if matrix_values[r_i][col_i] is not None
        ]
        avg_val = float(np.mean(col_vals)) if col_vals else None
        avg_curve.append({"period": int(p_idx), "avg_retention_pct": round(avg_val, 2) if avg_val is not None else None})

    p1_vals = [(cohort_labels[r_i], matrix_values[r_i][1]) for r_i in range(len(cohort_labels)) if len(all_periods) > 1 and matrix_values[r_i][1] is not None]
    best_cohort = max(p1_vals, key=lambda x: x[1]) if p1_vals else None
    worst_cohort = min(p1_vals, key=lambda x: x[1]) if p1_vals else None

    insights = [
        f"Evaluated {len(cohort_labels)} cohorts ({int(cohort_sizes.sum())} total unique {entity_col}) at '{period_code}' granularity.",
    ]
    if len(avg_curve) > 1 and avg_curve[1]["avg_retention_pct"] is not None:
        insights.append(f"Average Period-1 retention across cohorts is {avg_curve[1]['avg_retention_pct']:.1f}%.")
    if len(avg_curve) > 3 and avg_curve[3]["avg_retention_pct"] is not None:
        insights.append(f"By Period-3, average retention stabilizes at {avg_curve[3]['avg_retention_pct']:.1f}%.")
    if best_cohort and worst_cohort:
        insights.append(f"Top Period-1 performer: {best_cohort[0]} ({best_cohort[1]}); lowest: {worst_cohort[0]} ({worst_cohort[1]}).")

    return sanitize_for_json({
        "cohorts": cohort_labels,
        "cohort_sizes": [int(cohort_sizes.loc[c]) for c in active_counts.index],
        "periods": [int(p) for p in all_periods],
        "metric": metric,
        "matrix": matrix_values,
        "counts_matrix": count_matrix,
        "avg_retention_curve": avg_curve,
        "summary": {
            "total_entities": int(work[entity_col].nunique()),
            "num_cohorts": len(cohort_labels),
            "avg_period_1_retention": avg_curve[1]["avg_retention_pct"] if len(avg_curve) > 1 else None,
            "best_cohort": best_cohort[0] if best_cohort else None,
            "worst_cohort": worst_cohort[0] if worst_cohort else None,
        },
        "insights": insights,
    })


def compute_trends_and_anomalies(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    granularity: str = "D",
    agg: str = "sum",
    method: str = "zscore",
    sensitivity: float = 2.5,
    rolling_window: int = 7,
) -> Dict[str, Any]:
    """Aggregate time series, compute rolling trend, slope, growth, and multi-method anomaly detection."""
    if date_col not in df.columns or target_col not in df.columns:
        raise ValueError("Selected date or target column not found in dataset.")

    work = df[[date_col, target_col]].copy()
    work[date_col] = _ensure_datetime(work[date_col])
    work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna(subset=[date_col, target_col]).sort_values(date_col)
    if len(work) < 5:
        raise ValueError("At least 5 valid timestamped points are required for trend & anomaly analysis.")

    freq_map = {"D": "D", "W": "W-MON", "M": "MS", "H": "h"}
    freq = freq_map.get(granularity.upper(), "D")
    agg_func = agg if agg in ("sum", "mean", "median", "count", "max", "min") else "sum"

    ts = work.set_index(date_col)[target_col].resample(freq).agg(agg_func).dropna()
    if len(ts) < 4:
        ts = work.groupby(date_col)[target_col].agg(agg_func).sort_index()

    values = ts.values.astype(float)
    dates = [idx.isoformat() for idx in ts.index]
    n = len(values)
    win = max(3, min(rolling_window, max(3, n // 3)))

    s = pd.Series(values)
    rolling_mean = s.rolling(window=win, min_periods=1, center=False).mean()
    rolling_std = s.rolling(window=win, min_periods=2, center=False).std().bfill().fillna(float(np.std(values) or 1.0))

    # Linear trend
    x = np.arange(n, dtype=float)
    slope, intercept, r_val, p_val, _ = stats.linregress(x, values)
    trend_line = slope * x + intercept

    # Anomaly scoring
    residuals = values - rolling_mean.values
    std_safe = np.where(rolling_std.values < 1e-9, float(np.std(values) or 1.0), rolling_std.values)

    if method == "iqr_mad":
        med = np.median(residuals)
        mad = np.median(np.abs(residuals - med)) * 1.4826
        mad = mad if mad > 1e-9 else float(np.std(residuals) or 1.0)
        scores = np.abs(residuals - med) / mad
        is_anomaly = scores > sensitivity
        upper_band = rolling_mean.values + sensitivity * mad
        lower_band = rolling_mean.values - sensitivity * mad
    elif method == "isolation_forest":
        # Multivariate engineered features on the series
        diff1 = np.gradient(values)
        feats = np.column_stack([values, residuals, diff1, rolling_std.values])
        feats_scaled = StandardScaler().fit_transform(feats)
        contamination = float(np.clip(0.02 + (4.0 - min(sensitivity, 3.8)) * 0.03, 0.01, 0.2))
        iso = IsolationForest(contamination=contamination, random_state=42, n_estimators=150)
        preds = iso.fit_predict(feats_scaled)
        raw_scores = -iso.decision_function(feats_scaled)
        scores = (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-9) * 5.0
        is_anomaly = preds == -1
        upper_band = rolling_mean.values + 2.5 * std_safe
        lower_band = rolling_mean.values - 2.5 * std_safe
    else:
        # Robust rolling Z-score
        scores = np.abs(residuals) / std_safe
        is_anomaly = scores > sensitivity
        upper_band = rolling_mean.values + sensitivity * std_safe
        lower_band = rolling_mean.values - sensitivity * std_safe

    anomalies = []
    for i in range(n):
        if bool(is_anomaly[i]):
            direction = "Spike" if values[i] >= rolling_mean.values[i] else "Drop"
            pct_dev = ((values[i] - rolling_mean.values[i]) / (abs(rolling_mean.values[i]) + 1e-9)) * 100.0
            anomalies.append({
                "index": i,
                "date": dates[i],
                "value": float(values[i]),
                "expected": float(rolling_mean.values[i]),
                "score": float(scores[i]),
                "direction": direction,
                "deviation_pct": round(float(pct_dev), 1),
            })

    anomalies.sort(key=lambda a: a["score"], reverse=True)

    # Period-over-period growth (comparing second half vs first half & latest vs previous)
    half = max(1, n // 2)
    first_half_mean = float(np.mean(values[:half]))
    second_half_mean = float(np.mean(values[half:]))
    half_growth_pct = ((second_half_mean - first_half_mean) / (abs(first_half_mean) + 1e-9)) * 100.0
    latest_change_pct = ((values[-1] - values[-2]) / (abs(values[-2]) + 1e-9)) * 100.0 if n >= 2 else 0.0

    direction_label = "Upward" if slope > 0 and p_val < 0.1 else ("Downward" if slope < 0 and p_val < 0.1 else "Sideways / Stable")
    insights = [
        f"Overall trend is {direction_label} (slope {slope:+.3f}/period, R² = {r_val**2:.2f}, half-over-half change {half_growth_pct:+.1f}%).",
        f"Detected {len(anomalies)} anomalies ({round(len(anomalies)/n*100, 1)}% of {n} periods) using '{method}' detector.",
    ]
    if anomalies:
        top = anomalies[0]
        insights.append(f"Strongest anomaly on {top['date'][:10]}: {top['direction']} to {top['value']:,.2f} ({top['deviation_pct']:+.1f}% vs expected {top['expected']:,.2f}).")

    return sanitize_for_json({
        "dates": dates,
        "values": values.tolist(),
        "rolling_mean": rolling_mean.values.tolist(),
        "trend_line": trend_line.tolist(),
        "upper_band": upper_band.tolist(),
        "lower_band": lower_band.tolist(),
        "anomalies": anomalies,
        "summary": {
            "points": n,
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "slope": float(slope),
            "r_squared": float(r_val ** 2),
            "p_value": float(p_val),
            "trend_direction": direction_label,
            "half_growth_pct": round(half_growth_pct, 2),
            "latest_change_pct": round(latest_change_pct, 2),
            "anomaly_count": len(anomalies),
        },
        "insights": insights,
    })


def compute_segment_comparison(
    df: pd.DataFrame,
    segment_col: str,
    metric_cols: List[str],
    agg: str = "mean",
    secondary_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare segments across multiple KPIs with Pareto analysis, distributions, and ANOVA/Kruskal significance."""
    if segment_col not in df.columns:
        raise ValueError(f"Segment column '{segment_col}' not found.")
    valid_metrics = [m for m in metric_cols if m in df.columns and pd.api.types.is_numeric_dtype(df[m])]
    if not valid_metrics:
        raise ValueError("Select at least one numeric metric column for segment comparison.")

    work = df.copy()
    work[segment_col] = work[segment_col].fillna("Missing").astype(str)
    # Limit to top 15 segments by count so charts remain crisp
    top_segs = work[segment_col].value_counts().head(settings.max_segment_categories).index.tolist()
    work = work[work[segment_col].isin(top_segs)]

    primary_metric = valid_metrics[0]
    agg_fn = agg if agg in ("mean", "sum", "median", "count", "max", "min") else "mean"

    # Build segment summary table
    grouped = work.groupby(segment_col)
    summary_rows = []
    total_primary_sum = float(work[primary_metric].sum()) or 1.0

    for seg in top_segs:
        sub = work[work[segment_col] == seg]
        row: Dict[str, Any] = {
            "segment": seg,
            "count": int(len(sub)),
            "row_share_pct": round(len(sub) / len(work) * 100.0, 2),
        }
        for m in valid_metrics:
            vals = pd.to_numeric(sub[m], errors="coerce").dropna()
            row[f"{m}_sum"] = float(vals.sum()) if len(vals) else 0.0
            row[f"{m}_mean"] = float(vals.mean()) if len(vals) else 0.0
            row[f"{m}_median"] = float(vals.median()) if len(vals) else 0.0
            row[f"{m}_std"] = float(vals.std()) if len(vals) > 1 else 0.0
            row[m] = float(getattr(vals, agg_fn)()) if len(vals) else 0.0
        row["primary_share_pct"] = round(row[f"{primary_metric}_sum"] / total_primary_sum * 100.0, 2)
        summary_rows.append(row)

    summary_rows.sort(key=lambda r: r[primary_metric], reverse=True)

    # Pareto cumulative share sorted by sum of primary metric
    pareto_sorted = sorted(summary_rows, key=lambda r: r[f"{primary_metric}_sum"], reverse=True)
    cum = 0.0
    pareto = []
    for r in pareto_sorted:
        cum += r["primary_share_pct"]
        pareto.append({
            "segment": r["segment"],
            "value": r[f"{primary_metric}_sum"],
            "share_pct": r["primary_share_pct"],
            "cumulative_pct": round(min(cum, 100.0), 2),
        })

    # Statistical significance tests for primary metric across segments
    groups_data = [
        pd.to_numeric(work[work[segment_col] == seg][primary_metric], errors="coerce").dropna().values
        for seg in top_segs
    ]
    groups_data = [g for g in groups_data if len(g) >= 2]
    anova_p = None
    kruskal_p = None
    if len(groups_data) >= 2:
        try:
            _, p1 = stats.f_oneway(*groups_data)
            anova_p = float(p1)
        except Exception:
            pass
        try:
            _, p2 = stats.kruskal(*groups_data)
            kruskal_p = float(p2)
        except Exception:
            pass

    # Sampled distributions for Box/Violin plot (cap at 300 points per segment for fast JSON)
    distributions = {}
    for seg in top_segs[:10]:
        vals = pd.to_numeric(work[work[segment_col] == seg][primary_metric], errors="coerce").dropna()
        if len(vals) > settings.max_boxplot_points:
            vals = vals.sample(settings.max_boxplot_points, random_state=42)
        distributions[seg] = vals.tolist()

    # Optional secondary breakdown heatmap / grouped bars
    cross_tab = None
    if secondary_col and secondary_col in df.columns and secondary_col != segment_col:
        work[secondary_col] = work[secondary_col].fillna("Missing").astype(str)
        top_sec = work[secondary_col].value_counts().head(10).index.tolist()
        sub_ct = work[work[secondary_col].isin(top_sec)]
        piv = sub_ct.pivot_table(index=segment_col, columns=secondary_col, values=primary_metric, aggfunc=agg_fn, fill_value=0)
        cross_tab = {
            "rows": [str(r) for r in piv.index.tolist()],
            "cols": [str(c) for c in piv.columns.tolist()],
            "values": piv.values.tolist(),
        }

    # Normalized 0-100 radar comparison across metrics
    radar = []
    if len(valid_metrics) >= 2:
        for m in valid_metrics:
            col_vals = [r[m] for r in summary_rows]
            mn, mx = min(col_vals), max(col_vals)
            span = (mx - mn) if (mx - mn) > 1e-9 else 1.0
            for r in summary_rows:
                r.setdefault("normalized", {})[m] = round((r[m] - mn) / span * 100.0, 1)
        radar = [{"segment": r["segment"], "scores": r["normalized"]} for r in summary_rows[:6]]

    best_seg = summary_rows[0]
    worst_seg = summary_rows[-1]
    sig_text = (
        f"Statistically significant difference across segments (ANOVA p = {anova_p:.4g})."
        if anova_p is not None and anova_p < 0.05
        else "Segment differences are not statistically significant at α = 0.05."
        if anova_p is not None
        else ""
    )
    insights = [
        f"Top segment on {primary_metric} ({agg_fn}): '{best_seg['segment']}' ({best_seg[primary_metric]:,.2f}, {best_seg['primary_share_pct']}% of total).",
        f"Lowest segment: '{worst_seg['segment']}' ({worst_seg[primary_metric]:,.2f}).",
    ]
    if sig_text:
        insights.append(sig_text)

    return sanitize_for_json({
        "segment_col": segment_col,
        "primary_metric": primary_metric,
        "metrics": valid_metrics,
        "agg": agg_fn,
        "summary_rows": summary_rows,
        "pareto": pareto,
        "distributions": distributions,
        "cross_tab": cross_tab,
        "radar": radar,
        "tests": {
            "anova_p_value": anova_p,
            "kruskal_p_value": kruskal_p,
            "is_significant": bool(anova_p is not None and anova_p < 0.05),
        },
        "insights": insights,
    })


def compute_relationship_performance(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    method: str = "pearson",
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    color_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute correlation matrix, pairwise OLS scatter regression, and ML feature driver importance."""
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric_cols) < 2:
        raise ValueError("At least 2 numeric columns are required for relationship performance analysis.")

    corr_method = method if method in ("pearson", "spearman", "kendall") else "pearson"
    num_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    corr_matrix = num_df.corr(method=corr_method).fillna(0.0)

    # Top correlated pairs
    pairs = []
    for i in range(len(numeric_cols)):
        for j in range(i + 1, len(numeric_cols)):
            c1, c2 = numeric_cols[i], numeric_cols[j]
            r_val = float(corr_matrix.loc[c1, c2])
            valid = num_df[[c1, c2]].dropna()
            p_val = None
            if len(valid) >= 3:
                try:
                    if corr_method == "spearman":
                        _, p_val = stats.spearmanr(valid[c1], valid[c2])
                    elif corr_method == "kendall":
                        _, p_val = stats.kendalltau(valid[c1], valid[c2])
                    else:
                        _, p_val = stats.pearsonr(valid[c1], valid[c2])
                except Exception:
                    p_val = None
            pairs.append({
                "var_a": c1,
                "var_b": c2,
                "correlation": round(r_val, 4),
                "abs_correlation": round(abs(r_val), 4),
                "p_value": float(p_val) if p_val is not None else None,
            })
    pairs.sort(key=lambda p: p["abs_correlation"], reverse=True)

    # Scatter + OLS regression line for selected pair (or top correlated pair)
    sx = x_col if (x_col in numeric_cols) else (pairs[0]["var_a"] if pairs else numeric_cols[0])
    sy = y_col if (y_col in numeric_cols and y_col != sx) else (target_col if (target_col in numeric_cols and target_col != sx) else (pairs[0]["var_b"] if pairs else numeric_cols[1]))

    scatter_cols = [sx, sy] + ([color_col] if color_col and color_col in df.columns and color_col not in (sx, sy) else [])
    sc_df = df[scatter_cols].dropna(subset=[sx, sy]).copy()
    if len(sc_df) > settings.max_scatter_points:
        sc_df = sc_df.sample(settings.max_scatter_points, random_state=42)

    x_vals = pd.to_numeric(sc_df[sx], errors="coerce").values
    y_vals = pd.to_numeric(sc_df[sy], errors="coerce").values
    slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
    x_line = np.linspace(float(np.min(x_vals)), float(np.max(x_vals)), 50)
    y_line = slope * x_line + intercept

    scatter_payload = {
        "x_col": sx,
        "y_col": sy,
        "color_col": color_col if (color_col and color_col in sc_df.columns) else None,
        "x": x_vals.tolist(),
        "y": y_vals.tolist(),
        "color": sc_df[color_col].astype(str).tolist() if (color_col and color_col in sc_df.columns) else None,
        "regression": {
            "x_line": x_line.tolist(),
            "y_line": y_line.tolist(),
            "slope": float(slope),
            "intercept": float(intercept),
            "r_squared": float(r_val ** 2),
            "correlation": float(r_val),
            "p_value": float(p_val),
        },
    }

    # Feature Driver Analysis for selected target_col
    chosen_target = target_col if (target_col and target_col in df.columns) else numeric_cols[-1]
    drivers = []
    if chosen_target in df.columns:
        feat_cols = [c for c in numeric_cols if c != chosen_target]
        if feat_cols:
            drv_df = df[feat_cols + [chosen_target]].dropna()
            if len(drv_df) > settings.max_driver_sample:
                drv_df = drv_df.sample(settings.max_driver_sample, random_state=42)
            if len(drv_df) >= 15:
                X = drv_df[feat_cols].values.astype(float)
                y = drv_df[chosen_target].values
                is_clf = not pd.api.types.is_numeric_dtype(df[chosen_target]) or df[chosen_target].nunique() <= 10
                if is_clf and pd.api.types.is_integer_dtype(drv_df[chosen_target]):
                    mi = mutual_info_classif(X, y.astype(int), random_state=42)
                    rf = RandomForestClassifier(n_estimators=80, max_depth=8, random_state=42, n_jobs=-1)
                    rf.fit(X, y.astype(int))
                    std_coef = np.zeros(len(feat_cols))
                else:
                    y_num = pd.to_numeric(drv_df[chosen_target], errors="coerce").values.astype(float)
                    mi = mutual_info_regression(X, y_num, random_state=42)
                    rf = RandomForestRegressor(n_estimators=80, max_depth=8, random_state=42, n_jobs=-1)
                    rf.fit(X, y_num)
                    X_sc = StandardScaler().fit_transform(X)
                    y_sc = (y_num - np.mean(y_num)) / (np.std(y_num) + 1e-9)
                    ridge = Ridge(alpha=1.0).fit(X_sc, y_sc)
                    std_coef = ridge.coef_

                rf_imp = rf.feature_importances_
                mi_norm = mi / (np.sum(mi) + 1e-9)
                for idx, f in enumerate(feat_cols):
                    corr_with_t = float(corr_matrix.loc[f, chosen_target]) if chosen_target in corr_matrix.index else 0.0
                    drivers.append({
                        "feature": f,
                        "rf_importance": round(float(rf_imp[idx]) * 100.0, 2),
                        "mutual_info_pct": round(float(mi_norm[idx]) * 100.0, 2),
                        "linear_beta": round(float(std_coef[idx]), 4),
                        "correlation": round(corr_with_t, 4),
                    })
                drivers.sort(key=lambda d: d["rf_importance"], reverse=True)

    insights = []
    if pairs:
        top_p = pairs[0]
        insights.append(f"Strongest linear/rank pair: '{top_p['var_a']}' vs '{top_p['var_b']}' ({corr_method} r = {top_p['correlation']:+.3f}).")
    if drivers:
        insights.append(f"Top nonlinear driver of '{chosen_target}': '{drivers[0]['feature']}' ({drivers[0]['rf_importance']}% Random Forest importance).")
    insights.append(f"Selected scatter fit ({sx} -> {sy}) explains R² = {r_val**2:.3f} of variance.")

    return sanitize_for_json({
        "method": corr_method,
        "columns": numeric_cols,
        "correlation_matrix": corr_matrix.values.tolist(),
        "top_pairs": pairs[:12],
        "scatter": scatter_payload,
        "target_col": chosen_target,
        "drivers": drivers,
        "insights": insights,
    })
