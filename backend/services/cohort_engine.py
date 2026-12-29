from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from backend.config import settings
from backend.state import sanitize_for_json

POSITIVE_TOKENS = {
    "pass", "passed", "ok", "good", "success", "succeeded", "true", "yes", "1", "1.0",
    "retained", "active", "valid", "normal", "healthy", "accepted", "approved", "win", "won",
}
NEGATIVE_TOKENS = {
    "fail", "failed", "ng", "bad", "error", "false", "no", "0", "0.0",
    "churn", "churned", "inactive", "invalid", "defect", "defective", "rejected", "lost", "out_of_spec",
}


def _to_dt(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce", format="mixed")


def _detect_status_column(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], List[str]]:
    """Find the best candidate status/result column and its positive outcome token."""
    candidates: List[Tuple[int, str, str, List[str]]] = []

    for col in df.columns:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        nunique = int(s.nunique())
        if nunique < 2 or nunique > 8:
            continue

        col_l = str(col).lower()
        vals_str = [str(v).strip() for v in s.value_counts().index.tolist()]
        vals_low = {v.lower() for v in vals_str}

        name_bonus = 2 if any(k in col_l for k in ["status", "result", "pass", "fail", "outcome", "churn", "retained", "quality", "flag", "state", "ok"]) else 0
        pos_match = next((v for v in vals_str if v.lower() in POSITIVE_TOKENS), None)
        neg_match = next((v for v in vals_str if v.lower() in NEGATIVE_TOKENS), None)

        if pos_match or neg_match or pd.api.types.is_bool_dtype(df[col]):
            score = 10 + name_bonus + (3 if pos_match and neg_match else 0) + (2 if nunique == 2 else 0)
            chosen_pos = pos_match or (vals_str[0] if vals_str else "")
            candidates.append((score, str(col), chosen_pos, vals_str))
        elif name_bonus > 0 and nunique == 2:
            candidates.append((5 + name_bonus, str(col), vals_str[0], vals_str))

    if not candidates:
        return None, None, []

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_col, best_pos, best_vals = candidates[0]
    return best_col, best_pos, best_vals


def _detect_spec_limit_cols(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    lsl_col, usl_col = None, None
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        cl = str(col).lower()
        if lsl_col is None and any(k in cl for k in ["lsl", "lower_spec", "lower_limit", "min_spec", "min_limit"]):
            lsl_col = str(col)
        if usl_col is None and any(k in cl for k in ["usl", "upper_spec", "upper_limit", "max_spec", "max_limit"]):
            usl_col = str(col)
    return lsl_col, usl_col


def _detect_unit_column(df: pd.DataFrame) -> Optional[str]:
    for col in df.columns:
        cl = str(col).lower()
        if any(k in cl for k in ["unit", "uom", "measure_unit", "units"]):
            if df[col].nunique(dropna=True) >= 1:
                return str(col)
    return None


def inspect_cohort_schema(df: pd.DataFrame, profile: Dict[str, Any]) -> Dict[str, Any]:
    """
    Dynamically inspect any uploaded CSV/Excel/SQL dataset and propose safe column mappings
    and available filter facets for the Universal Cohort Evaluation dashboard.
    """
    roles = profile["roles"]
    all_cols = [str(c) for c in df.columns]
    dt_cols = roles["datetime"]
    num_cols = roles["numeric"]
    cat_cols = roles["categorical"]
    bool_cols = roles["boolean"]
    id_cols = roles["id"]

    status_col, default_pos_val, status_values = _detect_status_column(df)
    lsl_col, usl_col = _detect_spec_limit_cols(df)
    unit_col = _detect_unit_column(df)

    # Cohort Group candidates: low-to-medium cardinality categorical/boolean/id columns + optional Time Cohort
    cohort_candidates: List[str] = []
    for col in all_cols:
        if col in dt_cols or col == status_col:
            continue
        nunique = int(df[col].nunique(dropna=True))
        if 2 <= nunique <= 150 and (col in cat_cols or col in bool_cols or col in id_cols or pd.api.types.is_object_dtype(df[col])):
            cohort_candidates.append(col)

    # Pick smart default cohort_col
    preferred_cohort = None
    for col in cohort_candidates:
        cl = col.lower()
        if any(k in cl for k in ["part", "product", "sku", "cohort", "plan", "tier", "segment", "batch", "lot", "model"]):
            preferred_cohort = col
            break
    if not preferred_cohort:
        if dt_cols and id_cols:
            preferred_cohort = "__time__"
        elif cohort_candidates:
            preferred_cohort = cohort_candidates[0]
        elif dt_cols:
            preferred_cohort = "__time__"

    # Dimension candidates (e.g., station, tester, region, channel, test_type)
    dim_candidates = [
        c for c in (cat_cols + bool_cols)
        if c != status_col and 2 <= int(df[c].nunique(dropna=True)) <= 40
    ]
    preferred_dim = None
    for col in dim_candidates:
        if col == preferred_cohort:
            continue
        cl = col.lower()
        if any(k in cl for k in ["station", "tester", "line", "machine", "region", "channel", "category", "type", "location", "site"]):
            preferred_dim = col
            break
    if not preferred_dim:
        preferred_dim = next((c for c in dim_candidates if c != preferred_cohort), dim_candidates[0] if dim_candidates else None)

    # Value / Metric column (exclude spec limits & status)
    val_candidates = [c for c in num_cols if c not in (lsl_col, usl_col, status_col)]
    preferred_val = None
    for col in val_candidates:
        cl = col.lower()
        if any(k in cl for k in ["value", "reading", "measure", "revenue", "sales", "profit", "mrr", "amount", "score", "duration", "yield"]):
            preferred_val = col
            break
    if not preferred_val and val_candidates:
        preferred_val = val_candidates[0]

    # Entity / Unique ID column
    entity_candidates = id_cols + [c for c in all_cols if c not in id_cols and c not in dt_cols and c != status_col and df[c].nunique(dropna=True) > 2]
    preferred_entity = id_cols[0] if id_cols else None

    # Default spec limits if LSL/USL columns exist with single consistent pair or median
    default_lsl = None
    default_usl = None
    if lsl_col:
        v = pd.to_numeric(df[lsl_col], errors="coerce").dropna()
        if len(v) and v.nunique() == 1:
            default_lsl = float(v.iloc[0])
    if usl_col:
        v = pd.to_numeric(df[usl_col], errors="coerce").dropna()
        if len(v) and v.nunique() == 1:
            default_usl = float(v.iloc[0])

    # Build dynamic filter facets for categorical dimensions (up to 6 dimensions, 40 values each)
    filter_facets: Dict[str, List[str]] = {}
    for col in (dim_candidates + ([unit_col] if unit_col and unit_col not in dim_candidates else []))[:6]:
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
            }

    return sanitize_for_json({
        "all_columns": all_cols,
        "candidates": {
            "date": dt_cols,
            "entity": entity_candidates[:20],
            "cohort": cohort_candidates,
            "dimension": dim_candidates,
            "value": val_candidates,
            "status": [c for c in all_cols if 2 <= int(df[c].nunique(dropna=True)) <= 10 and c not in dt_cols],
        },
        "recommended": {
            "date_col": dt_cols[0] if dt_cols else "",
            "entity_col": preferred_entity or "",
            "cohort_col": preferred_cohort or "",
            "dimension_col": preferred_dim or "",
            "value_col": preferred_val or "",
            "status_col": status_col or "",
            "positive_value": default_pos_val or "",
            "lsl_col": lsl_col or "",
            "usl_col": usl_col or "",
            "lsl": default_lsl,
            "usl": default_usl,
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


def _period_label(dt_series: pd.Series, period: str) -> pd.Series:
    p = period.upper()
    if p == "D":
        return dt_series.dt.strftime("%Y-%m-%d")
    if p == "W":
        return dt_series.dt.to_period("W").apply(lambda r: r.start_time.strftime("%Y-%m-%d"))
    if p == "Q":
        return dt_series.dt.to_period("Q").astype(str)
    if p == "Y":
        return dt_series.dt.strftime("%Y")
    return dt_series.dt.to_period("M").astype(str)


def _compute_survival_matrix(
    work: pd.DataFrame,
    entity_col: str,
    date_col: str,
    value_col: Optional[str],
    period: str,
) -> Optional[Dict[str, Any]]:
    """Compute triangular entity retention / survival matrix when both entity_col and date_col exist."""
    sub = work.dropna(subset=[entity_col, date_col]).copy()
    if len(sub) < 3 or sub[entity_col].nunique() < 2:
        return None

    p_code = {"D": "D", "W": "W", "M": "M", "Q": "Q", "Y": "Y"}.get(period.upper(), "M")
    sub["event_period"] = sub[date_col].dt.to_period(p_code)
    sub["cohort_period"] = sub.groupby(entity_col)["event_period"].transform("min")

    if p_code == "M":
        sub["period_index"] = (sub["event_period"].dt.year - sub["cohort_period"].dt.year) * 12 + (
            sub["event_period"].dt.month - sub["cohort_period"].dt.month
        )
    elif p_code == "Q":
        sub["period_index"] = (sub["event_period"].dt.year - sub["cohort_period"].dt.year) * 4 + (
            sub["event_period"].dt.quarter - sub["cohort_period"].dt.quarter
        )
    elif p_code == "Y":
        sub["period_index"] = sub["event_period"].dt.year - sub["cohort_period"].dt.year
    elif p_code == "W":
        sub["period_index"] = (sub["event_period"].dt.start_time - sub["cohort_period"].dt.start_time).dt.days // 7
    else:
        sub["period_index"] = (sub["event_period"].dt.start_time - sub["cohort_period"].dt.start_time).dt.days

    sub = sub[sub["period_index"] >= 0]
    if sub.empty:
        return None

    cohort_sizes = sub.groupby("cohort_period")[entity_col].nunique().sort_index()
    active_counts = sub.groupby(["cohort_period", "period_index"])[entity_col].nunique().unstack(fill_value=0)
    all_periods = sorted(active_counts.columns.tolist())[: settings.max_cohort_periods]
    active_counts = active_counts[all_periods]
    retention_pct = active_counts.div(cohort_sizes, axis=0) * 100.0
    max_period = sub["event_period"].max()

    matrix: List[List[Optional[float]]] = []
    counts_matrix: List[List[Optional[int]]] = []
    cohort_labels = [str(c) for c in active_counts.index]

    for r_i, coh in enumerate(active_counts.index):
        if p_code == "M":
            max_obs = (max_period.year - coh.year) * 12 + (max_period.month - coh.month)
        elif p_code == "Q":
            max_obs = (max_period.year - coh.year) * 4 + (max_period.quarter - coh.quarter)
        elif p_code == "Y":
            max_obs = max_period.year - coh.year
        elif p_code == "W":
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
                v = retention_pct.iloc[r_i][p_idx]
                row_vals.append(None if pd.isna(v) else round(float(v), 1))
                row_cnts.append(int(active_counts.iloc[r_i][p_idx]))
        matrix.append(row_vals)
        counts_matrix.append(row_cnts)

    avg_curve = []
    for c_i, p_idx in enumerate(all_periods):
        vals = [matrix[r_i][c_i] for r_i in range(len(cohort_labels)) if matrix[r_i][c_i] is not None]
        avg_curve.append({
            "period": int(p_idx),
            "avg_retention_pct": round(float(np.mean(vals)), 2) if vals else None,
        })

    return {
        "cohorts": cohort_labels,
        "cohort_sizes": [int(cohort_sizes.loc[c]) for c in active_counts.index],
        "periods": [int(p) for p in all_periods],
        "matrix": matrix,
        "counts_matrix": counts_matrix,
        "avg_retention_curve": avg_curve,
        "avg_period_1_retention": avg_curve[1]["avg_retention_pct"] if len(avg_curve) > 1 else None,
    }


def evaluate_dynamic_cohorts(
    df: pd.DataFrame,
    date_col: Optional[str] = None,
    entity_col: Optional[str] = None,
    cohort_col: Optional[str] = None,
    dimension_col: Optional[str] = None,
    value_col: Optional[str] = None,
    status_col: Optional[str] = None,
    positive_value: Optional[str] = None,
    period: str = "W",
    lsl: Optional[float] = None,
    usl: Optional[float] = None,
    lsl_col: Optional[str] = None,
    usl_col: Optional[str] = None,
    unit_col: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    deduplicate: bool = False,
    drilldown_cohort: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Universal, domain-agnostic Cohort Evaluation engine.
    Safely handles missing values, duplicates, incompatible units, and dynamic column mappings.
    Never invents dummy metrics — returns None (N/A) when a metric cannot be reliably computed.
    """
    raw_rows = int(len(df))
    work = df.copy()
    filters = filters or {}

    # Clean empty/invalid references
    date_col = date_col if (date_col and date_col in work.columns) else None
    entity_col = entity_col if (entity_col and entity_col in work.columns) else None
    dimension_col = dimension_col if (dimension_col and dimension_col in work.columns) else None
    value_col = value_col if (value_col and value_col in work.columns) else None
    status_col = status_col if (status_col and status_col in work.columns) else None
    lsl_col = lsl_col if (lsl_col and lsl_col in work.columns) else None
    usl_col = usl_col if (usl_col and usl_col in work.columns) else None
    unit_col = unit_col if (unit_col and unit_col in work.columns) else None

    if not cohort_col:
        raise ValueError("Please select a Cohort Group column (or Time Period).")
    if cohort_col == "__time__" and not date_col:
        raise ValueError("Time Period cohorts require mapping a valid Date / Timestamp column.")
    if cohort_col != "__time__" and cohort_col not in work.columns:
        raise ValueError(f"Cohort column '{cohort_col}' does not exist in the active dataset.")

    # Safe type coercion
    invalid_dates_count = 0
    if date_col:
        parsed_dt = _to_dt(work[date_col])
        invalid_dates_count = int(parsed_dt.isna().sum() - work[date_col].isna().sum())
        work[date_col] = parsed_dt

    invalid_values_count = 0
    if value_col:
        parsed_val = pd.to_numeric(work[value_col], errors="coerce")
        invalid_values_count = int(parsed_val.isna().sum() - work[value_col].isna().sum())
        work[value_col] = parsed_val

    # Deduplication option
    duplicates_removed = 0
    if deduplicate:
        before_d = len(work)
        subset_cols = [c for c in [entity_col, date_col, cohort_col if cohort_col != "__time__" else None] if c]
        work = work.drop_duplicates(subset=subset_cols or None)
        duplicates_removed = int(before_d - len(work))

    # Apply Advanced Filters
    if date_col:
        if filters.get("date_start"):
            d_start = pd.to_datetime(filters["date_start"], errors="coerce")
            if not pd.isna(d_start):
                work = work[work[date_col] >= d_start]
        if filters.get("date_end"):
            d_end = pd.to_datetime(filters["date_end"], errors="coerce")
            if not pd.isna(d_end):
                work = work[work[date_col] <= d_end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)]

    dim_filters = filters.get("dimensions") or {}
    for col_f, allowed_vals in dim_filters.items():
        if col_f in work.columns and isinstance(allowed_vals, list) and len(allowed_vals) > 0:
            allowed_set = {str(v) for v in allowed_vals}
            work = work[work[col_f].astype(str).isin(allowed_set)]

    if value_col:
        if filters.get("value_min") is not None and filters.get("value_min") != "":
            work = work[work[value_col] >= float(filters["value_min"])]
        if filters.get("value_max") is not None and filters.get("value_max") != "":
            work = work[work[value_col] <= float(filters["value_max"])]

    # Resolve status boolean (_is_pass) safely
    has_status = False
    resolved_pos_label = None
    if status_col:
        non_null_status = work[status_col].dropna()
        if len(non_null_status) > 0:
            has_status = True
            if positive_value is not None and str(positive_value) != "":
                resolved_pos_label = str(positive_value)
            else:
                vals_str = [str(v).strip() for v in non_null_status.value_counts().index.tolist()]
                resolved_pos_label = next((v for v in vals_str if v.lower() in POSITIVE_TOKENS), vals_str[0])
            work["_is_pass"] = np.where(
                work[status_col].isna(),
                np.nan,
                (work[status_col].astype(str).str.strip().str.lower() == resolved_pos_label.strip().lower()).astype(float),
            )
            status_f = filters.get("status_filter")
            if status_f == "positive":
                work = work[work["_is_pass"] == 1.0]
            elif status_f == "negative":
                work = work[work["_is_pass"] == 0.0]

    filtered_rows = int(len(work))
    if filtered_rows == 0:
        raise ValueError("No records match the current filter selection. Relax filters to view cohort evaluation.")

    # Assign cohort label column (_cohort_label)
    if cohort_col == "__time__":
        valid_time = work.dropna(subset=[date_col]).copy()
        if valid_time.empty:
            raise ValueError("All timestamps are invalid or missing in the selected Date column.")
        work = valid_time
        work["_cohort_label"] = _period_label(work[date_col], period)
        cohort_display_name = f"Time Cohort ({period})"
    else:
        work["_cohort_label"] = work[cohort_col].fillna("Missing").astype(str)
        cohort_display_name = cohort_col

    # Spec limits & Out-of-Spec computation
    has_spec_limits = False
    unit_warning = None
    distinct_units: List[str] = []
    if unit_col:
        distinct_units = [str(u) for u in work[unit_col].dropna().unique().tolist()]
        if len(distinct_units) > 1:
            unit_warning = (
                f"Mixed units detected in '{unit_col}' ({', '.join(distinct_units[:5])}). "
                "Capability indices (Cp/Cpk) and raw value averages across incompatible units are marked N/A until filtered to a single unit."
            )

    if value_col:
        row_lsl = pd.to_numeric(work[lsl_col], errors="coerce") if lsl_col else pd.Series(lsl if lsl is not None else np.nan, index=work.index)
        row_usl = pd.to_numeric(work[usl_col], errors="coerce") if usl_col else pd.Series(usl if usl is not None else np.nan, index=work.index)
        if lsl is not None:
            row_lsl = pd.Series(float(lsl), index=work.index)
        if usl is not None:
            row_usl = pd.Series(float(usl), index=work.index)

        has_any_lsl = bool(row_lsl.notna().any())
        has_any_usl = bool(row_usl.notna().any())
        if (has_any_lsl or has_any_usl) and not unit_warning:
            has_spec_limits = True
            oos_low = (work[value_col] < row_lsl) & row_lsl.notna() & work[value_col].notna()
            oos_high = (work[value_col] > row_usl) & row_usl.notna() & work[value_col].notna()
            work["_is_oos"] = np.where(work[value_col].isna(), np.nan, (oos_low | oos_high).astype(float))

    # ==================== 1. KPI SUMMARY CARDS ====================
    total_records = int(len(work))
    unique_cohorts = int(work["_cohort_label"].nunique())
    unique_entities = int(work[entity_col].nunique(dropna=True)) if entity_col else None

    pass_rate_pct = None
    fail_rate_pct = None
    passed_count = None
    failed_count = None
    if has_status:
        valid_st = work["_is_pass"].dropna()
        if len(valid_st) > 0:
            passed_count = int((valid_st == 1.0).sum())
            failed_count = int((valid_st == 0.0).sum())
            pass_rate_pct = round(float(valid_st.mean() * 100.0), 2)
            fail_rate_pct = round(100.0 - pass_rate_pct, 2)

    avg_value = None
    median_value = None
    std_value = None
    total_value = None
    oos_count = None
    oos_pct = None
    if value_col and not unit_warning:
        valid_v = work[value_col].dropna()
        if len(valid_v) > 0:
            avg_value = round(float(valid_v.mean()), 3)
            median_value = round(float(valid_v.median()), 3)
            std_value = round(float(valid_v.std()), 3) if len(valid_v) > 1 else 0.0
            total_value = round(float(valid_v.sum()), 2)
        if has_spec_limits and "_is_oos" in work.columns:
            valid_oos = work["_is_oos"].dropna()
            if len(valid_oos) > 0:
                oos_count = int((valid_oos == 1.0).sum())
                oos_pct = round(float(valid_oos.mean() * 100.0), 2)

    # ==================== 2. TREND OVER TIME (Daily/Weekly/Monthly/Quarterly/Yearly) ====================
    trend_series: List[Dict[str, Any]] = []
    pass_rate_delta_pct = None
    value_growth_pct = None

    if date_col:
        t_work = work.dropna(subset=[date_col]).copy()
        if len(t_work) > 0:
            t_work["_time_bucket"] = _period_label(t_work[date_col], period)
            buckets = sorted(t_work["_time_bucket"].unique().tolist())
            for b in buckets:
                sub_b = t_work[t_work["_time_bucket"] == b]
                item: Dict[str, Any] = {
                    "period": b,
                    "count": int(len(sub_b)),
                    "unique_entities": int(sub_b[entity_col].nunique(dropna=True)) if entity_col else None,
                    "pass_rate_pct": None,
                    "fail_rate_pct": None,
                    "avg_value": None,
                    "sum_value": None,
                    "is_anomaly": False,
                }
                if has_status:
                    vst = sub_b["_is_pass"].dropna()
                    if len(vst) > 0:
                        pr = float(vst.mean() * 100.0)
                        item["pass_rate_pct"] = round(pr, 2)
                        item["fail_rate_pct"] = round(100.0 - pr, 2)
                if value_col and not unit_warning:
                    vv = sub_b[value_col].dropna()
                    if len(vv) > 0:
                        item["avg_value"] = round(float(vv.mean()), 3)
                        item["sum_value"] = round(float(vv.sum()), 2)
                trend_series.append(item)

            # Flag anomalous buckets via robust z-score on failure rate or avg_value
            metric_key = "fail_rate_pct" if has_status else ("avg_value" if (value_col and not unit_warning) else "count")
            vals_arr = np.array([t[metric_key] for t in trend_series if t[metric_key] is not None], dtype=float)
            if len(vals_arr) >= 4 and np.std(vals_arr) > 1e-9:
                mu, sd = float(np.mean(vals_arr)), float(np.std(vals_arr))
                for t in trend_series:
                    if t[metric_key] is not None and abs(t[metric_key] - mu) / sd > 1.8:
                        t["is_anomaly"] = True

            # Period-over-period delta (latest vs previous bucket)
            if has_status and len(trend_series) >= 2:
                last_p, prev_p = trend_series[-1]["pass_rate_pct"], trend_series[-2]["pass_rate_pct"]
                if last_p is not None and prev_p is not None:
                    pass_rate_delta_pct = round(last_p - prev_p, 2)
            if value_col and not unit_warning and len(trend_series) >= 2:
                last_v, prev_v = trend_series[-1]["avg_value"], trend_series[-2]["avg_value"]
                if last_v is not None and prev_v is not None and abs(prev_v) > 1e-9:
                    value_growth_pct = round((last_v - prev_v) / abs(prev_v) * 100.0, 2)

    # ==================== 3. DIMENSION PERFORMANCE COMPARISON ====================
    dim_col_used = dimension_col or ("_cohort_label" if cohort_col != "__time__" else None)
    dimension_performance: List[Dict[str, Any]] = []
    if dim_col_used:
        col_src = work["_cohort_label"] if dim_col_used == "_cohort_label" else work[dim_col_used].fillna("Missing").astype(str)
        top_dims = col_src.value_counts().head(settings.max_segment_categories).index.tolist()
        for d_val in top_dims:
            sub_d = work[col_src == d_val]
            row_d: Dict[str, Any] = {
                "dimension": str(d_val),
                "count": int(len(sub_d)),
                "share_pct": round(len(sub_d) / total_records * 100.0, 2),
                "pass_rate_pct": None,
                "fail_rate_pct": None,
                "avg_value": None,
                "median_value": None,
                "std_value": None,
                "oos_count": None,
            }
            if has_status:
                vst = sub_d["_is_pass"].dropna()
                if len(vst) > 0:
                    pr = float(vst.mean() * 100.0)
                    row_d["pass_rate_pct"] = round(pr, 2)
                    row_d["fail_rate_pct"] = round(100.0 - pr, 2)
            if value_col and not unit_warning:
                vv = sub_d[value_col].dropna()
                if len(vv) > 0:
                    row_d["avg_value"] = round(float(vv.mean()), 3)
                    row_d["median_value"] = round(float(vv.median()), 3)
                    row_d["std_value"] = round(float(vv.std()), 3) if len(vv) > 1 else 0.0
            if has_spec_limits and "_is_oos" in sub_d.columns:
                vo = sub_d["_is_oos"].dropna()
                if len(vo) > 0:
                    row_d["oos_count"] = int((vo == 1.0).sum())
            dimension_performance.append(row_d)

    # ==================== 4. COHORT COMPARISON MATRIX ====================
    cohort_names = sorted(work["_cohort_label"].unique().tolist()) if cohort_col == "__time__" else work["_cohort_label"].value_counts().head(50).index.tolist()
    cohort_matrix_rows: List[Dict[str, Any]] = []

    for c_name in cohort_names:
        sub_c = work[work["_cohort_label"] == c_name]
        row_c: Dict[str, Any] = {
            "cohort": str(c_name),
            "total_count": int(len(sub_c)),
            "share_pct": round(len(sub_c) / total_records * 100.0, 2),
            "unique_entities": int(sub_c[entity_col].nunique(dropna=True)) if entity_col else None,
            "pass_rate_pct": None,
            "fail_rate_pct": None,
            "passed_count": None,
            "failed_count": None,
            "avg_value": None,
            "median_value": None,
            "std_value": None,
            "min_value": None,
            "max_value": None,
            "oos_count": None,
            "oos_pct": None,
            "growth_pct": None,
        }
        if has_status:
            vst = sub_c["_is_pass"].dropna()
            if len(vst) > 0:
                p_cnt = int((vst == 1.0).sum())
                f_cnt = int((vst == 0.0).sum())
                pr = float(vst.mean() * 100.0)
                row_c["passed_count"] = p_cnt
                row_c["failed_count"] = f_cnt
                row_c["pass_rate_pct"] = round(pr, 2)
                row_c["fail_rate_pct"] = round(100.0 - pr, 2)

        if value_col and not unit_warning:
            vv = sub_c[value_col].dropna()
            if len(vv) > 0:
                row_c["avg_value"] = round(float(vv.mean()), 3)
                row_c["median_value"] = round(float(vv.median()), 3)
                row_c["std_value"] = round(float(vv.std()), 3) if len(vv) > 1 else 0.0
                row_c["min_value"] = round(float(vv.min()), 3)
                row_c["max_value"] = round(float(vv.max()), 3)
                if date_col and len(sub_c.dropna(subset=[date_col, value_col])) >= 4:
                    sc_sorted = sub_c.dropna(subset=[date_col, value_col]).sort_values(date_col)
                    half = len(sc_sorted) // 2
                    m1 = float(sc_sorted[value_col].iloc[:half].mean())
                    m2 = float(sc_sorted[value_col].iloc[half:].mean())
                    if abs(m1) > 1e-9:
                        row_c["growth_pct"] = round((m2 - m1) / abs(m1) * 100.0, 2)

        if has_spec_limits and "_is_oos" in sub_c.columns:
            vo = sub_c["_is_oos"].dropna()
            if len(vo) > 0:
                row_c["oos_count"] = int((vo == 1.0).sum())
                row_c["oos_pct"] = round(float(vo.mean() * 100.0), 2)

        cohort_matrix_rows.append(row_c)

    if cohort_col != "__time__":
        cohort_matrix_rows.sort(key=lambda r: r["cohort"])

    # ==================== 5. RETENTION / SURVIVAL MATRIX (IF ENTITY + DATE EXIST) ====================
    survival_matrix = None
    if entity_col and date_col:
        survival_matrix = _compute_survival_matrix(work, entity_col, date_col, value_col, period)

    # ==================== 6. PROCESS CAPABILITY & DISTRIBUTION ====================
    capability: Optional[Dict[str, Any]] = None
    if value_col and not unit_warning:
        valid_v = work[value_col].dropna().astype(float)
        if len(valid_v) >= 5:
            mu = float(valid_v.mean())
            sd = float(valid_v.std(ddof=1)) if len(valid_v) > 1 else 0.0
            n_bins = min(20, max(6, int(np.sqrt(len(valid_v)))))
            hist_counts, hist_edges = np.histogram(valid_v, bins=n_bins)

            eff_lsl = float(lsl) if lsl is not None else (float(pd.to_numeric(work[lsl_col], errors="coerce").dropna().median()) if (lsl_col and pd.to_numeric(work[lsl_col], errors="coerce").notna().any()) else None)
            eff_usl = float(usl) if usl is not None else (float(pd.to_numeric(work[usl_col], errors="coerce").dropna().median()) if (usl_col and pd.to_numeric(work[usl_col], errors="coerce").notna().any()) else None)

            cp = None
            cpk = None
            rating = "N/A"
            if eff_lsl is not None and eff_usl is not None and eff_usl > eff_lsl and sd > 1e-12:
                cp = round((eff_usl - eff_lsl) / (6.0 * sd), 3)
                cpu = (eff_usl - mu) / (3.0 * sd)
                cpl = (mu - eff_lsl) / (3.0 * sd)
                cpk = round(min(cpu, cpl), 3)
                rating = "Excellent" if cpk >= 1.67 else ("Good" if cpk >= 1.33 else ("Marginal" if cpk >= 1.0 else "Needs Action"))
            elif eff_usl is not None and sd > 1e-12:
                cpk = round((eff_usl - mu) / (3.0 * sd), 3)
                rating = "Excellent" if cpk >= 1.67 else ("Good" if cpk >= 1.33 else ("Marginal" if cpk >= 1.0 else "Needs Action"))
            elif eff_lsl is not None and sd > 1e-12:
                cpk = round((mu - eff_lsl) / (3.0 * sd), 3)
                rating = "Excellent" if cpk >= 1.67 else ("Good" if cpk >= 1.33 else ("Marginal" if cpk >= 1.0 else "Needs Action"))

            capability = {
                "value_col": value_col,
                "histogram": {
                    "counts": hist_counts.tolist(),
                    "edges": [round(float(e), 4) for e in hist_edges.tolist()],
                },
                "lsl": eff_lsl,
                "usl": eff_usl,
                "cp": cp,
                "cpk": cpk,
                "rating": rating,
                "mean": round(mu, 3),
                "median": round(float(valid_v.median()), 3),
                "std": round(sd, 3),
                "skew": round(float(valid_v.skew()), 3) if len(valid_v) > 2 else 0.0,
            }

    # ==================== 7. TOP CONTRIBUTORS / RISK DRIVERS ====================
    contributors: List[Dict[str, Any]] = []
    # Check across cohort_col, dimension_col, and other low-cardinality dimensions
    check_dims: List[Tuple[str, pd.Series]] = [(cohort_display_name, work["_cohort_label"])]
    for col in work.columns:
        if col in ("_cohort_label", "_is_pass", "_is_oos", date_col, value_col, status_col, lsl_col, usl_col):
            continue
        if col == cohort_col:
            continue
        nunq = int(work[col].nunique(dropna=True))
        if 2 <= nunq <= 30 and (pd.api.types.is_object_dtype(work[col]) or pd.api.types.is_string_dtype(work[col]) or pd.api.types.is_bool_dtype(work[col])):
            check_dims.append((str(col), work[col].fillna("Missing").astype(str)))

    min_slice_n = max(3, min(10, total_records // 25))
    for dim_label, ser in check_dims[:6]:
        for val_label, cnt in ser.value_counts().head(20).items():
            if cnt < min_slice_n:
                continue
            mask = ser == val_label
            if has_status:
                vst = work.loc[mask, "_is_pass"].dropna()
                if len(vst) < min_slice_n:
                    continue
                fail_r = round((1.0 - float(vst.mean())) * 100.0, 2)
                contributors.append({
                    "dimension": dim_label,
                    "label": f"{dim_label}: {val_label}",
                    "value_key": str(val_label),
                    "count": int(len(vst)),
                    "metric_label": "Failure Rate",
                    "score": fail_r,
                    "is_cohort": dim_label == cohort_display_name,
                })
            elif value_col and not unit_warning:
                vv = work.loc[mask, value_col].dropna()
                if len(vv) < min_slice_n or avg_value is None or std_value is None or std_value <= 1e-12:
                    continue
                slice_mean = float(vv.mean())
                dev_pct = round((slice_mean - avg_value) / (abs(avg_value) + 1e-9) * 100.0, 2)
                contributors.append({
                    "dimension": dim_label,
                    "label": f"{dim_label}: {val_label}",
                    "value_key": str(val_label),
                    "count": int(len(vv)),
                    "metric_label": f"{value_col} Mean",
                    "score": round(slice_mean, 2),
                    "deviation_pct": dev_pct,
                    "is_cohort": dim_label == cohort_display_name,
                })

    if has_status:
        contributors.sort(key=lambda c: c["score"], reverse=True)
    else:
        contributors.sort(key=lambda c: abs(c.get("deviation_pct", 0.0)), reverse=True)
    top_contributors = contributors[:8]

    # ==================== 8. STATISTICAL SIGNIFICANCE & KEY INSIGHTS ====================
    insights: List[Dict[str, str]] = []
    chi2_p = None
    anova_p = None

    if has_status and unique_cohorts >= 2:
        try:
            ct = pd.crosstab(work["_cohort_label"], work["_is_pass"].dropna())
            if ct.shape[0] >= 2 and ct.shape[1] == 2:
                _, p_val, _, _ = stats.chi2_contingency(ct)
                chi2_p = float(p_val)
        except Exception:
            pass

        valid_cohs = [r for r in cohort_matrix_rows if r["pass_rate_pct"] is not None and r["total_count"] >= min_slice_n]
        if len(valid_cohs) >= 2:
            best_c = max(valid_cohs, key=lambda r: r["pass_rate_pct"])
            worst_c = min(valid_cohs, key=lambda r: r["pass_rate_pct"])
            sig_note = f" (Chi-square p = {chi2_p:.4f})" if chi2_p is not None else ""
            insights.append({
                "severity": "warning" if worst_c["fail_rate_pct"] > (fail_rate_pct or 0) * 1.3 else "info",
                "text": f"Cohort '{worst_c['cohort']}' shows the highest failure rate ({worst_c['fail_rate_pct']}%, n={worst_c['total_count']}), while '{best_c['cohort']}' leads at {best_c['pass_rate_pct']}% pass rate{sig_note}.",
            })

    if value_col and not unit_warning and unique_cohorts >= 2:
        groups = [
            work.loc[work["_cohort_label"] == r["cohort"], value_col].dropna().values
            for r in cohort_matrix_rows[:20]
        ]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) >= 2:
            try:
                _, p_val = stats.f_oneway(*groups)
                anova_p = float(p_val)
            except Exception:
                pass
        valid_vc = [r for r in cohort_matrix_rows if r["avg_value"] is not None and r["total_count"] >= min_slice_n]
        if len(valid_vc) >= 2:
            top_v = max(valid_vc, key=lambda r: r["avg_value"])
            low_v = min(valid_vc, key=lambda r: r["avg_value"])
            sig_note = f" (ANOVA p = {anova_p:.4g})" if anova_p is not None else ""
            insights.append({
                "severity": "info",
                "text": f"Across {cohort_display_name}, '{top_v['cohort']}' averages highest {value_col} ({top_v['avg_value']:,.2f}) vs '{low_v['cohort']}' ({low_v['avg_value']:,.2f}){sig_note}.",
            })

    if dimension_col and len(dimension_performance) >= 2 and has_status:
        valid_dims = [d for d in dimension_performance if d["fail_rate_pct"] is not None]
        if valid_dims:
            worst_dim = max(valid_dims, key=lambda d: d["fail_rate_pct"])
            insights.append({
                "severity": "warning",
                "text": f"{dimension_col} '{worst_dim['dimension']}' exhibits elevated failure rate ({worst_dim['fail_rate_pct']}% across {worst_dim['count']} records vs overall {fail_rate_pct}%).",
            })

    if top_contributors and has_status:
        top_c = top_contributors[0]
        insights.append({
            "severity": "alert",
            "text": f"Top risk contributor: {top_c['label']} with {top_c['score']}% failure rate across {top_c['count']} observations.",
        })

    if capability and capability["cpk"] is not None:
        insights.append({
            "severity": "success" if capability["cpk"] >= 1.33 else "warning",
            "text": f"Process Capability for {value_col}: Cp = {capability['cp']}, Cpk = {capability['cpk']} ({capability['rating']}), with {oos_count or 0} out-of-spec observations ({oos_pct or 0}%).",
        })

    anomalous_periods = [t for t in trend_series if t.get("is_anomaly")]
    if anomalous_periods:
        latest_anom = anomalous_periods[-1]
        insights.append({
            "severity": "alert",
            "text": f"Unusual period pattern detected on {latest_anom['period']}: flagged as a statistical outlier relative to the rolling baseline.",
        })

    if unit_warning:
        insights.append({"severity": "warning", "text": unit_warning})

    if not insights:
        insights.append({
            "severity": "info",
            "text": f"Evaluated {total_records:,} records across {unique_cohorts} {cohort_display_name} cohorts.",
        })

    # ==================== 9. OPTIONAL COHORT DRILLDOWN ====================
    drilldown = None
    if drilldown_cohort is not None and str(drilldown_cohort) != "":
        d_sub = work[work["_cohort_label"] == str(drilldown_cohort)].copy()
        if not d_sub.empty:
            d_trend: List[Dict[str, Any]] = []
            if date_col:
                dt_sub = d_sub.dropna(subset=[date_col]).copy()
                dt_sub["_tb"] = _period_label(dt_sub[date_col], period)
                for b in sorted(dt_sub["_tb"].unique().tolist()):
                    sb = dt_sub[dt_sub["_tb"] == b]
                    d_trend.append({
                        "period": b,
                        "count": int(len(sb)),
                        "pass_rate_pct": round(float(sb["_is_pass"].dropna().mean() * 100.0), 2) if (has_status and sb["_is_pass"].notna().any()) else None,
                        "avg_value": round(float(sb[value_col].dropna().mean()), 3) if (value_col and not unit_warning and sb[value_col].notna().any()) else None,
                    })
            drop_internal = [c for c in ["_cohort_label", "_is_pass", "_is_oos"] if c in d_sub.columns]
            drilldown = {
                "cohort": str(drilldown_cohort),
                "summary": next((r for r in cohort_matrix_rows if r["cohort"] == str(drilldown_cohort)), None),
                "trend": d_trend,
                "records": d_sub.drop(columns=drop_internal).head(100).to_dict(orient="records"),
                "columns": [str(c) for c in d_sub.drop(columns=drop_internal).columns],
            }

    # Distribution Donut payload
    distribution_donut: Dict[str, Any]
    if has_status and passed_count is not None and failed_count is not None:
        distribution_donut = {
            "mode": "status",
            "center_value": f"{pass_rate_pct}%",
            "center_label": "Pass Rate",
            "slices": [
                {"label": f"{resolved_pos_label} (Pass)", "count": passed_count, "color": "#10B981"},
                {"label": "Failed / Other", "count": failed_count, "color": "#EF4444"},
            ],
        }
    else:
        top_slices = cohort_matrix_rows[:6]
        palette = ["#2563EB", "#0D9488", "#7C3AED", "#D97706", "#E11D48", "#64748B"]
        distribution_donut = {
            "mode": "cohort_share",
            "center_value": str(unique_cohorts),
            "center_label": "Cohorts",
            "slices": [
                {"label": r["cohort"], "count": r["total_count"], "color": palette[i % len(palette)]}
                for i, r in enumerate(top_slices)
            ],
        }

    return sanitize_for_json({
        "config": {
            "cohort_display_name": cohort_display_name,
            "dimension_col": dim_col_used,
            "value_col": value_col,
            "status_col": status_col,
            "positive_value": resolved_pos_label,
            "date_col": date_col,
            "entity_col": entity_col,
            "period": period,
            "has_status": has_status,
            "has_spec_limits": has_spec_limits,
        },
        "data_quality": {
            "raw_rows": raw_rows,
            "filtered_rows": filtered_rows,
            "invalid_dates_coerced": max(0, invalid_dates_count),
            "invalid_values_coerced": max(0, invalid_values_count),
            "duplicates_removed": duplicates_removed,
            "unit_warning": unit_warning,
            "distinct_units": distinct_units,
        },
        "kpis": {
            "total_records": total_records,
            "unique_cohorts": unique_cohorts,
            "unique_entities": unique_entities,
            "pass_rate_pct": pass_rate_pct,
            "fail_rate_pct": fail_rate_pct,
            "passed_count": passed_count,
            "failed_count": failed_count,
            "pass_rate_delta_pct": pass_rate_delta_pct,
            "avg_value": avg_value,
            "median_value": median_value,
            "std_value": std_value,
            "total_value": total_value,
            "value_growth_pct": value_growth_pct,
            "oos_count": oos_count,
            "oos_pct": oos_pct,
            "avg_period_1_retention": survival_matrix["avg_period_1_retention"] if survival_matrix else None,
        },
        "dimension_performance": dimension_performance,
        "trend_series": trend_series,
        "cohort_matrix": cohort_matrix_rows,
        "survival_matrix": survival_matrix,
        "distribution_donut": distribution_donut,
        "capability": capability,
        "top_contributors": top_contributors,
        "statistics": {
            "chi2_p_value": chi2_p,
            "anova_p_value": anova_p,
        },
        "insights": insights,
        "drilldown": drilldown,
    })
