from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from backend.config import settings
from backend.services.cohort_engine import POSITIVE_TOKENS, _detect_status_column, _detect_unit_column, _to_dt
from backend.services.trend_anomaly_engine import _format_bucket_labels
from backend.state import sanitize_for_json


def inspect_segment_relationship_schema(df: pd.DataFrame, profile: Dict[str, Any]) -> Dict[str, Any]:
    """
    Dynamically inspect any dataset (CSV, Excel, SQL) for unified Segment & Relationship Intelligence
    without hardcoding column names or dataset structures.
    """
    roles = profile["roles"]
    all_cols = [str(c) for c in df.columns]
    dt_cols = roles["datetime"]
    num_cols = roles["numeric"]
    cat_cols = roles["categorical"]
    bool_cols = roles["boolean"]
    id_cols = roles["id"]

    status_col, pos_val, _ = _detect_status_column(df)
    unit_col = _detect_unit_column(df)

    # Segment column candidates (exclude date & binary status)
    seg_candidates = [
        c for c in (cat_cols + bool_cols)
        if c != status_col and 2 <= int(df[c].nunique(dropna=True)) <= 40
    ]
    if not seg_candidates:
        seg_candidates = [
            c for c in all_cols
            if c not in dt_cols and c != status_col and 2 <= int(df[c].nunique(dropna=True)) <= 40
        ]

    preferred_seg = None
    for c in seg_candidates:
        cl = c.lower()
        if any(k in cl for k in ["station", "segment", "region", "plan", "tier", "category", "channel", "part", "location", "tester"]):
            preferred_seg = c
            break
    if not preferred_seg and seg_candidates:
        preferred_seg = seg_candidates[0]

    secondary_seg = next((c for c in seg_candidates if c != preferred_seg), None)

    metric_cols = [c for c in num_cols if c != status_col]
    rec_target = profile["recommended"].get("target_col")
    preferred_metric = rec_target if (rec_target in metric_cols) else (metric_cols[0] if metric_cols else "")

    # Filter facets
    filter_facets: Dict[str, List[str]] = {}
    facet_cols = list(dict.fromkeys(seg_candidates + ([unit_col] if unit_col else [])))[:6]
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

    # Scatter defaults
    default_x = metric_cols[0] if metric_cols else ""
    default_y = metric_cols[1] if len(metric_cols) > 1 else (metric_cols[0] if metric_cols else "")
    if status_col and metric_cols:
        default_x = metric_cols[0]
        default_y = "__pass_rate__"

    return sanitize_for_json({
        "all_columns": all_cols,
        "candidates": {
            "segment": seg_candidates,
            "numeric": metric_cols,
            "date": dt_cols,
            "entity": id_cols[:15],
            "status": [c for c in all_cols if 2 <= int(df[c].nunique(dropna=True)) <= 10 and c not in dt_cols],
        },
        "recommended": {
            "segment_col": preferred_seg or "",
            "secondary_col": secondary_seg or "",
            "metric_col": preferred_metric,
            "date_col": dt_cols[0] if dt_cols else "",
            "entity_col": id_cols[0] if id_cols else "",
            "status_col": status_col or "",
            "positive_value": pos_val or "",
            "unit_col": unit_col or "",
            "x_col": default_x,
            "y_col": default_y,
        },
        "status_values": {
            col: [str(v) for v in df[col].dropna().value_counts().head(10).index.tolist()]
            for col in all_cols
            if 2 <= int(df[col].nunique(dropna=True)) <= 10 and col not in dt_cols
        },
        "filter_facets": filter_facets,
        "date_bounds": date_bounds,
    })


def evaluate_segment_relationship(
    df: pd.DataFrame,
    segment_col: str,
    metric_col: Optional[str] = None,
    secondary_col: Optional[str] = None,
    date_col: Optional[str] = None,
    entity_col: Optional[str] = None,
    status_col: Optional[str] = None,
    positive_value: Optional[str] = None,
    unit_col: Optional[str] = None,
    agg: str = "mean",
    view_metric_mode: str = "auto",  # 'auto' | 'pass_rate' | 'fail_rate' | 'avg_value' | 'sum_value' | 'count'
    corr_method: str = "pearson",
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
    granularity: str = "W",
    date_preset: str = "all",
    date_start: Optional[str] = None,
    date_end: Optional[str] = None,
    filters: Optional[Dict[str, Any]] = None,
    deduplicate: bool = False,
    drilldown_segment: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Unified, dataset-agnostic Segment Comparison & Relationship Intelligence engine.
    Safely handles missing values, duplicates, incompatible units, and non-numeric/insufficient data.
    """
    if not segment_col or segment_col not in df.columns:
        raise ValueError("Please select a valid Segment column.")

    raw_rows = int(len(df))
    work = df.copy()
    filters = filters or {}

    secondary_col = secondary_col if (secondary_col and secondary_col in work.columns and secondary_col != segment_col) else None
    date_col = date_col if (date_col and date_col in work.columns) else None
    entity_col = entity_col if (entity_col and entity_col in work.columns) else None
    status_col = status_col if (status_col and status_col in work.columns) else None
    unit_col = unit_col if (unit_col and unit_col in work.columns) else None
    metric_col = metric_col if (metric_col and metric_col in work.columns) else None

    # Safe datetime parsing & date filtering
    invalid_dates = 0
    if date_col:
        parsed_dt = _to_dt(work[date_col])
        invalid_dates = int(parsed_dt.isna().sum() - work[date_col].isna().sum())
        work[date_col] = parsed_dt

        valid_dt = work[date_col].dropna()
        if len(valid_dt) > 0:
            max_dt = valid_dt.max()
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

    # Deduplication
    duplicates_removed = 0
    if deduplicate:
        before_d = len(work)
        sub_cols = [c for c in [entity_col, date_col, segment_col] if c]
        work = work.drop_duplicates(subset=sub_cols or None)
        duplicates_removed = int(before_d - len(work))

    filtered_rows = int(len(work))
    if filtered_rows < 3:
        raise ValueError("Insufficient records after filtering (need at least 3 rows).")

    # Safe numeric coercion across all numeric columns
    numeric_cols: List[str] = []
    invalid_values = 0
    for c in work.columns:
        if c in (segment_col, secondary_col, date_col, status_col, unit_col, entity_col):
            continue
        if pd.api.types.is_numeric_dtype(work[c]) and not pd.api.types.is_bool_dtype(work[c]):
            numeric_cols.append(str(c))
    if metric_col and metric_col not in numeric_cols:
        parsed_m = pd.to_numeric(work[metric_col], errors="coerce")
        invalid_values += int(parsed_m.isna().sum() - work[metric_col].isna().sum())
        work[metric_col] = parsed_m
        if parsed_m.notna().sum() >= 3:
            numeric_cols.insert(0, metric_col)

    if not metric_col and numeric_cols:
        metric_col = numeric_cols[0]

    # Resolve status column
    has_status = False
    resolved_pos_label = None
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

    # Check unit compatibility
    unit_warning = None
    distinct_units: List[str] = []
    if unit_col:
        distinct_units = [str(u) for u in work[unit_col].dropna().unique().tolist()]
        if len(distinct_units) > 1:
            unit_warning = (
                f"Mixed units detected in '{unit_col}' ({', '.join(distinct_units[:5])}). "
                "Numeric averages across incompatible units should be interpreted carefully or filtered to one unit."
            )

    # Data Health %
    rel_cols = [c for c in [segment_col, metric_col, status_col, date_col] if c]
    total_cells = max(1, len(df) * len(rel_cols))
    missing_cells = int(df[rel_cols].isna().sum().sum())
    dup_rate = float(df.duplicated().mean())
    coerce_rate = float((invalid_dates + invalid_values) / max(1, raw_rows))
    data_health_pct = round(
        float(np.clip((1.0 - missing_cells / total_cells) * (1.0 - dup_rate * 0.5) * (1.0 - coerce_rate * 0.5) * 100.0, 0.0, 100.0)),
        1,
    )
    data_health_label = "Good" if data_health_pct >= 90 else ("Fair" if data_health_pct >= 75 else "Needs Review")

    # Determine active primary metric mode
    if view_metric_mode == "auto":
        resolved_mode = "pass_rate" if has_status else ("avg_value" if metric_col else "count")
    elif view_metric_mode in ("pass_rate", "fail_rate") and not has_status:
        resolved_mode = "avg_value" if metric_col else "count"
    elif view_metric_mode in ("avg_value", "sum_value") and not metric_col:
        resolved_mode = "pass_rate" if has_status else "count"
    else:
        resolved_mode = view_metric_mode

    # ==================== 1. SEGMENT COMPARISON ====================
    work[segment_col] = work[segment_col].fillna("Missing").astype(str)
    top_segs = work[segment_col].value_counts().head(settings.max_segment_categories).index.tolist()
    work_seg = work[work[segment_col].isin(top_segs)].copy()

    total_sum_metric = float(work_seg[metric_col].dropna().sum()) if metric_col else 0.0
    segment_rows: List[Dict[str, Any]] = []

    for seg in top_segs:
        sub = work_seg[work_seg[segment_col] == seg]
        row: Dict[str, Any] = {
            "segment": seg,
            "count": int(len(sub)),
            "share_pct": round(len(sub) / len(work_seg) * 100.0, 2),
            "unique_entities": int(sub[entity_col].nunique(dropna=True)) if entity_col else None,
            "pass_rate_pct": None,
            "fail_rate_pct": None,
            "passed_count": None,
            "failed_count": None,
            "avg_value": None,
            "sum_value": None,
            "median_value": None,
            "std_value": None,
            "ci95_half": None,
            "value_share_pct": None,
            "growth_pct": None,
            "primary_score": float(len(sub)),
        }
        if has_status:
            vst = sub["_is_pass"].dropna()
            if len(vst) > 0:
                pr = float(vst.mean() * 100.0)
                se = float(np.sqrt((pr / 100.0) * (1.0 - pr / 100.0) / len(vst)) * 100.0)
                row["passed_count"] = int((vst == 1.0).sum())
                row["failed_count"] = int((vst == 0.0).sum())
                row["pass_rate_pct"] = round(pr, 2)
                row["fail_rate_pct"] = round(100.0 - pr, 2)
                row["ci95_half"] = round(1.96 * se, 2)

        if metric_col and not unit_warning:
            vv = sub[metric_col].dropna()
            if len(vv) > 0:
                mu = float(vv.mean())
                sd = float(vv.std(ddof=1)) if len(vv) > 1 else 0.0
                sm = float(vv.sum())
                row["avg_value"] = round(mu, 3)
                row["sum_value"] = round(sm, 2)
                row["median_value"] = round(float(vv.median()), 3)
                row["std_value"] = round(sd, 3)
                if not has_status:
                    row["ci95_half"] = round(1.96 * sd / np.sqrt(len(vv)), 3) if len(vv) > 1 else 0.0
                if abs(total_sum_metric) > 1e-9:
                    row["value_share_pct"] = round(sm / total_sum_metric * 100.0, 2)

        # Segment internal half-over-half growth if date_col exists
        if date_col:
            sub_dt = sub.dropna(subset=[date_col]).sort_values(date_col)
            if len(sub_dt) >= 4:
                half = len(sub_dt) // 2
                if has_status and resolved_mode in ("pass_rate", "fail_rate"):
                    r1 = float(sub_dt["_is_pass"].iloc[:half].dropna().mean() * 100.0)
                    r2 = float(sub_dt["_is_pass"].iloc[half:].dropna().mean() * 100.0)
                    if not np.isnan(r1) and not np.isnan(r2):
                        row["growth_pct"] = round((r2 - r1) if resolved_mode == "pass_rate" else ((100 - r2) - (100 - r1)), 2)
                elif metric_col and not unit_warning:
                    v1 = float(sub_dt[metric_col].iloc[:half].dropna().mean())
                    v2 = float(sub_dt[metric_col].iloc[half:].dropna().mean())
                    if not np.isnan(v1) and not np.isnan(v2) and abs(v1) > 1e-9:
                        row["growth_pct"] = round((v2 - v1) / abs(v1) * 100.0, 2)

        # Set primary sorting score
        if resolved_mode == "pass_rate" and row["pass_rate_pct"] is not None:
            row["primary_score"] = row["pass_rate_pct"]
        elif resolved_mode == "fail_rate" and row["fail_rate_pct"] is not None:
            row["primary_score"] = row["fail_rate_pct"]
        elif resolved_mode == "sum_value" and row["sum_value"] is not None:
            row["primary_score"] = row["sum_value"]
        elif resolved_mode == "avg_value" and row["avg_value"] is not None:
            row["primary_score"] = row["avg_value"]
        else:
            row["primary_score"] = float(row["count"])

        segment_rows.append(row)

    # Sort descending (except fail_rate where highest failure is worst; keep best-to-worst or sorted by primary_score)
    segment_rows.sort(key=lambda r: r["primary_score"], reverse=True)
    if resolved_mode == "fail_rate":
        best_seg = min(segment_rows, key=lambda r: r["primary_score"])
        worst_seg = max(segment_rows, key=lambda r: r["primary_score"])
    else:
        best_seg = segment_rows[0]
        worst_seg = segment_rows[-1]

    # Top & Bottom rankings
    ranked_best = sorted(
        segment_rows,
        key=lambda r: r["primary_score"],
        reverse=(resolved_mode != "fail_rate"),
    )
    split_k = max(1, min(3, len(ranked_best) - 1)) if len(ranked_best) > 1 else 1
    top_segments = ranked_best[:split_k]
    bottom_segments = list(reversed(ranked_best[split_k:]))[:3] if len(ranked_best) > 1 else []

    # Significance Tests (Chi-Square for status, ANOVA & Kruskal for numeric)
    chi2_p = None
    anova_p = None
    kruskal_p = None
    if has_status and len(segment_rows) >= 2:
        try:
            ct = pd.crosstab(work_seg[segment_col], work_seg["_is_pass"].dropna())
            if ct.shape[0] >= 2 and ct.shape[1] == 2:
                _, p_c, _, _ = stats.chi2_contingency(ct)
                chi2_p = float(p_c)
        except Exception:
            pass
    if metric_col and not unit_warning and len(segment_rows) >= 2:
        groups = [work_seg.loc[work_seg[segment_col] == s, metric_col].dropna().values for s in top_segs]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) >= 2:
            try:
                _, p_a = stats.f_oneway(*groups)
                anova_p = float(p_a)
            except Exception:
                pass
            try:
                _, p_k = stats.kruskal(*groups)
                kruskal_p = float(p_k)
            except Exception:
                pass

    # Segment distributions for Boxplot & Cross-tab
    distributions: Dict[str, List[float]] = {}
    if metric_col and not unit_warning:
        for seg in top_segs[:10]:
            vals = work_seg.loc[work_seg[segment_col] == seg, metric_col].dropna()
            if len(vals) > settings.max_boxplot_points:
                vals = vals.sample(settings.max_boxplot_points, random_state=42)
            distributions[seg] = vals.tolist()

    cross_tab = None
    if secondary_col:
        work_seg[secondary_col] = work_seg[secondary_col].fillna("Missing").astype(str)
        top_sec = work_seg[secondary_col].value_counts().head(10).index.tolist()
        sub_ct = work_seg[work_seg[secondary_col].isin(top_sec)]
        if has_status and resolved_mode in ("pass_rate", "fail_rate"):
            piv = sub_ct.pivot_table(index=segment_col, columns=secondary_col, values="_is_pass", aggfunc="mean") * 100.0
            if resolved_mode == "fail_rate":
                piv = 100.0 - piv
        elif metric_col and not unit_warning:
            agg_fn = agg if agg in ("mean", "sum", "median", "count") else "mean"
            piv = sub_ct.pivot_table(index=segment_col, columns=secondary_col, values=metric_col, aggfunc=agg_fn)
        else:
            piv = sub_ct.pivot_table(index=segment_col, columns=secondary_col, values=segment_col, aggfunc="count")
        piv = piv.fillna(0.0)
        cross_tab = {
            "rows": [str(r) for r in piv.index.tolist()],
            "cols": [str(c) for c in piv.columns.tolist()],
            "values": np.round(piv.values, 2).tolist(),
        }

    # ==================== 2. RELATIONSHIP & CORRELATION ANALYSIS ====================
    rel_df = pd.DataFrame(index=work_seg.index)
    rel_cols_used: List[str] = []

    if has_status:
        rel_df["Pass Rate"] = work_seg["_is_pass"] * 100.0
        rel_df["Failure Rate"] = (1.0 - work_seg["_is_pass"]) * 100.0
        rel_cols_used.extend(["Pass Rate", "Failure Rate"])
    for nc in numeric_cols:
        if nc not in rel_df.columns:
            rel_df[nc] = pd.to_numeric(work_seg[nc], errors="coerce")
            rel_cols_used.append(nc)

    # Also compute segment-level aggregated correlation if row-level binary rate is noisy vs segment-level KPIs,
    # OR use row-level when >= 2 continuous numeric cols exist. Let's compute row-level correlation cleanly!
    method_clean = corr_method if corr_method in ("pearson", "spearman", "kendall") else "pearson"
    rel_available = len(rel_cols_used) >= 2
    corr_matrix: List[List[float]] = []
    top_pairs: List[Dict[str, Any]] = []
    scatter_payload: Optional[Dict[str, Any]] = None
    drivers: List[Dict[str, Any]] = []

    if rel_available:
        # Drop constant columns so correlation never produces NaN everywhere
        active_rel_cols = [c for c in rel_cols_used if rel_df[c].dropna().nunique() >= 2][:10]
        if len(active_rel_cols) >= 2:
            cmat = rel_df[active_rel_cols].corr(method=method_clean).fillna(0.0)
            corr_matrix = np.round(cmat.values, 3).tolist()
            rel_cols_used = active_rel_cols

            for i in range(len(active_rel_cols)):
                for j in range(i + 1, len(active_rel_cols)):
                    c1, c2 = active_rel_cols[i], active_rel_cols[j]
                    # Skip trivial inverse pair Pass Rate vs Failure Rate when ranking strongest real insight
                    is_trivial = {c1, c2} == {"Pass Rate", "Failure Rate"}
                    r_val = float(cmat.loc[c1, c2])
                    valid = rel_df[[c1, c2]].dropna()
                    p_val = None
                    if len(valid) >= 3:
                        try:
                            if method_clean == "spearman":
                                _, p_val = stats.spearmanr(valid[c1], valid[c2])
                            elif method_clean == "kendall":
                                _, p_val = stats.kendalltau(valid[c1], valid[c2])
                            else:
                                _, p_val = stats.pearsonr(valid[c1], valid[c2])
                        except Exception:
                            p_val = None
                    top_pairs.append({
                        "var_a": c1,
                        "var_b": c2,
                        "correlation": round(r_val, 3),
                        "abs_correlation": round(abs(r_val), 3),
                        "p_value": float(p_val) if p_val is not None and not np.isnan(p_val) else None,
                        "is_trivial": is_trivial,
                    })
            top_pairs.sort(key=lambda p: (0 if not p["is_trivial"] else 1, -p["abs_correlation"]))

            # Scatter & OLS regression (prefer non-trivial strongest pair or user x_col/y_col)
            non_trivial = [p for p in top_pairs if not p["is_trivial"]]
            best_pair = non_trivial[0] if non_trivial else top_pairs[0]

            sx = x_col if (x_col in active_rel_cols) else best_pair["var_a"]
            if x_col == "__pass_rate__" and "Pass Rate" in active_rel_cols:
                sx = "Pass Rate"
            sy = y_col if (y_col in active_rel_cols and y_col != sx) else (
                "Pass Rate" if (y_col == "__pass_rate__" and "Pass Rate" in active_rel_cols and sx != "Pass Rate")
                else (best_pair["var_b"] if best_pair["var_b"] != sx else next(c for c in active_rel_cols if c != sx))
            )

            sc_work = pd.DataFrame({
                "x": rel_df[sx],
                "y": rel_df[sy],
                "seg": work_seg[segment_col],
            }).dropna()

            # If Y is binary (0/100 Pass Rate) and X is continuous, bin X or aggregate by segment/quantile
            # OR plot aggregated segment+period scatter when binary, so OLS trend is crystal-clear and not just 0/100 horizontal strips!
            is_y_binary = sc_work["y"].nunique() <= 2
            scatter_aggregated_note = None
            if is_y_binary and date_col and len(work_seg.dropna(subset=[date_col])) >= 12:
                # Aggregate into Segment × Time buckets so Pass Rate % becomes continuous (0..100%) vs mean(X)!
                agg_tmp = pd.DataFrame({
                    "x": rel_df[sx],
                    "y": rel_df[sy],
                    "seg": work_seg[segment_col],
                    "tb": _format_bucket_labels(work_seg[date_col].ffill().bfill(), granularity),
                }).dropna()
                grp_sc = agg_tmp.groupby(["seg", "tb"], as_index=False).agg(x=("x", "mean"), y=("y", "mean"), n=("x", "count"))
                grp_sc = grp_sc[grp_sc["n"] >= 2]
                if len(grp_sc) >= 5:
                    sc_work = grp_sc[["x", "y", "seg"]]
                    scatter_aggregated_note = f"Bucketed by {segment_col} × {granularity} period for continuous rate regression"

            if len(sc_work) > settings.max_scatter_points:
                sc_work = sc_work.sample(settings.max_scatter_points, random_state=42)

            if len(sc_work) >= 3:
                xv = sc_work["x"].values.astype(float)
                yv = sc_work["y"].values.astype(float)
                if np.std(xv) > 1e-12 and np.std(yv) > 1e-12:
                    sl, ic, rv, pv, _ = stats.linregress(xv, yv)
                else:
                    sl, ic, rv, pv = 0.0, float(np.mean(yv)), 0.0, 1.0
                x_line = np.linspace(float(np.min(xv)), float(np.max(xv)), 40)
                y_line = sl * x_line + ic
                scatter_payload = {
                    "x_col": sx,
                    "y_col": sy,
                    "note": scatter_aggregated_note,
                    "x": np.round(xv, 3).tolist(),
                    "y": np.round(yv, 3).tolist(),
                    "segment": sc_work["seg"].tolist(),
                    "regression": {
                        "x_line": np.round(x_line, 4).tolist(),
                        "y_line": np.round(y_line, 4).tolist(),
                        "slope": round(float(sl), 4),
                        "intercept": round(float(ic), 4),
                        "r_squared": round(float(rv ** 2), 3),
                        "r": round(float(rv), 3),
                        "p_value": float(pv),
                    },
                }

            # Feature Driver Analysis (Random Forest + Mutual Info)
            drv_target = "Pass Rate" if (has_status and resolved_mode in ("pass_rate", "fail_rate") and "Pass Rate" in active_rel_cols) else (
                metric_col if (metric_col and metric_col in active_rel_cols) else active_rel_cols[-1]
            )
            feat_cols = [c for c in active_rel_cols if c != drv_target and {c, drv_target} != {"Pass Rate", "Failure Rate"}]
            if feat_cols:
                drv_df = rel_df[feat_cols + [drv_target]].dropna()
                if len(drv_df) > settings.max_driver_sample:
                    drv_df = drv_df.sample(settings.max_driver_sample, random_state=42)
                if len(drv_df) >= 15:
                    X = drv_df[feat_cols].values.astype(float)
                    y = drv_df[drv_target].values.astype(float)
                    mi = mutual_info_regression(X, y, random_state=42)
                    rf = RandomForestRegressor(n_estimators=80, max_depth=8, random_state=42, n_jobs=-1)
                    rf.fit(X, y)
                    X_sc = StandardScaler().fit_transform(X)
                    y_sc = (y - np.mean(y)) / (np.std(y) + 1e-9)
                    ridge = Ridge(alpha=1.0).fit(X_sc, y_sc)
                    mi_sum = float(np.sum(mi)) or 1.0
                    for idx, f in enumerate(feat_cols):
                        drivers.append({
                            "feature": f,
                            "rf_importance": round(float(rf.feature_importances_[idx]) * 100.0, 2),
                            "mutual_info_pct": round(float(mi[idx]) / mi_sum * 100.0, 2),
                            "linear_beta": round(float(ridge.coef_[idx]), 3),
                            "correlation": round(float(cmat.loc[f, drv_target]), 3),
                        })
                    drivers.sort(key=lambda d: d["rf_importance"], reverse=True)
        else:
            rel_available = False

    strongest_pair = next((p for p in top_pairs if not p["is_trivial"]), top_pairs[0] if top_pairs else None)

    # ==================== 3. TREND BY SEGMENT ====================
    segment_trends: Optional[Dict[str, Any]] = None
    if date_col:
        dt_work = work_seg.dropna(subset=[date_col]).copy()
        if len(dt_work) >= 4:
            dt_work["_tb"] = _format_bucket_labels(dt_work[date_col], granularity)
            # Sort period labels chronologically using min timestamp per bucket
            bucket_order = (
                dt_work.groupby("_tb")[date_col].min().sort_values().index.tolist()
            )
            series_by_seg = []
            for seg in top_segs[:6]:
                sub_s = dt_work[dt_work[segment_col] == seg]
                vals_out: List[Optional[float]] = []
                for b in bucket_order:
                    sb = sub_s[sub_s["_tb"] == b]
                    if sb.empty:
                        vals_out.append(None)
                    elif resolved_mode == "pass_rate" and has_status:
                        vst = sb["_is_pass"].dropna()
                        vals_out.append(round(float(vst.mean() * 100.0), 2) if len(vst) else None)
                    elif resolved_mode == "fail_rate" and has_status:
                        vst = sb["_is_pass"].dropna()
                        vals_out.append(round((1.0 - float(vst.mean())) * 100.0, 2) if len(vst) else None)
                    elif resolved_mode == "sum_value" and metric_col and not unit_warning:
                        vv = sb[metric_col].dropna()
                        vals_out.append(round(float(vv.sum()), 2) if len(vv) else None)
                    elif resolved_mode == "avg_value" and metric_col and not unit_warning:
                        vv = sb[metric_col].dropna()
                        vals_out.append(round(float(vv.mean()), 3) if len(vv) else None)
                    else:
                        vals_out.append(float(len(sb)))
                series_by_seg.append({"segment": seg, "values": vals_out})

            segment_trends = {
                "periods": bucket_order,
                "series": series_by_seg,
            }

    # ==================== 4. SEGMENT DISTRIBUTION DONUT ====================
    palette = ["#2563EB", "#0D9488", "#7C3AED", "#F59E0B", "#E11D48", "#0284C7", "#64748B"]
    donut = {
        "center_value": f"{len(segment_rows)}",
        "center_label": "Segments",
        "slices": [
            {
                "segment": r["segment"],
                "count": r["count"],
                "share_pct": r["share_pct"],
                "color": palette[i % len(palette)],
            }
            for i, r in enumerate(segment_rows[:7])
        ],
    }

    # ==================== 5. EXPLAINABLE INSIGHTS & RECOMMENDATIONS ====================
    insights: List[str] = []
    actions: List[str] = []

    is_pct = resolved_mode in ("pass_rate", "fail_rate")
    unit_sfx = "%" if is_pct else ""
    mode_label = {
        "pass_rate": "Pass Rate",
        "fail_rate": "Failure Rate",
        "avg_value": f"Avg {metric_col}",
        "sum_value": f"Total {metric_col}",
        "count": "Record Count",
    }.get(resolved_mode, "Metric")

    if len(segment_rows) >= 2:
        gap = abs(best_seg["primary_score"] - worst_seg["primary_score"])
        rel_gap = (gap / (abs(worst_seg["primary_score"]) + 1e-9)) * 100.0 if not is_pct else gap
        sig_p = chi2_p if is_pct else anova_p
        sig_note = f" (p = {sig_p:.4g})" if sig_p is not None else ""
        insights.append(
            f"'{best_seg['segment']}' leads {mode_label} at {best_seg['primary_score']:,.2f}{unit_sfx}, outperforming '{worst_seg['segment']}' ({worst_seg['primary_score']:,.2f}{unit_sfx}) by {gap:,.2f}{unit_sfx}{sig_note}."
        )
        actions.append(f"Investigate '{worst_seg['segment']}' for root causes behind lower {mode_label} ({worst_seg['primary_score']:,.2f}{unit_sfx}).")
        actions.append(f"Benchmark and replicate best practices from top-performing segment '{best_seg['segment']}'.")

    if strongest_pair:
        strength = "Strong" if strongest_pair["abs_correlation"] >= 0.6 else ("Moderate" if strongest_pair["abs_correlation"] >= 0.35 else "Weak")
        direction = "positive" if strongest_pair["correlation"] >= 0 else "negative"
        insights.append(
            f"{strength} {direction} {method_clean} correlation ({strongest_pair['correlation']:+.2f}) between {strongest_pair['var_a']} and {strongest_pair['var_b']}."
        )
        if strongest_pair["abs_correlation"] >= 0.45:
            actions.append(f"Monitor {strongest_pair['var_a']} as a leading indicator of {strongest_pair['var_b']}.")

    if drivers:
        insights.append(
            f"Top ML feature driver: '{drivers[0]['feature']}' explains {drivers[0]['rf_importance']}% Random Forest importance (β = {drivers[0]['linear_beta']:+.2f})."
        )

    if sig_p is not None if "sig_p" in locals() else False:
        pass
    elif anova_p is not None:
        insights.append(
            f"ANOVA confirms {'statistically significant' if anova_p < 0.05 else 'no statistically significant'} mean variance across segments (p = {anova_p:.4g})."
        )

    if unit_warning:
        insights.append(unit_warning)

    if not actions:
        actions.append("Continue monitoring segment KPIs and relationship stability across incoming data.")

    # ==================== 6. OPTIONAL SEGMENT DRILL-DOWN ====================
    drilldown = None
    if drilldown_segment is not None and str(drilldown_segment) != "":
        d_sub = work_seg[work_seg[segment_col] == str(drilldown_segment)].copy()
        if not d_sub.empty:
            drop_cols = [c for c in ["_is_pass"] if c in d_sub.columns]
            clean_sub = d_sub.drop(columns=drop_cols)
            drilldown = {
                "segment": str(drilldown_segment),
                "summary": next((r for r in segment_rows if r["segment"] == str(drilldown_segment)), None),
                "records": clean_sub.head(100).to_dict(orient="records"),
                "columns": [str(c) for c in clean_sub.columns],
            }

    return sanitize_for_json({
        "config": {
            "segment_col": segment_col,
            "secondary_col": secondary_col,
            "metric_col": metric_col,
            "date_col": date_col,
            "status_col": status_col,
            "positive_value": resolved_pos_label,
            "resolved_mode": resolved_mode,
            "mode_label": mode_label,
            "is_pct": is_pct,
            "has_status": has_status,
            "corr_method": method_clean,
            "granularity": granularity,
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
            "total_segments": len(segment_rows),
            "total_records": filtered_rows,
            "best_segment": best_seg["segment"],
            "best_segment_value": best_seg["primary_score"],
            "worst_segment": worst_seg["segment"],
            "worst_segment_value": worst_seg["primary_score"],
            "strongest_correlation": strongest_pair["correlation"] if strongest_pair else None,
            "strongest_pair_label": f"{strongest_pair['var_a']} ↔ {strongest_pair['var_b']}" if strongest_pair else None,
            "data_health_pct": data_health_pct,
            "data_health_label": data_health_label,
        },
        "segment_comparison": segment_rows,
        "top_segments": top_segments,
        "bottom_segments": bottom_segments,
        "distributions": distributions,
        "cross_tab": cross_tab,
        "relationships": {
            "available": rel_available,
            "method": method_clean,
            "columns": rel_cols_used,
            "correlation_matrix": corr_matrix,
            "top_pairs": top_pairs[:12],
            "scatter": scatter_payload,
            "drivers": drivers,
        },
        "segment_trends": segment_trends,
        "distribution_donut": donut,
        "statistics": {
            "chi2_p_value": chi2_p,
            "anova_p_value": anova_p,
            "kruskal_p_value": kruskal_p,
        },
        "insights": insights,
        "recommended_actions": actions,
        "drilldown": drilldown,
    })
