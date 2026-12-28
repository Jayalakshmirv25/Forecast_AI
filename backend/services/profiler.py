from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from backend.state import sanitize_for_json


def auto_parse_datetimes(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Safely detect and parse string/object columns that represent dates or timestamps."""
    df = df.copy()
    parsed_cols: List[str] = []

    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            parsed_cols.append(col)
            continue

        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            non_null = df[col].dropna().astype(str).str.strip()
            if len(non_null) == 0:
                continue
            sample = non_null.head(200)
            # Heuristic: skip purely numeric strings so IDs or postal codes aren't misparsed as epoch
            numeric_like = sample.str.fullmatch(r"[-+]?\d+(\.\d+)?").mean()
            if numeric_like > 0.7:
                continue
            try:
                parsed_sample = pd.to_datetime(sample, errors="coerce", format="mixed")
            except TypeError:
                parsed_sample = pd.to_datetime(sample, errors="coerce")

            success_rate = parsed_sample.notna().mean()
            if success_rate >= 0.8:
                try:
                    full_parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
                except TypeError:
                    full_parsed = pd.to_datetime(df[col], errors="coerce")
                if full_parsed.notna().mean() >= 0.75:
                    df[col] = full_parsed
                    parsed_cols.append(col)

    return df, parsed_cols


def infer_column_roles(df: pd.DataFrame) -> Dict[str, Any]:
    """Classify columns into datetime, numeric, categorical, boolean, and ID candidates, plus smart defaults."""
    n_rows = max(len(df), 1)
    datetime_cols: List[str] = []
    numeric_cols: List[str] = []
    categorical_cols: List[str] = []
    boolean_cols: List[str] = []
    id_cols: List[str] = []
    column_details: List[Dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round(missing_count / n_rows * 100, 2)
        nunique = int(series.nunique(dropna=True))
        col_lower = str(col).lower()

        role = "categorical"
        stats: Dict[str, Any] = {}

        if pd.api.types.is_bool_dtype(series):
            role = "boolean"
            boolean_cols.append(col)
            vc = series.value_counts(dropna=True).head(5)
            stats = {"top_values": [{"value": str(k), "count": int(v)} for k, v in vc.items()]}
        elif pd.api.types.is_datetime64_any_dtype(series):
            role = "datetime"
            datetime_cols.append(col)
            valid = series.dropna()
            if len(valid) > 0:
                stats = {
                    "min": valid.min().isoformat(),
                    "max": valid.max().isoformat(),
                    "span_days": int((valid.max() - valid.min()).days),
                }
        elif pd.api.types.is_numeric_dtype(series):
            # Check if numeric column is likely an ID
            is_id_name = any(tok in col_lower for tok in ["_id", "id_", "userid", "customerid", "orderid", "accountid"]) or col_lower == "id"
            is_integer = pd.api.types.is_integer_dtype(series)
            if is_id_name and (nunique / n_rows > 0.4 or is_integer):
                role = "id"
                id_cols.append(col)
            else:
                role = "numeric"
                numeric_cols.append(col)

            valid = series.dropna().astype(float)
            if len(valid) > 0:
                hist_counts, hist_edges = np.histogram(valid, bins=min(15, max(5, min(nunique, 15))))
                stats = {
                    "mean": float(valid.mean()),
                    "std": float(valid.std()) if len(valid) > 1 else 0.0,
                    "min": float(valid.min()),
                    "q25": float(valid.quantile(0.25)),
                    "median": float(valid.median()),
                    "q75": float(valid.quantile(0.75)),
                    "max": float(valid.max()),
                    "sum": float(valid.sum()),
                    "skew": float(valid.skew()) if len(valid) > 2 else 0.0,
                    "histogram": {
                        "counts": hist_counts.tolist(),
                        "edges": [round(float(e), 4) for e in hist_edges.tolist()],
                    },
                }
        else:
            is_id_name = any(tok in col_lower for tok in ["_id", "id_", "uuid", "email", "customer", "user", "account"]) or col_lower == "id"
            if is_id_name or (nunique / n_rows > 0.85 and nunique > 20):
                role = "id"
                id_cols.append(col)
                # Could still be a valid cohort entity ID even if categorical
            else:
                role = "categorical"
                categorical_cols.append(col)

            vc = series.dropna().astype(str).value_counts().head(8)
            stats = {
                "top_values": [{"value": str(k), "count": int(v)} for k, v in vc.items()]
            }

        column_details.append({
            "name": str(col),
            "dtype": str(series.dtype),
            "role": role,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": nunique,
            "stats": stats,
        })

    # Smart dynamic recommendations for UI auto-selection (prefer outcome KPIs by variance/name over cost/id-like metrics)
    entity_candidates = id_cols + [c for c in categorical_cols if df[c].nunique() > 5]

    def _target_priority(col_name: str) -> tuple:
        cl = col_name.lower()
        is_outcome = any(k in cl for k in ["revenue", "sales", "profit", "mrr", "arr", "target", "amount", "price", "value", "score", "churn"])
        std_val = float(pd.to_numeric(df[col_name], errors="coerce").std() or 0.0)
        return (1 if is_outcome else 0, std_val)

    ranked_numeric = sorted(numeric_cols, key=_target_priority, reverse=True)
    recommended = {
        "datetime_col": datetime_cols[0] if datetime_cols else None,
        "target_col": ranked_numeric[0] if ranked_numeric else (categorical_cols[0] if categorical_cols else None),
        "segment_col": categorical_cols[0] if categorical_cols else (boolean_cols[0] if boolean_cols else None),
        "entity_col": entity_candidates[0] if entity_candidates else None,
        "multivariate_cols": ranked_numeric[:min(4, len(ranked_numeric))],
    }

    total_cells = int(df.shape[0] * max(df.shape[1], 1))
    total_missing = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    completeness = round((1.0 - total_missing / max(total_cells, 1)) * 100, 2)
    uniqueness = round((1.0 - duplicate_rows / n_rows) * 100, 2)
    quality_score = round(0.7 * completeness + 0.3 * uniqueness, 1)

    return sanitize_for_json({
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 3),
        "missing_cells": total_missing,
        "completeness_pct": completeness,
        "duplicate_rows": duplicate_rows,
        "quality_score": quality_score,
        "roles": {
            "datetime": datetime_cols,
            "numeric": numeric_cols,
            "categorical": categorical_cols,
            "boolean": boolean_cols,
            "id": id_cols,
        },
        "recommended": recommended,
        "column_details": column_details,
    })
