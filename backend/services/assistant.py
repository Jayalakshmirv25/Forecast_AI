from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pandas as pd
from scipy import stats

from backend.config import settings
from backend.services.analytics import (
    compute_cohort_evaluation,
    compute_relationship_performance,
    compute_segment_comparison,
    compute_trends_and_anomalies,
)
from backend.services.modeling import forecast_multivariate, forecast_univariate
from backend.state import DatasetEntry, sanitize_for_json


def _resolve_col(candidate: Optional[str], columns: List[str]) -> Optional[str]:
    """Case-insensitive, whitespace/underscore-tolerant column resolver."""
    if not candidate:
        return None
    cand = str(candidate).strip()
    if cand in columns:
        return cand
    c_low = cand.lower()
    for col in columns:
        if col.lower() == c_low:
            return col
    c_norm = re.sub(r"[\s_\-]+", "", c_low)
    for col in columns:
        if re.sub(r"[\s_\-]+", "", col.lower()) == c_norm:
            return col
    return None


def _fmt_number(val: Any, col_name: str = "") -> str:
    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
        return "N/A"
    try:
        v = float(val)
    except Exception:
        return str(val)
    name_low = col_name.lower()
    is_pct = any(k in name_low for k in ["rate", "pct", "percent", "ratio", "margin", "yield", "accuracy"])
    is_curr = any(k in name_low for k in ["revenue", "sales", "price", "cost", "profit", "ltv", "arr", "mrr", "amount", "spend", "budget"])
    if is_pct:
        return f"{v:,.1f}%"
    if is_curr:
        if abs(v) >= 1_000_000:
            return f"${v:,.0f}"
        return f"${v:,.2f}" if abs(v) < 1000 else f"${v:,.0f}"
    if abs(v - round(v)) < 1e-6:
        return f"{int(round(v)):,}"
    return f"{v:,.2f}"


def _build_dataset_context(entry: DatasetEntry) -> str:
    """Build a compact, accurate schema + summary + sample snapshot for Ollama."""
    prof = entry.profile
    roles = prof["roles"]
    lines = [
        f"Dataset: {entry.name} ({prof['rows']} rows x {prof['columns']} cols, quality={prof['quality_score']}/100, completeness={prof['completeness_pct']}%, duplicates={prof['duplicate_rows']})",
        f"Datetime columns: {roles['datetime']}",
        f"Numeric columns: {roles['numeric']}",
        f"Categorical columns: {roles['categorical']}",
        f"ID columns: {roles['id']}",
        "Column details:",
    ]
    for c in prof["column_details"]:
        st = c.get("stats", {})
        if c["role"] == "numeric" and "mean" in st:
            lines.append(
                f"  - {c['name']} (numeric, missing={c['missing_pct']}%): "
                f"min={st['min']:.2f}, max={st['max']:.2f}, mean={st['mean']:.2f}, median={st['median']:.2f}, sum={st['sum']:.2f}"
            )
        elif c["role"] in ("categorical", "boolean") and "top_values" in st:
            tops = ", ".join(f"{t['value']}({t['count']})" for t in st["top_values"][:6])
            lines.append(f"  - {c['name']} ({c['role']}, {c['unique_count']} unique): [{tops}]")
        elif c["role"] == "datetime" and "min" in st:
            lines.append(f"  - {c['name']} (datetime): {st['min'][:10]} to {st['max'][:10]} ({st['span_days']} days)")
        else:
            lines.append(f"  - {c['name']} ({c['role']}, {c['unique_count']} unique)")

    # Include 3 real sample rows for format awareness
    sample_rows = sanitize_for_json(entry.df.head(3).to_dict(orient="records"))
    lines.append(f"Sample rows: {json.dumps(sample_rows)}")
    return "\n".join(lines)


def generate_dynamic_suggestions(entry: DatasetEntry) -> List[Dict[str, str]]:
    """Dynamically synthesize starter prompts tailored to the active dataset's actual columns."""
    prof = entry.profile
    roles = prof["roles"]
    rec = prof["recommended"]

    num_cols = roles["numeric"]
    cat_cols = roles["categorical"]
    dt_cols = roles["datetime"]
    ent_col = rec.get("entity_col")

    target = rec.get("target_col") or (num_cols[0] if num_cols else None)
    seg = rec.get("segment_col") or (cat_cols[0] if cat_cols else None)
    dt = rec.get("datetime_col") or (dt_cols[0] if dt_cols else None)

    prompts: List[Dict[str, str]] = []

    if dt and target:
        prompts.append({
            "title": f"{target} by month",
            "tag": "Trend",
            "prompt": f"Show me total {target} by month over {dt}",
        })
    if seg and target:
        prompts.append({
            "title": f"Compare by {seg}",
            "tag": "Segment",
            "prompt": f"Which {seg} has the highest {target}? Compare all segments.",
        })
    if dt and target:
        prompts.append({
            "title": f"Anomalies in {target}",
            "tag": "Anomaly",
            "prompt": f"Detect anomalies and spikes in {target} over {dt}",
        })
    if len(num_cols) >= 2 and target:
        prompts.append({
            "title": f"Drivers of {target}",
            "tag": "Drivers",
            "prompt": f"What factors are most correlated with {target}?",
        })
    if ent_col and dt:
        prompts.append({
            "title": f"{ent_col} retention",
            "tag": "Cohort",
            "prompt": f"Evaluate monthly cohort retention for {ent_col} using {dt}",
        })
    if dt and target:
        prompts.append({
            "title": f"Forecast {target}",
            "tag": "Forecast",
            "prompt": f"Forecast {target} for the next 14 periods over {dt}",
        })
    if not prompts:
        prompts.append({
            "title": f"Summarize {entry.name}",
            "tag": "Overview",
            "prompt": f"Give me a clear summary of key findings in {entry.name}",
        })

    return sanitize_for_json(prompts[:6])


async def list_ollama_models(base_url: Optional[str] = None) -> Dict[str, Any]:
    """Discover all LLM models installed in the local Ollama instance."""
    primary = (base_url or settings.ollama_base_url).strip().rstrip("/")
    candidates = [primary]
    if "127.0.0.1" in primary:
        candidates.append(primary.replace("127.0.0.1", "localhost"))
    elif "localhost" in primary:
        candidates.append(primary.replace("localhost", "127.0.0.1"))

    last_err = ""
    for clean_url in candidates:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(f"{clean_url}/api/tags")
                resp.raise_for_status()
                payload = resp.json()
            models = []
            for m in payload.get("models", []):
                details = m.get("details") or {}
                size_bytes = m.get("size") or 0
                models.append({
                    "name": m.get("name") or m.get("model"),
                    "family": details.get("family") or "",
                    "parameter_size": details.get("parameter_size") or "",
                    "quantization_level": details.get("quantization_level") or "",
                    "size_gb": round(size_bytes / (1024 ** 3), 2) if size_bytes else None,
                })
            return sanitize_for_json({
                "available": True,
                "base_url": clean_url,
                "models": models,
            })
        except Exception as exc:
            last_err = str(exc)

    return sanitize_for_json({
        "available": False,
        "base_url": primary,
        "models": [],
        "error": last_err,
    })


def _extract_json_obj(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.MULTILINE).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


async def _ollama_plan_analysis(
    ollama_url: str,
    model: str,
    entry: DatasetEntry,
    prompt: str,
    history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Ask Ollama to produce a structured JSON pandas analysis plan grounded in the actual schema."""
    ctx = _build_dataset_context(entry)
    sys_msg = (
        "You are a senior data scientist query planner. "
        "Given the dataset schema and user question, return ONLY a valid JSON object specifying how to compute the answer with pandas.\n"
        "Use ONLY exact column names from the schema below (or null).\n"
        "JSON schema:\n"
        "{\n"
        '  "operation": "timeseries" | "groupby" | "compare_segments" | "correlation" | "distribution" | "anomalies" | "cohort" | "forecast" | "summary" | "direct_qa",\n'
        '  "date_col": string or null,\n'
        '  "date_freq": "D" | "W" | "ME" | "QE" | "YE",\n'
        '  "filter_year": integer or null,\n'
        '  "group_col": string or null,\n'
        '  "metric_col": string or null,\n'
        '  "metric_cols": array of strings,\n'
        '  "agg": "sum" | "mean" | "median" | "count" | "min" | "max" | "nunique",\n'
        '  "sort_dir": "desc" | "asc",\n'
        '  "limit": integer (3 to 30),\n'
        '  "filter_col": string or null,\n'
        '  "filter_op": "eq" | "neq" | "gt" | "gte" | "lt" | "lte" | "contains" | null,\n'
        '  "filter_val": string or number or null,\n'
        '  "chart_type": "area" | "line" | "bar" | "scatter" | "pie" | "none",\n'
        '  "headline_label": short string (2-4 words),\n'
        '  "horizon": integer (2 to 60),\n'
        '  "followups": array of 3 short follow-up question strings\n'
        "}\n"
        "Rules:\n"
        "- For questions over time/monthly/weekly/daily/yearly trend -> operation=\"timeseries\", chart_type=\"area\".\n"
        "- For \"which X had highest/lowest/best/worst\" or \"breakdown by X\" -> operation=\"groupby\", chart_type=\"bar\".\n"
        "- For anomalies/outliers/spikes/drops -> operation=\"anomalies\".\n"
        "- For correlations/relationships/drivers -> operation=\"correlation\".\n"
        "- For cohorts/retention/churn -> operation=\"cohort\".\n"
        "- For forecast/predict/future -> operation=\"forecast\".\n"
        "- For distribution/histogram -> operation=\"distribution\".\n"
        "- For single-fact questions -> operation=\"direct_qa\".\n"
        "- Output JSON ONLY.\n\n"
        f"{ctx}"
    )

    msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_msg}]
    for h in (history or [])[-4:]:
        if h.get("role") in ("user", "assistant") and h.get("content"):
            msgs.append({"role": h["role"], "content": str(h["content"])[:500]})
    msgs.append({"role": "user", "content": prompt})

    try:
        async with httpx.AsyncClient(timeout=settings.ollama_timeout_sec) as client:
            resp = await client.post(
                f"{ollama_url}/api/chat",
                json={
                    "model": model,
                    "messages": msgs,
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
            )
            resp.raise_for_status()
            raw = ((resp.json().get("message") or {}).get("content") or "").strip()
            plan = _extract_json_obj(raw)
            return plan, None
    except Exception as exc:
        return None, str(exc)


def _apply_safe_filter(df: pd.DataFrame, col: Optional[str], op: Optional[str], val: Any) -> Tuple[pd.DataFrame, Optional[str]]:
    if not col or not op or val is None or col not in df.columns:
        return df, None
    try:
        s = df[col]
        if op == "eq":
            if pd.api.types.is_numeric_dtype(s):
                out = df[pd.to_numeric(s, errors="coerce") == float(val)]
            else:
                out = df[s.astype(str).str.lower() == str(val).strip().lower()]
        elif op == "neq":
            if pd.api.types.is_numeric_dtype(s):
                out = df[pd.to_numeric(s, errors="coerce") != float(val)]
            else:
                out = df[s.astype(str).str.lower() != str(val).strip().lower()]
        elif op == "contains":
            out = df[s.astype(str).str.contains(str(val), case=False, na=False)]
        elif op in ("gt", "gte", "lt", "lte"):
            num_s = pd.to_numeric(s, errors="coerce")
            num_v = float(val)
            if op == "gt":
                out = df[num_s > num_v]
            elif op == "gte":
                out = df[num_s >= num_v]
            elif op == "lt":
                out = df[num_s < num_v]
            else:
                out = df[num_s <= num_v]
        else:
            return df, None
        if len(out) == 0:
            return df, None
        return out, f"{col} {op} {val}"
    except Exception:
        return df, None


def _build_default_followups(entry: DatasetEntry, op: str, metric: Optional[str], group: Optional[str]) -> List[str]:
    roles = entry.profile["roles"]
    cats = roles["categorical"]
    nums = roles["numeric"]
    dts = roles["datetime"]
    followups: List[str] = []

    other_cats = [c for c in cats if c != group]
    if other_cats and metric:
        followups.append(f"Breakdown by {other_cats[0]}")
    elif cats and metric and op != "groupby":
        followups.append(f"Breakdown by {cats[0]}")

    if dts and metric and op != "timeseries":
        followups.append(f"Show {metric} trend over time")
    elif dts and op == "timeseries":
        followups.append("Compare with previous period")

    if len(nums) >= 2 and op != "correlation":
        followups.append(f"Top drivers of {metric or nums[0]}")

    if dts and metric and op != "anomalies":
        followups.append(f"Detect anomalies in {metric}")

    return followups[:3]


def _execute_analysis_plan(entry: DatasetEntry, prompt: str, plan: Dict[str, Any]) -> Dict[str, Any]:
    """Execute a validated Ollama JSON plan purely in pandas/scipy/sklearn — zero DuckDB, zero eval."""
    df_raw = entry.df
    prof = entry.profile
    roles = prof["roles"]
    rec = prof["recommended"]
    all_cols = list(df_raw.columns)
    num_cols = roles["numeric"]
    cat_cols = roles["categorical"]
    dt_cols = roles["datetime"]

    op = str(plan.get("operation") or "summary").strip().lower()
    date_col = _resolve_col(plan.get("date_col"), dt_cols) or _resolve_col(plan.get("date_col"), all_cols) or rec.get("datetime_col")
    group_col = _resolve_col(plan.get("group_col"), cat_cols) or _resolve_col(plan.get("group_col"), all_cols) or rec.get("segment_col")
    metric_col = _resolve_col(plan.get("metric_col"), num_cols) or _resolve_col(plan.get("metric_col"), all_cols) or rec.get("target_col")
    filter_col = _resolve_col(plan.get("filter_col"), all_cols)

    metric_cols: List[str] = []
    if isinstance(plan.get("metric_cols"), list):
        for mc in plan["metric_cols"]:
            r = _resolve_col(mc, num_cols)
            if r and r not in metric_cols:
                metric_cols.append(r)

    agg = str(plan.get("agg") or "sum").lower()
    if agg not in ("sum", "mean", "median", "count", "min", "max", "nunique"):
        agg = "sum"
    sort_dir = str(plan.get("sort_dir") or "desc").lower()
    ascending = sort_dir == "asc"
    try:
        limit = max(3, min(30, int(plan.get("limit") or 12)))
    except Exception:
        limit = 12
    try:
        horizon = max(2, min(60, int(plan.get("horizon") or 14)))
    except Exception:
        horizon = 14

    raw_freq = str(plan.get("date_freq") or "ME").upper()
    freq_map = {"D": "D", "DAILY": "D", "W": "W", "WEEKLY": "W", "M": "ME", "ME": "ME", "MONTHLY": "ME", "Q": "QE", "QE": "QE", "QUARTERLY": "QE", "Y": "YE", "YE": "YE", "YEARLY": "YE"}
    pd_freq = freq_map.get(raw_freq, "ME")
    short_freq = {"D": "D", "W": "W", "ME": "M", "QE": "Q", "YE": "Y"}.get(pd_freq, "M")

    chart_type = str(plan.get("chart_type") or "bar").lower()
    headline_label = str(plan.get("headline_label") or "").strip()

    # Apply safe filter if provided
    df, applied_filter = _apply_safe_filter(df_raw, filter_col, plan.get("filter_op"), plan.get("filter_val"))

    # Optional year filter on datetime column
    filter_year = plan.get("filter_year")
    if filter_year and date_col and date_col in df.columns:
        try:
            yr = int(filter_year)
            dts_tmp = pd.to_datetime(df[date_col], errors="coerce")
            sub = df[dts_tmp.dt.year == yr]
            if len(sub) > 0:
                df = sub
                applied_filter = f"{applied_filter}, year={yr}" if applied_filter else f"year={yr}"
        except Exception:
            pass

    plan_followups = [str(f).strip() for f in (plan.get("followups") or []) if str(f).strip()][:3]
    followups = plan_followups if len(plan_followups) >= 2 else _build_default_followups(entry, op, metric_col, group_col)

    # ── 1. Time Series ──────────────────────────────────────────────
    if op == "timeseries" and date_col and metric_col and metric_col in num_cols:
        work = df[[date_col, metric_col]].copy()
        work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
        work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
        work = work.dropna()
        if not work.empty:
            grouped = work.set_index(date_col)[metric_col].resample(pd_freq)
            if agg == "mean":
                ts = grouped.mean()
            elif agg == "median":
                ts = grouped.median()
            elif agg == "count":
                ts = grouped.count()
            elif agg == "min":
                ts = grouped.min()
            elif agg == "max":
                ts = grouped.max()
            elif agg == "nunique":
                ts = grouped.nunique()
            else:
                ts = grouped.sum()
            ts = ts.dropna()
            if pd_freq == "ME":
                labels = [d.strftime("%b %Y") if ts.index.year.nunique() > 1 else d.strftime("%b") for d in ts.index]
            elif pd_freq == "QE":
                labels = [f"Q{((d.month - 1) // 3) + 1} {d.year}" for d in ts.index]
            elif pd_freq == "YE":
                labels = [str(d.year) for d in ts.index]
            else:
                labels = [d.strftime("%Y-%m-%d") for d in ts.index]

            vals = [round(float(v), 2) for v in ts.values]
            headline_val = float(ts.sum()) if agg == "sum" else float(ts.mean())
            delta_pct = None
            delta_label = None
            if len(vals) >= 4:
                half = len(vals) // 2
                prev_sum = sum(vals[:half])
                curr_sum = sum(vals[half:])
                if abs(prev_sum) > 1e-9:
                    delta_pct = round((curr_sum - prev_sum) / abs(prev_sum) * 100.0, 1)
                    delta_label = "vs prior half"
            elif len(vals) >= 2 and abs(vals[0]) > 1e-9:
                delta_pct = round((vals[-1] - vals[0]) / abs(vals[0]) * 100.0, 1)
                delta_label = f"vs {labels[0]}"

            kpi_title = headline_label or f"{agg.title()} {metric_col}"
            table_rows = [{"period": lbl, metric_col: v} for lbl, v in zip(labels, vals)]
            peak_idx = int(np.argmax(vals)) if vals else 0
            low_idx = int(np.argmin(vals)) if vals else 0
            return {
                "mode": "timeseries",
                "kpi": {
                    "label": kpi_title,
                    "value": round(headline_val, 2),
                    "formatted": _fmt_number(headline_val, metric_col),
                    "delta_pct": delta_pct,
                    "delta_label": delta_label,
                },
                "chart": {
                    "type": "area" if chart_type in ("area", "none") else chart_type,
                    "title": f"{kpi_title} ({short_freq})",
                    "x_label": date_col,
                    "y_label": metric_col,
                    "x": labels,
                    "y": vals,
                },
                "table": table_rows,
                "suggestions": followups,
                "facts": {
                    "operation": "timeseries",
                    "metric": metric_col,
                    "agg": agg,
                    "granularity": short_freq,
                    "filter": applied_filter,
                    "periods": len(vals),
                    "headline_value": _fmt_number(headline_val, metric_col),
                    "delta_pct": delta_pct,
                    "peak": {"period": labels[peak_idx], "value": vals[peak_idx]} if vals else None,
                    "low": {"period": labels[low_idx], "value": vals[low_idx]} if vals else None,
                    "series_tail": table_rows[-6:],
                },
            }

    # ── 2. Groupby / Segment Comparison / Top-Bottom ────────────────
    if op in ("groupby", "compare_segments") and group_col and (metric_col or agg == "count"):
        if agg == "count" or not metric_col or metric_col not in num_cols:
            g = df.groupby(group_col, dropna=False).size().reset_index(name="count")
            val_col = "count"
        else:
            work = df[[group_col, metric_col]].copy()
            work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
            work = work.dropna(subset=[metric_col])
            g = work.groupby(group_col, dropna=False)[metric_col].agg(agg).reset_index()
            val_col = metric_col

        g = g.sort_values(val_col, ascending=ascending).head(limit)
        labels = g[group_col].astype(str).tolist()
        vals = [round(float(v), 2) for v in g[val_col].tolist()]
        total_v = float(sum(vals)) if agg in ("sum", "count") else float(np.mean(vals)) if vals else 0.0
        leader_label = labels[0] if labels else "N/A"
        leader_val = vals[0] if vals else 0.0
        delta_pct = None
        delta_label = None
        if len(vals) >= 2 and abs(vals[-1]) > 1e-9 and vals[0] != vals[-1]:
            if agg in ("sum", "count") and total_v > 0:
                delta_pct = round(leader_val / total_v * 100.0, 1)
                delta_label = f"share ({leader_label})"
            else:
                avg_other = float(np.mean(vals[1:]))
                if abs(avg_other) > 1e-9:
                    delta_pct = round((leader_val - avg_other) / abs(avg_other) * 100.0, 1)
                    delta_label = "vs peers avg"

        # Optional ANOVA check
        anova_p = None
        if val_col != "count" and len(labels) >= 2:
            try:
                groups_data = [
                    pd.to_numeric(df[df[group_col].astype(str) == lbl][metric_col], errors="coerce").dropna().values
                    for lbl in labels[:10]
                ]
                groups_data = [arr for arr in groups_data if len(arr) >= 2]
                if len(groups_data) >= 2:
                    _, p_val = stats.f_oneway(*groups_data)
                    if not np.isnan(p_val):
                        anova_p = round(float(p_val), 4)
            except Exception:
                pass

        kpi_title = headline_label or (f"Top {group_col}" if not ascending else f"Lowest {group_col}")
        table_rows = [
            {group_col: lbl, f"{agg}_{val_col}" if val_col != "count" else "count": v}
            for lbl, v in zip(labels, vals)
        ]
        return {
            "mode": "groupby",
            "kpi": {
                "label": kpi_title,
                "value": leader_val,
                "formatted": f"{leader_label} · {_fmt_number(leader_val, val_col)}",
                "delta_pct": delta_pct,
                "delta_label": delta_label,
            },
            "chart": {
                "type": chart_type if chart_type in ("bar", "pie", "line") else "bar",
                "title": f"{val_col} ({agg}) by {group_col}",
                "x_label": group_col,
                "y_label": val_col,
                "x": labels,
                "y": vals,
            },
            "table": table_rows,
            "suggestions": followups,
            "facts": {
                "operation": op,
                "group_col": group_col,
                "metric": val_col,
                "agg": agg,
                "filter": applied_filter,
                "sort_dir": sort_dir,
                "leader": {"name": leader_label, "value": _fmt_number(leader_val, val_col)},
                "lowest": {"name": labels[-1], "value": _fmt_number(vals[-1], val_col)} if labels else None,
                "anova_p_value": anova_p,
                "results": table_rows[:10],
            },
        }

    # ── 3. Anomalies ────────────────────────────────────────────────
    if op == "anomalies" and date_col and metric_col and metric_col in num_cols:
        res = compute_trends_and_anomalies(df, date_col, metric_col, granularity=short_freq, agg=agg if agg in ("sum", "mean") else "sum", method="zscore")
        s = res["summary"]
        anoms = res["anomalies"][:10]
        return {
            "mode": "anomalies",
            "kpi": {
                "label": headline_label or "Anomalies Detected",
                "value": s["anomaly_count"],
                "formatted": f"{s['anomaly_count']} anomalies",
                "delta_pct": s["half_growth_pct"],
                "delta_label": "trend growth",
            },
            "chart": {
                "type": "trend_anomaly",
                "title": f"{metric_col} Trend & Anomalies ({short_freq})",
                "dates": res["dates"],
                "values": res["values"],
                "rolling_mean": res["rolling_mean"],
                "anomalies": res["anomalies"],
            },
            "table": [
                {"date": a["date"][:10], "value": round(a["value"], 2), "expected": round(a["expected"], 2), "deviation_pct": a["deviation_pct"], "direction": a["direction"]}
                for a in anoms
            ],
            "suggestions": followups,
            "facts": {
                "operation": "anomalies",
                "metric": metric_col,
                "trend_direction": s["trend_direction"],
                "anomaly_count": s["anomaly_count"],
                "points_scanned": s["points"],
                "top_anomalies": anoms[:5],
            },
        }

    # ── 4. Correlation / Drivers ────────────────────────────────────
    if op == "correlation" and len(num_cols) >= 2:
        target = metric_col if metric_col in num_cols else num_cols[-1]
        res = compute_relationship_performance(df, target_col=target, method="pearson")
        top_drv = res["drivers"][0] if res["drivers"] else None
        return {
            "mode": "correlation",
            "kpi": {
                "label": headline_label or f"Top Driver of {target}",
                "value": top_drv["rf_importance"] if top_drv else 0,
                "formatted": f"{top_drv['feature']} (r={top_drv['correlation']:+.2f})" if top_drv else "N/A",
                "delta_pct": top_drv["rf_importance"] if top_drv else None,
                "delta_label": "importance %",
            },
            "chart": {
                "type": "bar",
                "title": f"Feature Importance Driving {target} (%)",
                "x_label": "Feature",
                "y_label": "Importance %",
                "x": [d["feature"] for d in res["drivers"][:10]],
                "y": [d["rf_importance"] for d in res["drivers"][:10]],
            },
            "table": res["drivers"][:10],
            "suggestions": followups,
            "facts": {
                "operation": "correlation",
                "target": target,
                "drivers": res["drivers"][:6],
                "insights": res["insights"],
            },
        }

    # ── 5. Cohort Retention ─────────────────────────────────────────
    if op == "cohort" and date_col and rec.get("entity_col"):
        ent = rec["entity_col"]
        p_code = short_freq if short_freq in ("D", "W", "M") else "M"
        res = compute_cohort_evaluation(df, ent, date_col, metric_col if metric_col in num_cols else None, period=p_code, metric="retention")
        s = res["summary"]
        return {
            "mode": "cohort",
            "kpi": {
                "label": headline_label or "Avg P1 Retention",
                "value": s["avg_period_1_retention"] or 0,
                "formatted": f"{s['avg_period_1_retention']}%" if s["avg_period_1_retention"] is not None else "N/A",
                "delta_pct": None,
                "delta_label": f"{s['num_cohorts']} cohorts",
            },
            "chart": {
                "type": "retention_curve",
                "title": f"Average Cohort Retention ({ent})",
                "data": res["avg_retention_curve"],
            },
            "table": res["avg_retention_curve"],
            "suggestions": followups,
            "facts": {"operation": "cohort", "summary": s, "insights": res["insights"]},
        }

    # ── 6. Forecast ─────────────────────────────────────────────────
    if op == "forecast" and date_col and metric_col and metric_col in num_cols:
        if len(metric_cols) >= 2:
            vars_fc = metric_cols[:4]
            res = forecast_multivariate(df, date_col, vars_fc, horizon=horizon, freq=short_freq, model_type="var")
            multi_traces = []
            for v in res["variables"]:
                s = res["series"][v]
                hist_vals = s["history_values"][-40:]
                hist_dates = res["history_dates"][-40:]
                mv, sv = float(np.mean(hist_vals)) if hist_vals else 0.0, float(np.std(hist_vals)) or 1.0
                multi_traces.append({"name": f"{v} (Hist Z)", "dates": hist_dates, "values": [round((x - mv) / sv, 3) for x in hist_vals], "dash": "solid"})
                multi_traces.append({"name": f"{v} (Forecast Z)", "dates": res["forecast_dates"], "values": [round((x - mv) / sv, 3) for x in s["forecast_values"]], "dash": "dash"})
            return {
                "mode": "forecast",
                "kpi": {"label": "Multivariate Horizon", "value": horizon, "formatted": f"{horizon} periods", "delta_pct": None, "delta_label": f"{len(vars_fc)} variables"},
                "chart": {"type": "multi_line", "title": f"Joint Forecast ({', '.join(vars_fc)})", "traces": multi_traces},
                "table": res["forecast_table"][:12],
                "suggestions": followups,
                "facts": {"operation": "multivariate_forecast", "variables": vars_fc, "metrics": res["metrics"], "insights": res["insights"]},
            }
        res = forecast_univariate(df, date_col, metric_col, horizon=horizon, freq=short_freq, model_type="ensemble")
        fc_vals = res["forecast"]["values"]
        fc_start = fc_vals[0] if fc_vals else 0
        fc_end = fc_vals[-1] if fc_vals else 0
        d_pct = round((fc_end - fc_start) / abs(fc_start) * 100.0, 1) if abs(fc_start) > 1e-9 else None
        return {
            "mode": "forecast",
            "kpi": {
                "label": headline_label or f"Forecast {metric_col}",
                "value": round(fc_end, 2),
                "formatted": _fmt_number(fc_end, metric_col),
                "delta_pct": d_pct,
                "delta_label": f"{horizon}p projection",
            },
            "chart": {
                "type": "forecast",
                "title": f"{metric_col} — {horizon}-Period Forecast",
                "hist_dates": res["history"]["dates"][-50:],
                "hist_values": res["history"]["values"][-50:],
                "fc_dates": res["forecast"]["dates"],
                "fc_values": fc_vals,
            },
            "table": [
                {"date": d[:10], "forecast": round(v, 2), "lower": round(l, 2), "upper": round(u, 2)}
                for d, v, l, u in zip(res["forecast"]["dates"], fc_vals, res["forecast"]["lower"], res["forecast"]["upper"])
            ][:14],
            "suggestions": followups,
            "facts": {"operation": "forecast", "metric": metric_col, "horizon": horizon, "backtest": res["backtest"], "start_value": fc_start, "end_value": fc_end},
        }

    # ── 7. Distribution ─────────────────────────────────────────────
    if op == "distribution" and metric_col and metric_col in num_cols:
        vals = pd.to_numeric(df[metric_col], errors="coerce").dropna()
        counts, edges = np.histogram(vals, bins=min(15, max(5, int(np.sqrt(len(vals))))))
        labels = [f"{edges[i]:.1f}–{edges[i+1]:.1f}" for i in range(len(counts))]
        return {
            "mode": "distribution",
            "kpi": {
                "label": headline_label or f"Mean {metric_col}",
                "value": round(float(vals.mean()), 2),
                "formatted": _fmt_number(vals.mean(), metric_col),
                "delta_pct": None,
                "delta_label": f"median {_fmt_number(vals.median(), metric_col)}",
            },
            "chart": {"type": "bar", "title": f"Distribution of {metric_col}", "x_label": "Range", "y_label": "Count", "x": labels, "y": [int(c) for c in counts]},
            "table": [{"range": l, "count": int(c)} for l, c in zip(labels, counts)],
            "suggestions": followups,
            "facts": {"operation": "distribution", "metric": metric_col, "mean": float(vals.mean()), "median": float(vals.median()), "std": float(vals.std()), "min": float(vals.min()), "max": float(vals.max())},
        }

    # ── 8. Direct QA / Summary ──────────────────────────────────────
    numeric_facts: Dict[str, Any] = {}
    for c in num_cols[:6]:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s) > 0:
            numeric_facts[c] = {
                "sum": round(float(s.sum()), 2),
                "mean": round(float(s.mean()), 2),
                "median": round(float(s.median()), 2),
                "min": round(float(s.min()), 2),
                "max": round(float(s.max()), 2),
            }

    kpi = None
    chart = None
    table_rows = None
    if metric_col and metric_col in num_cols and op == "direct_qa":
        s = pd.to_numeric(df[metric_col], errors="coerce").dropna()
        v = float(getattr(s, agg)()) if agg in ("sum", "mean", "median", "min", "max") else float(len(s))
        kpi = {"label": headline_label or f"{agg.title()} {metric_col}", "value": round(v, 2), "formatted": _fmt_number(v, metric_col), "delta_pct": None, "delta_label": applied_filter}
    elif op == "summary":
        kpi = {"label": "Dataset Rows", "value": int(len(df)), "formatted": f"{len(df):,}", "delta_pct": prof["quality_score"], "delta_label": "quality / 100"}
        table_rows = [
            {
                "column": c["name"],
                "role": c["role"],
                "unique": c["unique_count"],
                "missing_pct": c["missing_pct"],
                "mean": round(c["stats"]["mean"], 2) if "mean" in c.get("stats", {}) else None,
            }
            for c in prof["column_details"][:12]
        ]

    return {
        "mode": op,
        "kpi": kpi,
        "chart": chart,
        "table": table_rows,
        "suggestions": followups,
        "facts": {
            "operation": op,
            "dataset": entry.name,
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "quality_score": prof["quality_score"],
            "filter": applied_filter,
            "numeric_summary": numeric_facts,
            "categorical_top": {
                c["name"]: c["stats"].get("top_values", [])[:5]
                for c in prof["column_details"]
                if c["role"] in ("categorical", "boolean")
            },
        },
    }


async def _ollama_synthesize_answer(
    ollama_url: str,
    model: str,
    prompt: str,
    computed: Dict[str, Any],
    history: Optional[List[Dict[str, str]]] = None,
) -> Optional[str]:
    """Use Ollama to write a crisp, natural, grounded response strictly from verified computed facts."""
    has_chart = bool(computed.get("chart"))
    style_rule = (
        "Write 1 crisp, natural lead-in sentence introducing the chart (no markdown headings, no bullet spam, no repeating the entire table)."
        if has_chart
        else "Write a direct, concise 1-3 sentence answer highlighting the exact key value(s) in bold."
    )
    sys_msg = (
        "You are Forecast AI, a concise, accurate AI data assistant. "
        "Answer the user's question using ONLY the verified facts JSON below. Never invent numbers.\n"
        f"{style_rule}\n\n"
        f"VERIFIED FACTS:\n{json.dumps(sanitize_for_json(computed.get('facts', {})), indent=2)}"
    )
    msgs: List[Dict[str, str]] = [{"role": "system", "content": sys_msg}]
    for h in (history or [])[-4:]:
        if h.get("role") in ("user", "assistant") and h.get("content"):
            msgs.append({"role": h["role"], "content": str(h["content"])[:500]})
    msgs.append({"role": "user", "content": prompt})

    try:
        async with httpx.AsyncClient(timeout=settings.ollama_timeout_sec) as client:
            resp = await client.post(
                f"{ollama_url}/api/chat",
                json={
                    "model": model,
                    "messages": msgs,
                    "stream": False,
                    "options": {"temperature": 0.15},
                },
            )
            resp.raise_for_status()
            return ((resp.json().get("message") or {}).get("content") or "").strip() or None
    except Exception:
        return None


def _factual_lead_in(computed: Dict[str, Any]) -> str:
    """Concise non-hallucinated fallback sentence if Ollama synthesis times out after planning succeeded."""
    facts = computed.get("facts") or {}
    op = facts.get("operation")
    if op == "timeseries":
        return f"Here is the {facts.get('agg', 'total')} **{facts.get('metric', '')}** by period ({facts.get('headline_value', '')})."
    if op in ("groupby", "compare_segments") and facts.get("leader"):
        l = facts["leader"]
        return f"**{l['name']}** leads with **{l['value']}** across **{facts.get('group_col', 'segments')}**."
    if op == "anomalies":
        return f"Detected **{facts.get('anomaly_count', 0)}** anomalies across **{facts.get('points_scanned', 0)}** periods for **{facts.get('metric', '')}**."
    if op == "correlation":
        return f"Here are the strongest drivers correlated with **{facts.get('target', '')}**."
    if op == "forecast":
        return f"Here is the **{facts.get('horizon', 14)}-period** forecast for **{facts.get('metric', '')}**."
    return f"Here is the live analysis computed from **{facts.get('dataset', 'your dataset')}**."


async def run_ai_assistant(
    entry: DatasetEntry,
    prompt: str,
    llm_config: Optional[Dict[str, Any]] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Ollama-Only Dynamic AI Assistant (Zero DuckDB, Zero Hardcoded Insights):
    1) Requires a local Ollama model (auto-discovers if none explicitly passed).
    2) Ollama plans a safe pandas computation from the active dataset schema.
    3) Pandas/SciPy/ML executes the plan on real data to produce verified KPIs, charts, and tables.
    4) Ollama writes a concise natural-language answer strictly grounded in the computed facts.
    """
    cfg = llm_config or {}
    ollama_url = (cfg.get("base_url") or settings.ollama_base_url).strip().rstrip("/")
    model = (cfg.get("model") or "").strip()

    if not model:
        discovered = await list_ollama_models(ollama_url)
        if not discovered.get("available") or not discovered.get("models"):
            return sanitize_for_json({
                "mode": "ollama_unavailable",
                "answer": (
                    "**Ollama is required for the dynamic AI Assistant.**\n\n"
                    f"Could not detect a running Ollama model at `{ollama_url}`. "
                    "Start Ollama locally (e.g. `ollama serve` and `ollama pull gemma3:1b`), then click the refresh icon next to the model selector."
                ),
                "kpi": None,
                "chart": None,
                "table": None,
                "suggestions": [],
                "llm_error": True,
            })
        model = discovered["models"][0]["name"]

    plan, plan_err = await _ollama_plan_analysis(ollama_url, model, entry, prompt, history=history)
    if plan_err or not plan:
        return sanitize_for_json({
            "mode": "ollama_error",
            "answer": (
                f"Could not get a valid response from Ollama model **`{model}`** at `{ollama_url}`.\n\n"
                f"Error: `{plan_err or 'Empty structured plan returned'}`"
            ),
            "kpi": None,
            "chart": None,
            "table": None,
            "suggestions": [],
            "llm_error": True,
            "llm_model": model,
        })

    computed = _execute_analysis_plan(entry, prompt, plan)
    answer = await _ollama_synthesize_answer(ollama_url, model, prompt, computed, history=history)
    llm_warning = None
    if not answer:
        answer = _factual_lead_in(computed)
        llm_warning = f"Ollama ({model}) timed out during phrasing; showing verified computed summary."

    return sanitize_for_json({
        "mode": computed["mode"],
        "answer": answer,
        "kpi": computed.get("kpi"),
        "chart": computed.get("chart"),
        "table": computed.get("table"),
        "suggestions": computed.get("suggestions", []),
        "llm_enhanced": True,
        "llm_provider": "ollama",
        "llm_model": model,
        "llm_warning": llm_warning,
    })


def generate_ai_executive_brief(entry: DatasetEntry) -> Dict[str, Any]:
    """Dynamically synthesize an executive AI brief when a dataset is loaded."""
    df = entry.df
    prof = entry.profile
    roles = prof["roles"]
    rec = prof["recommended"]

    dt_col = rec.get("datetime_col")
    target_col = rec.get("target_col")
    seg_col = rec.get("segment_col")
    num_cols = roles["numeric"]

    findings: List[Dict[str, str]] = [
        {
            "category": "Data Readiness",
            "headline": f"Quality Score {prof['quality_score']}/100 ({prof['completeness_pct']}% complete)",
            "detail": f"Detected {len(num_cols)} numeric KPIs, {len(roles['categorical'])} segment dimensions, and {len(roles['datetime'])} time columns across {prof['rows']:,} records.",
            "action_tab": "overview",
            "action_label": "Inspect Schema",
        }
    ]

    if dt_col and target_col and target_col in num_cols:
        try:
            tr = compute_trends_and_anomalies(df, dt_col, target_col, granularity="D", agg="sum", method="zscore")
            s = tr["summary"]
            findings.append({
                "category": "Trend & Anomalies",
                "headline": f"{target_col}: {s['trend_direction']} ({s['half_growth_pct']:+.1f}% growth)",
                "detail": f"Scanned {s['points']} time periods and flagged {s['anomaly_count']} statistical anomalies (R² = {s['r_squared']:.2f}).",
                "action_tab": "trends",
                "action_label": "Inspect Anomalies",
            })
        except Exception:
            pass

    if seg_col and target_col and target_col in num_cols:
        try:
            sg = compute_segment_comparison(df, seg_col, [target_col], agg="mean")
            top_row = sg["summary_rows"][0]
            sig = "Statistically significant (p < 0.05)" if sg["tests"]["is_significant"] else "Observed variance across groups"
            findings.append({
                "category": "Segment Leader",
                "headline": f"'{top_row['segment']}' leads {target_col} ({top_row['primary_share_pct']}% share)",
                "detail": f"{sig} across {len(sg['summary_rows'])} '{seg_col}' segments.",
                "action_tab": "segments",
                "action_label": "Compare Segments",
            })
        except Exception:
            pass

    if len(num_cols) >= 2 and target_col in num_cols:
        try:
            rel = compute_relationship_performance(df, target_col=target_col, method="pearson")
            if rel["drivers"]:
                top_drv = rel["drivers"][0]
                findings.append({
                    "category": "Primary Driver",
                    "headline": f"'{top_drv['feature']}' drives {target_col} ({top_drv['rf_importance']}% imp.)",
                    "detail": f"Correlation r = {top_drv['correlation']:+.3f}. Recommended for predictive modeling and multivariate forecasting.",
                    "action_tab": "forecast",
                    "action_label": "Train & Forecast",
                })
        except Exception:
            pass

    return sanitize_for_json({
        "dataset_id": entry.dataset_id,
        "dataset_name": entry.name,
        "recommended_target": target_col,
        "recommended_date": dt_col,
        "recommended_multivariate": rec.get("multivariate_cols", []),
        "findings": findings,
    })
