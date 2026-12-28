from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import duckdb
import httpx
import numpy as np
import pandas as pd

from backend.config import settings
from backend.services.analytics import (
    compute_cohort_evaluation,
    compute_relationship_performance,
    compute_segment_comparison,
    compute_trends_and_anomalies,
)
from backend.services.modeling import forecast_multivariate, forecast_univariate
from backend.state import DatasetEntry, sanitize_for_json


def _try_run_duckdb_sql(df: pd.DataFrame, sql: str) -> Optional[pd.DataFrame]:
    """Run read-only analytical SQL directly against the active dataset DataFrame via DuckDB."""
    q = sql.strip().rstrip(";")
    first = q.split()[0].lower() if q else ""
    if first not in ("select", "with"):
        return None
    con = duckdb.connect(":memory:")
    try:
        con.register("data", df)
        con.register("dataset", df)
        return con.execute(q).fetchdf()
    finally:
        con.close()


def _build_dataset_context_summary(entry: DatasetEntry) -> str:
    prof = entry.profile
    roles = prof["roles"]
    lines = [
        f"Dataset Name: {entry.name} ({prof['rows']} rows x {prof['columns']} columns, quality score {prof['quality_score']}/100)",
        f"Table name for DuckDB SQL: data",
        f"Datetime columns: {roles['datetime']}",
        f"Numeric columns: {roles['numeric']}",
        f"Categorical columns: {roles['categorical']}",
        f"ID columns: {roles['id']}",
        "Column stats:",
    ]
    for c in prof["column_details"]:
        st = c.get("stats", {})
        if c["role"] == "numeric" and "mean" in st:
            lines.append(
                f"  - {c['name']} (numeric, dtype={c['dtype']}, missing={c['missing_pct']}%): "
                f"mean={st['mean']:.2f}, std={st['std']:.2f}, min={st['min']:.2f}, max={st['max']:.2f}, sum={st['sum']:.2f}"
            )
        elif c["role"] in ("categorical", "boolean") and "top_values" in st:
            tops = ", ".join(f"{t['value']}({t['count']})" for t in st["top_values"][:5])
            lines.append(f"  - {c['name']} ({c['role']}, {c['unique_count']} unique): top=[{tops}]")
        elif c["role"] == "datetime" and "min" in st:
            lines.append(f"  - {c['name']} (datetime): {st['min'][:10]} to {st['max'][:10]} ({st['span_days']} days)")
        else:
            lines.append(f"  - {c['name']} ({c['role']}, {c['unique_count']} unique)")
    return "\n".join(lines)


def _match_columns_in_query(query_lower: str, columns: List[str]) -> List[str]:
    """Return all columns explicitly mentioned in the user query (ordered by appearance/specificity)."""
    found: List[str] = []
    for col in sorted(columns, key=len, reverse=True):
        c_low = col.lower()
        if c_low in query_lower or c_low.replace("_", " ") in query_lower:
            if col not in found:
                found.append(col)
    return found


def _parse_horizon(query_lower: str, default_h: int = 14) -> int:
    m = re.search(r"\b(\d{1,3})\s*(day|days|week|weeks|month|months|period|periods|step|steps)\b", query_lower)
    if m:
        return max(2, min(90, int(m.group(1))))
    return default_h


def _parse_granularity(query_lower: str) -> str:
    if any(w in query_lower for w in ["monthly", "per month", "by month", "month"]):
        return "M"
    if any(w in query_lower for w in ["weekly", "per week", "by week", "week"]):
        return "W"
    if any(w in query_lower for w in ["hourly", "per hour", "hour"]):
        return "H"
    return "D"


def _auto_chart_from_dataframe(res_df: pd.DataFrame, title: str = "Query Visualization") -> Optional[Dict[str, Any]]:
    """Dynamically build an appropriate Plotly chart payload from any SQL/DataFrame result."""
    if res_df is None or res_df.empty or len(res_df.columns) < 2:
        return None
    df_c = res_df.head(40).copy()
    dt_cols = [c for c in df_c.columns if pd.api.types.is_datetime64_any_dtype(df_c[c])]
    num_cols = [c for c in df_c.columns if pd.api.types.is_numeric_dtype(df_c[c])]
    cat_cols = [c for c in df_c.columns if c not in dt_cols and c not in num_cols]

    if dt_cols and num_cols:
        x_col = dt_cols[0]
        y_col = num_cols[0]
        return {
            "type": "line",
            "title": f"{y_col} over {x_col}",
            "x_label": x_col,
            "y_label": y_col,
            "x": [pd.Timestamp(v).isoformat() if not pd.isna(v) else "" for v in df_c[x_col]],
            "y": pd.to_numeric(df_c[y_col], errors="coerce").fillna(0).tolist(),
        }
    if cat_cols and num_cols:
        x_col = cat_cols[0]
        y_col = num_cols[0]
        return {
            "type": "bar",
            "title": f"{y_col} by {x_col}",
            "x_label": x_col,
            "y_label": y_col,
            "x": df_c[x_col].astype(str).tolist(),
            "y": pd.to_numeric(df_c[y_col], errors="coerce").fillna(0).tolist(),
        }
    if len(num_cols) >= 2:
        return {
            "type": "scatter",
            "title": f"{num_cols[0]} vs {num_cols[1]}",
            "x_label": num_cols[0],
            "y_label": num_cols[1],
            "x": pd.to_numeric(df_c[num_cols[0]], errors="coerce").fillna(0).tolist(),
            "y": pd.to_numeric(df_c[num_cols[1]], errors="coerce").fillna(0).tolist(),
        }
    return None


def generate_dynamic_suggestions(entry: DatasetEntry) -> List[Dict[str, str]]:
    """Dynamically synthesize analytical starter prompts tailored to the active dataset's actual columns."""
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

    prompts: List[Dict[str, str]] = [
        {
            "title": f"Executive Profile: {entry.name}",
            "tag": "Overview",
            "prompt": f"Extract key statistical insights, data quality, and distribution theory for {entry.name}.",
        }
    ]

    if dt and target:
        prompts.append({
            "title": f"{target} Trends & Anomalies",
            "tag": "Anomalies",
            "prompt": f"Detect anomalies and structural trend in {target} over {dt} with statistical theory.",
        })

    if seg and target:
        prompts.append({
            "title": f"{target} by {seg} (ANOVA)",
            "tag": "Segments",
            "prompt": f"Compare {target} across {seg} segments and test statistical significance.",
        })

    if len(num_cols) >= 2 and target:
        prompts.append({
            "title": f"Key Drivers of {target}",
            "tag": "Drivers",
            "prompt": f"What features drive {target}? Explain correlation and Random Forest importance theory.",
        })

    if ent_col and dt:
        prompts.append({
            "title": f"{ent_col} Cohort Retention",
            "tag": "Cohorts",
            "prompt": f"Evaluate monthly cohort retention for {ent_col} using {dt}.",
        })

    if dt and len(num_cols) >= 2:
        mv_pair = ", ".join(num_cols[:3])
        prompts.append({
            "title": f"Joint Forecast: {mv_pair}",
            "tag": "Multivariate",
            "prompt": f"Forecast {mv_pair} together over {dt} and explain the multivariate theory.",
        })
    elif dt and target:
        prompts.append({
            "title": f"Forecast {target}",
            "tag": "Forecast",
            "prompt": f"Forecast {target} for the next 14 periods over {dt}.",
        })

    return sanitize_for_json(prompts[:6])


def _run_local_data_scientist_agent(entry: DatasetEntry, prompt: str) -> Dict[str, Any]:
    """Deterministic AI Data Scientist engine: dynamically extracts insights, theory, and charts from active data."""
    df = entry.df
    prof = entry.profile
    roles = prof["roles"]
    rec = prof["recommended"]
    q_low = prompt.lower().strip()

    num_cols = roles["numeric"]
    cat_cols = roles["categorical"]
    dt_cols = roles["datetime"]

    matched_nums = _match_columns_in_query(q_low, num_cols)
    matched_cats = _match_columns_in_query(q_low, cat_cols)
    matched_dts = _match_columns_in_query(q_low, dt_cols)

    target_num = matched_nums[0] if matched_nums else rec.get("target_col")
    target_cat = matched_cats[0] if matched_cats else rec.get("segment_col")
    target_dt = matched_dts[0] if matched_dts else rec.get("datetime_col")
    granularity = _parse_granularity(q_low)
    horizon = _parse_horizon(q_low, default_h=14)

    # 1. Direct SQL query execution if user passes SELECT ...
    if q_low.startswith("select ") or q_low.startswith("with ") or "```sql" in q_low:
        sql_match = re.search(r"```sql\s*(.*?)```", prompt, re.DOTALL | re.IGNORECASE)
        sql_text = sql_match.group(1).strip() if sql_match else prompt.strip()
        try:
            res_df = _try_run_duckdb_sql(df, sql_text)
            if res_df is not None:
                chart = _auto_chart_from_dataframe(res_df, title="SQL Query Result")
                return {
                    "mode": "sql_execution",
                    "sql_used": sql_text,
                    "answer": f"### DuckDB Analytical Query Results\nExecuted SQL against table `data` and retrieved **{len(res_df):,}** rows across `{len(res_df.columns)}` columns.",
                    "theory": (
                        "**Analytical Query Theory (Vectorized OLAP Execution):** DuckDB executes relational aggregations "
                        "using columnar vectorized execution directly over your active in-memory DataFrame (`data`), "
                        "allowing exact grouping, windowing, and filtering before visual inspection."
                    ),
                    "table": res_df.head(30).to_dict(orient="records"),
                    "chart": chart,
                    "suggestions": [s["prompt"] for s in generate_dynamic_suggestions(entry)[:3]],
                }
        except Exception as exc:
            return {
                "mode": "sql_error",
                "sql_used": sql_text,
                "answer": f"Could not execute SQL against table `data`: {exc}",
                "theory": "**SQL Validation Note:** Only read-only `SELECT` / `WITH` queries referencing table `data` are permitted.",
                "table": None,
                "chart": None,
                "suggestions": [s["prompt"] for s in generate_dynamic_suggestions(entry)[:2]],
            }

    # 2. Anomaly & Trend intent
    if any(k in q_low for k in ["anomal", "outlier", "spike", "drop", "trend", "over time", "growth"]):
        if target_dt and target_num and target_num in num_cols:
            method = "isolation_forest" if "isolation" in q_low else ("iqr_mad" if ("mad" in q_low or "iqr" in q_low) else "zscore")
            res = compute_trends_and_anomalies(df, target_dt, target_num, granularity=granularity, agg="sum", method=method)
            s = res["summary"]
            top_anom_lines = "\n".join(
                f"- **{a['date'][:10]}**: {a['direction']} to `{a['value']:,.2f}` ({a['deviation_pct']:+.1f}% vs expected `{a['expected']:,.2f}`, score `{a['score']:.2f}`)"
                for a in res["anomalies"][:5]
            )
            answer = (
                f"### Trend & Anomaly Analysis for `{target_num}` ({granularity})\n"
                f"- **Direction & Fit**: {s['trend_direction']} (Linear slope `{s['slope']:+.3f}`/period, R² = `{s['r_squared']:.2f}`, Half-over-Half Growth: `{s['half_growth_pct']:+.1f}%`)\n"
                f"- **Volatility & Bounds**: Mean `{s['mean']:,.2f}`, Std Dev `{s['std']:,.2f}`, Range `[{s['min']:,.2f} .. {s['max']:,.2f}]`\n"
                f"- **Anomalies Flagged**: **{s['anomaly_count']}** out of `{s['points']}` time buckets using `{method}`\n"
            )
            if top_anom_lines:
                answer += f"\n**Most Significant Anomalies:**\n{top_anom_lines}"
            theory = (
                f"**Statistical Theory (Time-Series Trend & `{method}` Anomaly Detection):** "
                "Time-series behavior is decomposed into a long-term linear trend ($y_t = \\beta_0 + \\beta_1 t$, evaluated via OLS $R^2$ and $p$-value) "
                "and local expectation via a rolling moving baseline ($\\mu_t, \\sigma_t$). "
                + (
                    "Isolation Forest isolates multivariate structural outliers by measuring average path length across random recursive feature partitions."
                    if method == "isolation_forest"
                    else "Observations exceeding $\\pm k\\sigma$ from the rolling expectation ($|y_t - \\mu_t| / \\sigma_t > k$) are flagged as statistically significant spikes or structural drops."
                )
            )
            return {
                "mode": "trend_anomaly",
                "answer": answer,
                "theory": theory,
                "chart": {
                    "type": "trend_anomaly",
                    "title": f"{target_num} Trend, Control Band & Anomalies ({granularity})",
                    "dates": res["dates"],
                    "values": res["values"],
                    "rolling_mean": res["rolling_mean"],
                    "anomalies": res["anomalies"],
                },
                "table": res["anomalies"][:10],
                "suggestions": [
                    f"What drives {target_num}?",
                    f"Forecast {target_num} for the next {horizon} periods",
                    f"Compare {target_num} across {target_cat}" if target_cat else "Summarize dataset",
                ],
            }

    # 3. Cohort intent
    if any(k in q_low for k in ["cohort", "retention", "churn", "ltv"]):
        ent = rec.get("entity_col")
        if ent and target_dt:
            period_code = granularity if granularity in ("D", "W", "M") else "M"
            res = compute_cohort_evaluation(df, ent, target_dt, target_num if target_num in num_cols else None, period=period_code, metric="retention")
            s = res["summary"]
            answer = (
                f"### Cohort Retention Evaluation (`{ent}` grouped by `{target_dt}`)\n"
                f"- **Coverage**: `{s['total_entities']:,}` unique `{ent}` across **{s['num_cohorts']}** cohorts\n"
                f"- **Avg Period-1 Retention**: `{s['avg_period_1_retention']}%`\n"
                f"- **Best Cohort**: `{s['best_cohort']}` | **Lowest Cohort**: `{s['worst_cohort']}`\n\n"
                + "\n".join(f"- {ins}" for ins in res["insights"])
            )
            theory = (
                "**Statistical Theory (Cohort Survival & Retention Decay):** "
                "Entities are partitioned into acquisition cohorts $C_0$ based on their earliest observed timestamp $t_{\\min}(i)$. "
                "Retention at age $k$ is defined as $R(C_0, k) = |\\text{Active}(C_0, t_0 + k)| / |C_0|$. "
                "Flattening of the decay curve at higher $k$ indicates strong product-market fit and long-term habitual retention."
            )
            return {
                "mode": "cohort",
                "answer": answer,
                "theory": theory,
                "chart": {
                    "type": "retention_curve",
                    "title": f"Average Cohort Retention Curve ({ent})",
                    "data": res["avg_retention_curve"],
                },
                "table": res["avg_retention_curve"],
                "suggestions": [
                    f"Compare {target_num} across {target_cat}" if (target_num and target_cat) else "Compare segments",
                    f"Detect anomalies in {target_num}" if target_num else "Detect anomalies",
                    f"What drives {target_num}?" if target_num else "Analyze feature drivers",
                ],
            }

    # 4. Drivers / Relationships / Correlation intent (check before generic "top " segment queries)
    if any(k in q_low for k in ["driver", "drive", "correlat", "relation", "impact", "feature", "importan", "why"]):
        if len(num_cols) >= 2:
            target = target_num if target_num in num_cols else num_cols[-1]
            res = compute_relationship_performance(df, target_col=target, method="pearson")
            drv_lines = "\n".join(
                f"- **{d['feature']}**: RF Importance `{d['rf_importance']}%`, Mutual Info `{d['mutual_info_pct']}%`, Standardized β `{d['linear_beta']:+.3f}`, Corr `r = {d['correlation']:+.3f}`"
                for d in res["drivers"][:6]
            )
            answer = (
                f"### Key Drivers & Relationships for `{target}`\n"
                f"{drv_lines}\n\n"
                + "\n".join(f"- {ins}" for ins in res["insights"])
            )
            theory = (
                "**Statistical & ML Theory (Pearson $r$, Mutual Information & Random Forest Variance Reduction):** "
                "Pearson correlation ($r \\in [-1, 1]$) measures strictly linear co-movement, whereas Mutual Information $I(X; Y)$ captures arbitrary nonlinear dependencies in bits/nats. "
                "Random Forest importance ranks predictors by total impurity (MSE/Gini) reduction across bootstrapped decision trees, complemented by standardized Ridge regression $\\beta$ coefficients for directional impact."
            )
            return {
                "mode": "relationship",
                "answer": answer,
                "theory": theory,
                "chart": {
                    "type": "bar",
                    "title": f"Feature Drivers of {target} (RF Importance %)",
                    "x": [d["feature"] for d in res["drivers"][:10]],
                    "y": [d["rf_importance"] for d in res["drivers"][:10]],
                },
                "table": res["drivers"][:10],
                "suggestions": [
                    f"Forecast {', '.join(num_cols[:3])} together" if (target_dt and len(num_cols) >= 2) else "Forecast trends",
                    f"Detect anomalies in {target}" if target_dt else "Compare segments",
                ],
            }

    # 5. Segment comparison intent
    if any(k in q_low for k in ["segment", "compare", "breakdown", "category", "region", "plan", "group", "pareto", "top "]):
        if target_cat and target_num and target_num in num_cols:
            metrics_list = matched_nums[:3] if matched_nums else num_cols[:3]
            res = compute_segment_comparison(df, target_cat, metrics_list, agg="mean")
            rows = res["summary_rows"]
            sig = res["tests"]
            lines = "\n".join(
                f"- **{r['segment']}**: mean `{r[f'{target_num}_mean']:,.2f}`, total `{r[f'{target_num}_sum']:,.2f}` (`{r['primary_share_pct']}%` share, n=`{r['count']}`)"
                for r in rows[:6]
            )
            answer = (
                f"### Segment Comparison: `{target_num}` by `{target_cat}`\n"
                f"{lines}\n\n"
                f"- **One-Way ANOVA p-value**: `{sig['anova_p_value']}` ({'Statistically Significant at α = 0.05' if sig['is_significant'] else 'Not statistically significant at α = 0.05'})\n"
                f"- **Kruskal-Wallis p-value**: `{sig['kruskal_p_value']}`"
            )
            theory = (
                "**Statistical Theory (ANOVA F-Test, Kruskal-Wallis & Pareto Concentration):** "
                "One-way ANOVA tests the null hypothesis $H_0: \\mu_1 = \\mu_2 = \\dots = \\mu_g$ by comparing between-group variance to within-group variance ($F = MS_{\\text{between}} / MS_{\\text{within}}$). "
                "When $p < 0.05$, segment differences are unlikely to arise from random sampling noise. "
                "Kruskal-Wallis provides a non-parametric rank-based check resilient to skewed or heavy-tailed distributions."
            )
            return {
                "mode": "segment",
                "answer": answer,
                "theory": theory,
                "chart": {
                    "type": "bar",
                    "title": f"{target_num} (Mean) by {target_cat}",
                    "x": [r["segment"] for r in rows],
                    "y": [r[f"{target_num}_mean"] for r in rows],
                },
                "table": rows[:10],
                "suggestions": [
                    f"What drives {target_num}?",
                    f"Forecast {target_num} over {target_dt}" if target_dt else "Evaluate cohorts",
                    f"Detect anomalies in {target_num}" if target_dt else "Summarize dataset",
                ],
            }

    # 6. Forecast / Multivariate Forecast intent
    if any(k in q_low for k in ["forecast", "predict", "future", "projection", "multivariate"]):
        is_multi = len(matched_nums) >= 2 or "multi" in q_low or "together" in q_low or "all" in q_low
        if target_dt and len(num_cols) >= 2 and is_multi:
            vars_to_fc = matched_nums[:4] if len(matched_nums) >= 2 else num_cols[:min(3, len(num_cols))]
            res = forecast_multivariate(df, target_dt, vars_to_fc, horizon=horizon, freq=granularity, model_type="var")
            m_lines = "\n".join(
                f"- **{m['variable']}**: Holdout RMSE `{m['rmse']:,.2f}`, MAE `{m['mae']:,.2f}`"
                + (f", MAPE `{m['mape']:.1f}%`" if m["mape"] is not None else "")
                for m in res["metrics"]
            )
            answer = (
                f"### Joint Multivariate Time-Series Forecast (`{', '.join(vars_to_fc)}`, Horizon = {horizon})\n"
                f"{m_lines}\n\n"
                + "\n".join(f"- {ins}" for ins in res["insights"])
            )
            theory = (
                "**Multivariate Forecasting Theory (Vector Autoregression & Granger Causality):** "
                "Unlike univariate models that forecast each KPI in isolation, a multivariate VAR($p$) system models each variable $y_{i,t}$ as a linear function of its own lags AND the cross-lags of all co-evolving variables ($\\mathbf{y}_t = \\mathbf{c} + \\sum_{l=1}^p \\mathbf{A}_l \\mathbf{y}_{t-l} + \\boldsymbol{\\varepsilon}_t$). "
                "Granger causality F-tests verify whether past values of variable $X$ carry statistically significant predictive power ($p < 0.05$) for future $Y$."
            )
            # Build multi-series chart for the Assistant
            multi_traces = []
            for v in res["variables"]:
                s = res["series"][v]
                hist_vals = s["history_values"][-45:]
                hist_dates = res["history_dates"][-45:]
                mean_v = float(np.mean(hist_vals)) if hist_vals else 0.0
                std_v = float(np.std(hist_vals)) or 1.0
                multi_traces.append({
                    "name": f"{v} (Hist Z)",
                    "dates": hist_dates,
                    "values": [round((x - mean_v) / std_v, 3) for x in hist_vals],
                    "dash": "solid",
                })
                multi_traces.append({
                    "name": f"{v} (Forecast Z)",
                    "dates": res["forecast_dates"],
                    "values": [round((x - mean_v) / std_v, 3) for x in s["forecast_values"]],
                    "dash": "dash",
                })
            return {
                "mode": "multivariate_forecast",
                "answer": answer,
                "theory": theory,
                "table": res["forecast_table"][:10],
                "chart": {
                    "type": "multi_line",
                    "title": f"Joint Multivariate Forecast (Z-Normalized: {', '.join(vars_to_fc)})",
                    "traces": multi_traces,
                },
                "suggestions": [
                    f"What drives {vars_to_fc[0]}?",
                    f"Detect anomalies in {vars_to_fc[0]}",
                ],
            }
        elif target_dt and target_num and target_num in num_cols:
            res = forecast_univariate(df, target_dt, target_num, horizon=horizon, freq=granularity, model_type="ensemble")
            bt = res["backtest"]
            answer = (
                f"### {horizon}-Period Forecast for `{target_num}` (Ensemble)\n"
                f"- **Holdout Backtest**: RMSE `{bt['rmse']:,.2f}`, MAE `{bt['mae']:,.2f}`"
                + (f", MAPE `{bt['mape']:.1f}%`" if bt["mape"] is not None else "")
                + f"\n- **Projected Trajectory**: Starts at `{res['forecast']['values'][0]:,.2f}` → End of horizon `{res['forecast']['values'][-1]:,.2f}`"
            )
            theory = (
                "**Time-Series Forecasting Theory (Ensemble Sequence + Tree Modeling & Prediction Intervals):** "
                "The ensemble averages recurrent sequence learners (LSTM/GRU capturing long-range temporal dependencies) with lagged gradient-boosted/random-forest trees using Fourier calendar harmonics ($\\sin/\\cos$ seasonality). "
                "Holdout backtesting prevents look-ahead leakage, while prediction intervals widen proportionally to $\\sqrt{h}\\,\\sigma_{\\text{resid}}$ over horizon $h$."
            )
            return {
                "mode": "univariate_forecast",
                "answer": answer,
                "theory": theory,
                "chart": {
                    "type": "forecast",
                    "title": f"{target_num} — History & {horizon}-Period Forecast",
                    "hist_dates": res["history"]["dates"][-60:],
                    "hist_values": res["history"]["values"][-60:],
                    "fc_dates": res["forecast"]["dates"],
                    "fc_values": res["forecast"]["values"],
                },
                "table": [
                    {"date": d[:10], "forecast": round(v, 2), "lower_95": round(l, 2), "upper_95": round(u, 2)}
                    for d, v, l, u in zip(
                        res["forecast"]["dates"],
                        res["forecast"]["values"],
                        res["forecast"]["lower"],
                        res["forecast"]["upper"],
                    )
                ][:12],
                "suggestions": [
                    f"Forecast {', '.join(num_cols[:3])} together" if len(num_cols) >= 2 else "Detect anomalies",
                    f"What drives {target_num}?",
                ],
            }

    # 7. Dynamic Executive Statistical Insight + Chart + Theory for the active dataset
    kpi_snips = []
    chart_payload = None
    for c in prof["column_details"]:
        if c["role"] == "numeric" and "mean" in c["stats"]:
            st = c["stats"]
            cv = (st["std"] / abs(st["mean"]) * 100.0) if abs(st["mean"]) > 1e-9 else 0.0
            kpi_snips.append(
                f"- **`{c['name']}`**: mean `{st['mean']:,.2f}`, median `{st['median']:,.2f}`, std `{st['std']:,.2f}` (CV `{cv:.1f}%`, skew `{st['skew']:+.2f}`), range `[{st['min']:,.2f} .. {st['max']:,.2f}]`"
            )

    # Pick a high-signal default chart for the executive summary
    if target_dt and target_num and target_num in num_cols:
        tr = compute_trends_and_anomalies(df, target_dt, target_num, granularity=granularity, agg="sum", method="zscore")
        chart_payload = {
            "type": "trend_anomaly",
            "title": f"{target_num} Overview Trajectory & Anomalies",
            "dates": tr["dates"],
            "values": tr["values"],
            "rolling_mean": tr["rolling_mean"],
            "anomalies": tr["anomalies"],
        }
    elif target_cat and target_num and target_num in num_cols:
        sg = compute_segment_comparison(df, target_cat, [target_num], agg="mean")
        chart_payload = {
            "type": "bar",
            "title": f"{target_num} (Mean) by {target_cat}",
            "x": [r["segment"] for r in sg["summary_rows"]],
            "y": [r[f"{target_num}_mean"] for r in sg["summary_rows"]],
        }
    elif target_num and target_num in num_cols:
        col_meta = next((c for c in prof["column_details"] if c["name"] == target_num), None)
        if col_meta and col_meta.get("stats", {}).get("histogram"):
            hist = col_meta["stats"]["histogram"]
            chart_payload = {
                "type": "bar",
                "title": f"Distribution Histogram: {target_num}",
                "x": [f"{hist['edges'][i]:.1f}-{hist['edges'][i+1]:.1f}" for i in range(len(hist["counts"]))],
                "y": hist["counts"],
            }

    summary_lines = [
        f"### Dynamic Statistical Insights: `{entry.name}`",
        f"- **Dataset Shape & Quality**: `{prof['rows']:,}` rows × `{prof['columns']}` columns | Quality Score `{prof['quality_score']}/100` (Completeness `{prof['completeness_pct']}%`, Duplicates `{prof['duplicate_rows']}`)",
        f"- **Feature Taxonomy**: {len(dt_cols)} Datetime, {len(num_cols)} Numeric, {len(cat_cols)} Categorical, {len(roles['id'])} ID",
    ]
    if kpi_snips:
        summary_lines.append("\n**Numeric Distribution Summary:**\n" + "\n".join(kpi_snips[:6]))

    theory = (
        "**Exploratory Data Analysis (EDA) & Distribution Theory:** "
        "Comparing the mean against the median reveals distributional skewness ($\\text{Mean} > \\text{Median}$ indicates right-skewness driven by high-value outliers). "
        "The Coefficient of Variation ($CV = \\sigma / |\\mu|$) normalizes dispersion across metrics of different scales, identifying which KPIs exhibit high volatility vs. stability."
    )

    return {
        "mode": "executive_summary",
        "answer": "\n".join(summary_lines),
        "theory": theory,
        "chart": chart_payload,
        "table": [
            {
                "column": c["name"],
                "role": c["role"],
                "unique": c["unique_count"],
                "missing_pct": c["missing_pct"],
                "mean": round(c["stats"]["mean"], 2) if "mean" in c.get("stats", {}) else None,
                "std": round(c["stats"]["std"], 2) if "std" in c.get("stats", {}) else None,
            }
            for c in prof["column_details"][:12]
        ],
        "suggestions": [s["prompt"] for s in generate_dynamic_suggestions(entry)[1:4]],
    }


async def list_ollama_models(base_url: Optional[str] = None) -> Dict[str, Any]:
    """Dynamically discover all LLM models installed in the local Ollama instance."""
    clean_url = (base_url or settings.ollama_base_url).strip().rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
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
        return sanitize_for_json({
            "available": False,
            "base_url": clean_url,
            "models": [],
            "error": str(exc),
        })


async def _ollama_plan_sql_if_needed(
    ollama_url: str,
    model: str,
    entry: DatasetEntry,
    prompt: str,
) -> Optional[str]:
    """Ask local Ollama to generate a safe read-only DuckDB SELECT query for open-ended questions."""
    schema_desc = _build_dataset_context_summary(entry)
    sys_sql = (
        "You are a DuckDB SQL expert. Given the schema for table `data` below, write ONE concise read-only DuckDB "
        "SELECT query (max 25 rows) that directly computes the metrics needed to answer the user's question.\n"
        "Rules:\n"
        "1. Output ONLY raw SQL (no markdown fences, no explanation).\n"
        "2. Table name MUST be `data`. Quote column names only if needed.\n"
        "3. Never invent column names; use ONLY columns listed in the schema.\n\n"
        f"{schema_desc}"
    )
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{ollama_url}/api/chat",
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": sys_sql},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
            )
            resp.raise_for_status()
            raw = ((resp.json().get("message") or {}).get("content") or "").strip()
            raw = re.sub(r"^```sql\s*|```$", "", raw, flags=re.IGNORECASE | re.MULTILINE).strip()
            if raw.lower().startswith("select ") or raw.lower().startswith("with "):
                return raw
    except Exception:
        return None
    return None


async def run_ai_assistant(
    entry: DatasetEntry,
    prompt: str,
    llm_config: Optional[Dict[str, Any]] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Ollama-Powered Dynamic AI Data Scientist Copilot:
    1) Executes verified local statistical/ML/DuckDB computations on the active dataset (with chart + theory).
    2) For open-ended questions when Ollama is selected, dynamically generates & executes DuckDB SQL to extract custom evidence + chart.
    3) Uses the selected local Ollama model to synthesize executive insights and statistical theory grounded strictly in verified numbers.
    """
    local_res = _run_local_data_scientist_agent(entry, prompt)

    cfg = llm_config or {}
    provider = (cfg.get("provider") or "builtin").strip().lower()
    model = (cfg.get("model") or "").strip()
    ollama_url = (cfg.get("base_url") or settings.ollama_base_url).strip().rstrip("/")

    if provider == "ollama" and model:
        # If local intent fell back to generic executive_summary on a specific analytical question,
        # let Ollama write a custom DuckDB SQL query to extract exact evidence & build a chart!
        q_low = prompt.lower()
        is_generic_summary_request = any(w in q_low for w in ["summar", "overview", "profile", "describe dataset"])
        if local_res.get("mode") == "executive_summary" and not is_generic_summary_request:
            generated_sql = await _ollama_plan_sql_if_needed(ollama_url, model, entry, prompt)
            if generated_sql:
                try:
                    sql_df = _try_run_duckdb_sql(entry.df, generated_sql)
                    if sql_df is not None and not sql_df.empty:
                        local_res["mode"] = "ollama_sql_insight"
                        local_res["sql_used"] = generated_sql
                        local_res["table"] = sql_df.head(25).to_dict(orient="records")
                        auto_chart = _auto_chart_from_dataframe(sql_df, title=f"Analytical View: {prompt[:48]}")
                        if auto_chart:
                            local_res["chart"] = auto_chart
                        local_res["answer"] = (
                            f"### Custom Analytical Query Output\n"
                            f"Executed DuckDB SQL (`{generated_sql}`) returning **{len(sql_df)}** rows."
                        )
                except Exception:
                    pass

        local_res["computed_summary"] = local_res["answer"]
        context_str = _build_dataset_context_summary(entry)
        table_snippet = ""
        if local_res.get("table"):
            table_snippet = f"\n\n=== COMPUTED DATA TABLE ===\n{json.dumps(sanitize_for_json(local_res['table'][:8]), indent=2)}"

        system_msg = (
            "You are Forecast AI's Principal AI Data Scientist. "
            "Respond strictly in valid JSON with exactly two string keys: \"insight\" and \"theory\".\n"
            "- \"insight\": Markdown bullets summarizing concrete numerical findings from the verified data below (never invent numbers).\n"
            "- \"theory\": 2-4 crisp sentences explaining the statistical/ML theory behind this analysis and how to interpret the chart.\n\n"
            f"=== DATASET SCHEMA ===\n{context_str}\n\n"
            f"=== VERIFIED ANALYTICAL COMPUTATION ===\n{local_res['answer']}"
            f"{table_snippet}"
        )

        prior_msgs: List[Dict[str, str]] = []
        for h in (history or [])[-4:]:
            role = h.get("role", "")
            content = h.get("content", "")
            if role in ("user", "assistant") and content:
                prior_msgs.append({"role": role, "content": content[:1200]})

        try:
            async with httpx.AsyncClient(timeout=settings.ollama_timeout_sec) as client:
                resp = await client.post(
                    f"{ollama_url}/api/chat",
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_msg},
                            *prior_msgs,
                            {"role": "user", "content": prompt},
                        ],
                        "stream": False,
                        "options": {"temperature": 0.2},
                    },
                )
                resp.raise_for_status()
                raw_text = ((resp.json().get("message") or {}).get("content") or "").strip()

                if raw_text:
                    parsed_json = None
                    json_match = re.search(r"\{[\s\S]*\}", raw_text)
                    if json_match:
                        try:
                            parsed_json = json.loads(json_match.group(0))
                        except Exception:
                            parsed_json = None

                    if isinstance(parsed_json, dict) and parsed_json.get("insight"):
                        local_res["answer"] = str(parsed_json["insight"]).strip()
                        if parsed_json.get("theory"):
                            local_res["theory"] = str(parsed_json["theory"]).strip()
                    else:
                        local_res["answer"] = raw_text

                    local_res["llm_enhanced"] = True
                    local_res["llm_provider"] = "ollama"
                    local_res["llm_model"] = model
        except Exception as exc:
            local_res["llm_warning"] = f"Ollama synthesis unavailable ({exc}); showing verified statistical engine output."
    else:
        local_res["computed_summary"] = local_res["answer"]

    return sanitize_for_json(local_res)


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

    findings: List[Dict[str, str]] = []

    findings.append({
        "category": "Data Readiness",
        "headline": f"Quality Score {prof['quality_score']}/100 ({prof['completeness_pct']}% complete)",
        "detail": f"Detected {len(num_cols)} numeric KPIs, {len(roles['categorical'])} segment dimensions, and {len(roles['datetime'])} time columns across {prof['rows']:,} records.",
        "action_tab": "overview",
        "action_label": "Inspect Schema",
    })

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
