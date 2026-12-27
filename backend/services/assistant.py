from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import duckdb
import httpx
import numpy as np
import pandas as pd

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
        f"Datetime columns: {roles['datetime']}",
        f"Numeric columns: {roles['numeric']}",
        f"Categorical columns: {roles['categorical']}",
        f"ID columns: {roles['id']}",
        "Column stats:",
    ]
    for c in prof["column_details"][:20]:
        st = c.get("stats", {})
        if c["role"] == "numeric" and "mean" in st:
            lines.append(
                f"  - {c['name']} (numeric, missing {c['missing_pct']}%): mean={st['mean']:.2f}, min={st['min']:.2f}, max={st['max']:.2f}, sum={st['sum']:.2f}"
            )
        elif c["role"] in ("categorical", "boolean") and "top_values" in st:
            tops = ", ".join(f"{t['value']}({t['count']})" for t in st["top_values"][:4])
            lines.append(f"  - {c['name']} ({c['role']}, {c['unique_count']} unique): top=[{tops}]")
        elif c["role"] == "datetime" and "min" in st:
            lines.append(f"  - {c['name']} (datetime): {st['min'][:10]} to {st['max'][:10]} ({st['span_days']} days)")
    return "\n".join(lines)


def _match_column_in_query(query_lower: str, columns: List[str]) -> Optional[str]:
    # Sort longest first so partial matches don't shadow exact matches
    for col in sorted(columns, key=len, reverse=True):
        c_low = col.lower()
        if c_low in query_lower or c_low.replace("_", " ") in query_lower:
            return col
    return None


def _run_local_data_scientist_agent(entry: DatasetEntry, prompt: str) -> Dict[str, Any]:
    """Deterministic AI Data Scientist engine: parses user intent and computes real statistics/charts on active data."""
    df = entry.df
    prof = entry.profile
    roles = prof["roles"]
    rec = prof["recommended"]
    q_low = prompt.lower().strip()

    num_cols = roles["numeric"]
    cat_cols = roles["categorical"]
    dt_cols = roles["datetime"]

    matched_num = _match_column_in_query(q_low, num_cols) or rec.get("target_col")
    matched_cat = _match_column_in_query(q_low, cat_cols) or rec.get("segment_col")
    matched_dt = _match_column_in_query(q_low, dt_cols) or rec.get("datetime_col")

    # 1. Direct SQL query execution if user passes SELECT ...
    if q_low.startswith("select ") or q_low.startswith("with ") or "```sql" in q_low:
        sql_match = re.search(r"```sql\s*(.*?)```", prompt, re.DOTALL | re.IGNORECASE)
        sql_text = sql_match.group(1).strip() if sql_match else prompt.strip()
        try:
            res_df = _try_run_duckdb_sql(df, sql_text)
            if res_df is not None:
                return {
                    "mode": "sql_execution",
                    "answer": f"Executed SQL query on table `data` ({len(res_df)} rows returned).",
                    "table": res_df.head(30).to_dict(orient="records"),
                    "chart": None,
                    "suggestions": [
                        "What are the top drivers of performance?",
                        "Detect anomalies over time",
                        "Compare segments side by side",
                    ],
                }
        except Exception as exc:
            return {
                "mode": "sql_error",
                "answer": f"Could not execute SQL against table `data`: {exc}",
                "table": None,
                "chart": None,
                "suggestions": ["Summarize the dataset", "Show segment comparison"],
            }

    # 2. Anomaly & Trend intent
    if any(k in q_low for k in ["anomal", "outlier", "spike", "drop", "trend", "over time", "growth"]):
        if matched_dt and matched_num and matched_num in num_cols:
            res = compute_trends_and_anomalies(df, matched_dt, matched_num, granularity="D", agg="sum", method="zscore")
            s = res["summary"]
            top_anom_lines = "\n".join(
                f"- **{a['date'][:10]}**: {a['direction']} to `{a['value']:,.2f}` ({a['deviation_pct']:+.1f}% vs rolling expected `{a['expected']:,.2f}`)"
                for a in res["anomalies"][:5]
            )
            answer = (
                f"### Trend & Anomaly Analysis for `{matched_num}`\n"
                f"- **Overall Direction**: {s['trend_direction']} (Slope: `{s['slope']:+.3f}`/period, R² = `{s['r_squared']:.2f}`, Half-over-Half Growth: `{s['half_growth_pct']:+.1f}%`)\n"
                f"- **Anomalies Detected**: **{s['anomaly_count']}** out of {s['points']} time buckets\n"
            )
            if top_anom_lines:
                answer += f"\n**Top Anomalies:**\n{top_anom_lines}"
            return {
                "mode": "trend_anomaly",
                "answer": answer,
                "chart": {
                    "type": "trend_anomaly",
                    "title": f"{matched_num} Trend & Anomalies",
                    "dates": res["dates"],
                    "values": res["values"],
                    "rolling_mean": res["rolling_mean"],
                    "anomalies": res["anomalies"],
                },
                "table": res["anomalies"][:10],
                "suggestions": [
                    f"What drives {matched_num}?",
                    f"Forecast {matched_num} for the next 14 periods",
                    "Compare segments",
                ],
            }

    # 3. Cohort intent
    if any(k in q_low for k in ["cohort", "retention", "churn", "ltv"]):
        ent = rec.get("entity_col")
        if ent and matched_dt:
            res = compute_cohort_evaluation(df, ent, matched_dt, matched_num if matched_num in num_cols else None, period="M", metric="retention")
            s = res["summary"]
            answer = (
                f"### Cohort Retention Evaluation (`{ent}` by `{matched_dt}`)\n"
                f"- **Unique Entities**: {s['total_entities']:,} across **{s['num_cohorts']}** monthly cohorts\n"
                f"- **Avg Period-1 Retention**: {s['avg_period_1_retention']}%\n"
                f"- **Best Cohort**: `{s['best_cohort']}` | **Lowest Cohort**: `{s['worst_cohort']}`\n\n"
                + "\n".join(f"- {ins}" for ins in res["insights"])
            )
            return {
                "mode": "cohort",
                "answer": answer,
                "chart": {
                    "type": "retention_curve",
                    "title": "Average Cohort Retention Curve (%)",
                    "data": res["avg_retention_curve"],
                },
                "table": res["avg_retention_curve"],
                "suggestions": [
                    "Show segment comparison",
                    "Detect anomalies over time",
                    "What drives key metrics?",
                ],
            }

    # 4. Segment comparison intent
    if any(k in q_low for k in ["segment", "compare", "breakdown", "category", "region", "plan", "group", "pareto", "top "]):
        if matched_cat and matched_num and matched_num in num_cols:
            res = compute_segment_comparison(df, matched_cat, num_cols[:3], agg="mean")
            rows = res["summary_rows"]
            sig = res["tests"]
            lines = "\n".join(
                f"- **{r['segment']}**: mean `{r[f'{matched_num}_mean']:,.2f}`, sum `{r[f'{matched_num}_sum']:,.2f}` ({r['primary_share_pct']}% share, n={r['count']})"
                for r in rows[:6]
            )
            answer = (
                f"### Segment Comparison: `{matched_num}` by `{matched_cat}`\n"
                f"{lines}\n\n"
                f"- **ANOVA p-value**: `{sig['anova_p_value']}` ({'Statistically Significant' if sig['is_significant'] else 'Not significant at α=0.05'})"
            )
            return {
                "mode": "segment",
                "answer": answer,
                "chart": {
                    "type": "bar",
                    "title": f"{matched_num} (Mean) by {matched_cat}",
                    "x": [r["segment"] for r in rows],
                    "y": [r[f"{matched_num}_mean"] for r in rows],
                },
                "table": rows[:10],
                "suggestions": [
                    f"What drives {matched_num}?",
                    "Show cohort retention",
                    "Forecast multiple variables together",
                ],
            }

    # 5. Drivers / Relationships / Correlation intent
    if any(k in q_low for k in ["driver", "drive", "correlat", "relation", "impact", "feature", "importan", "why"]):
        if len(num_cols) >= 2:
            target = matched_num if matched_num in num_cols else num_cols[-1]
            res = compute_relationship_performance(df, target_col=target, method="pearson")
            drv_lines = "\n".join(
                f"- **{d['feature']}**: RF Importance `{d['rf_importance']}%`, Mutual Info `{d['mutual_info_pct']}%`, Corr `r = {d['correlation']:+.3f}`"
                for d in res["drivers"][:6]
            )
            answer = (
                f"### Key Drivers & Relationships for `{target}`\n"
                f"{drv_lines}\n\n"
                + "\n".join(f"- {ins}" for ins in res["insights"])
            )
            return {
                "mode": "relationship",
                "answer": answer,
                "chart": {
                    "type": "bar",
                    "title": f"Feature Drivers of {target} (RF Importance %)",
                    "x": [d["feature"] for d in res["drivers"][:10]],
                    "y": [d["rf_importance"] for d in res["drivers"][:10]],
                },
                "table": res["drivers"][:10],
                "suggestions": [
                    "Train a prediction model on this target",
                    "Forecast future trends",
                    "Detect anomalies",
                ],
            }

    # 6. Forecast / Multivariate Forecast intent
    if any(k in q_low for k in ["forecast", "predict", "future", "projection", "multivariate"]):
        if matched_dt and len(num_cols) >= 2 and ("multi" in q_low or "together" in q_low or "all" in q_low):
            vars_to_fc = num_cols[:3]
            res = forecast_multivariate(df, matched_dt, vars_to_fc, horizon=10, model_type="var")
            m_lines = "\n".join(
                f"- **{m['variable']}**: Backtest RMSE `{m['rmse']:,.2f}`, MAE `{m['mae']:,.2f}`"
                for m in res["metrics"]
            )
            answer = (
                f"### Joint Multivariate Time-Series Forecast ({', '.join(vars_to_fc)})\n"
                f"{m_lines}\n\n"
                + "\n".join(f"- {ins}" for ins in res["insights"])
            )
            return {
                "mode": "multivariate_forecast",
                "answer": answer,
                "table": res["forecast_table"][:10],
                "chart": None,
                "suggestions": [
                    "Open Forecast & Prediction lab for full interactive tuning",
                    "What drives the primary KPI?",
                ],
            }
        elif matched_dt and matched_num and matched_num in num_cols:
            res = forecast_univariate(df, matched_dt, matched_num, horizon=14, model_type="ensemble")
            bt = res["backtest"]
            answer = (
                f"### 14-Period Forecast for `{matched_num}` (Ensemble)\n"
                f"- **Backtest RMSE**: `{bt['rmse']:,.2f}`, **MAE**: `{bt['mae']:,.2f}`\n"
                f"- **Next Projected Value**: `{res['forecast']['values'][0]:,.2f}` -> End of Horizon: `{res['forecast']['values'][-1]:,.2f}`"
            )
            return {
                "mode": "univariate_forecast",
                "answer": answer,
                "chart": {
                    "type": "forecast",
                    "title": f"{matched_num} Forecast",
                    "hist_dates": res["history"]["dates"][-60:],
                    "hist_values": res["history"]["values"][-60:],
                    "fc_dates": res["forecast"]["dates"],
                    "fc_values": res["forecast"]["values"],
                },
                "table": None,
                "suggestions": [
                    "Forecast multiple variables together",
                    "Detect anomalies in this series",
                ],
            }

    # 7. Default: Comprehensive Executive Data Scientist Summary
    summary_lines = [
        f"### Executive AI Data Profile: `{entry.name}`",
        f"- **Shape**: `{prof['rows']:,}` rows × `{prof['columns']}` columns | **Data Quality Score**: `{prof['quality_score']}/100` (Completeness `{prof['completeness_pct']}%`, Duplicates `{prof['duplicate_rows']}`)",
        f"- **Detected Roles**: {len(dt_cols)} Date/Time, {len(num_cols)} Numeric KPIs, {len(cat_cols)} Categorical Segments, {len(roles['id'])} ID columns",
    ]
    if num_cols:
        kpi_snips = []
        for c in prof["column_details"]:
            if c["role"] == "numeric" and "mean" in c["stats"]:
                kpi_snips.append(f"`{c['name']}` (mean `{c['stats']['mean']:,.2f}`, sum `{c['stats']['sum']:,.2f}`)")
        summary_lines.append("- **Key Numeric Metrics**: " + ", ".join(kpi_snips[:5]))

    summary_lines.append(
        "\nYou can ask me specific analytical questions or pass SQL (`SELECT ... FROM data ...`) to explore cohorts, anomalies, segment differences, feature drivers, or multi-variable forecasts."
    )

    return {
        "mode": "executive_summary",
        "answer": "\n".join(summary_lines),
        "chart": None,
        "table": prof["column_details"][:12],
        "suggestions": [
            f"Detect anomalies in {matched_num}" if matched_num else "Summarize columns",
            f"Compare {matched_num} across {matched_cat}" if (matched_num and matched_cat) else "Show top segments",
            f"What are the top drivers of {matched_num}?" if matched_num else "Analyze correlations",
            "Forecast multiple variables together",
        ],
    }


async def list_ollama_models(base_url: str = "http://127.0.0.1:11434") -> Dict[str, Any]:
    """Dynamically discover all LLM models installed in the local Ollama instance."""
    clean_url = (base_url or "http://127.0.0.1:11434").strip().rstrip("/")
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


async def run_ai_assistant(
    entry: DatasetEntry,
    prompt: str,
    llm_config: Optional[Dict[str, Any]] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Hybrid AI Data Scientist Copilot:
    1) Always executes verified local statistical/ML/SQL computations on the active dataset.
    2) Synthesizes executive narrative using Local Ollama (auto-discovered models), OpenAI, or Gemini
       strictly grounded in the verified computations.
    """
    local_res = _run_local_data_scientist_agent(entry, prompt)
    local_res["computed_summary"] = local_res["answer"]

    cfg = llm_config or {}
    provider = (cfg.get("provider") or "builtin").strip().lower()
    api_key = (cfg.get("api_key") or "").strip()
    model = (cfg.get("model") or "").strip()

    use_ollama = provider == "ollama" and bool(model)
    use_external = provider in ("openai", "gemini") and bool(api_key)

    if use_ollama or use_external:
        context_str = _build_dataset_context_summary(entry)
        table_snippet = ""
        if local_res.get("table"):
            table_snippet = f"\n\n=== COMPUTED DATA TABLE (TOP ROWS) ===\n{local_res['table'][:8]}"

        system_msg = (
            "You are Forecast AI's Principal AI Data Scientist & Analytics Copilot. "
            "Respond concisely, professionally, and insightfully using Markdown headings and bullet points. "
            "Use ONLY the verified dataset schema and computed statistical findings below—never invent numbers.\n\n"
            f"=== ACTIVE DATASET SUMMARY ===\n{context_str}\n\n"
            f"=== VERIFIED COMPUTATION OUTPUT ===\n{local_res['answer']}"
            f"{table_snippet}"
        )

        prior_msgs: List[Dict[str, str]] = []
        for h in (history or [])[-6:]:
            role = h.get("role", "")
            content = h.get("content", "")
            if role in ("user", "assistant") and content:
                prior_msgs.append({"role": role, "content": content[:1500]})

        try:
            if use_ollama:
                ollama_url = (cfg.get("base_url") or "http://127.0.0.1:11434").strip().rstrip("/")
                async with httpx.AsyncClient(timeout=60.0) as client:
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
                    data = resp.json()
                    llm_text = (data.get("message") or {}).get("content", "").strip()
                    if llm_text:
                        local_res["answer"] = llm_text
                        local_res["llm_enhanced"] = True
                        local_res["llm_provider"] = "ollama"
                        local_res["llm_model"] = model
            elif provider == "gemini":
                m_name = model or "gemini-2.5-flash"
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{m_name}:generateContent?key={api_key}"
                async with httpx.AsyncClient(timeout=25.0) as client:
                    resp = await client.post(
                        url,
                        json={
                            "contents": [
                                {"role": "user", "parts": [{"text": f"{system_msg}\n\nUser Question: {prompt}"}]}
                            ]
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    llm_text = data["candidates"][0]["content"]["parts"][0]["text"]
                    local_res["answer"] = llm_text
                    local_res["llm_enhanced"] = True
                    local_res["llm_provider"] = "gemini"
                    local_res["llm_model"] = m_name
            else:
                base_url = (cfg.get("base_url") or "https://api.openai.com/v1").strip().rstrip("/")
                m_name = model or "gpt-4o-mini"
                async with httpx.AsyncClient(timeout=25.0) as client:
                    resp = await client.post(
                        f"{base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json={
                            "model": m_name,
                            "messages": [
                                {"role": "system", "content": system_msg},
                                *prior_msgs,
                                {"role": "user", "content": prompt},
                            ],
                            "temperature": 0.2,
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    local_res["answer"] = data["choices"][0]["message"]["content"]
                    local_res["llm_enhanced"] = True
                    local_res["llm_provider"] = "openai"
                    local_res["llm_model"] = m_name
        except Exception as exc:
            local_res["llm_warning"] = f"LLM call failed ({exc}); showing verified local analytical engine output."

    return sanitize_for_json(local_res)


def generate_ai_executive_brief(entry: DatasetEntry) -> Dict[str, Any]:
    """Automatically synthesize an executive AI brief when a dataset is loaded."""
    df = entry.df
    prof = entry.profile
    roles = prof["roles"]
    rec = prof["recommended"]

    dt_col = rec.get("datetime_col")
    target_col = rec.get("target_col")
    seg_col = rec.get("segment_col")
    num_cols = roles["numeric"]

    findings: List[Dict[str, str]] = []

    # 1. Data readiness & structure
    findings.append({
        "category": "Data Readiness",
        "headline": f"Quality Score {prof['quality_score']}/100 ({prof['completeness_pct']}% complete)",
        "detail": f"Detected {len(num_cols)} numeric KPIs, {len(roles['categorical'])} segment dimensions, and {len(roles['datetime'])} time columns across {prof['rows']:,} records.",
        "action_tab": "overview",
        "action_label": "Inspect Schema",
    })

    # 2. Trend & Anomaly quick scan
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

    # 3. Top Segment quick scan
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

    # 4. Relationship / Driver quick scan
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
