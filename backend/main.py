from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.config import settings
from backend.services.analytics import (
    compute_cohort_evaluation,
    compute_relationship_performance,
    compute_segment_comparison,
    compute_trends_and_anomalies,
)
from backend.services.cohort_engine import evaluate_dynamic_cohorts, inspect_cohort_schema
from backend.services.segment_relationship_engine import (
    evaluate_segment_relationship,
    inspect_segment_relationship_schema,
)
from backend.services.trend_anomaly_engine import evaluate_trend_and_anomalies, inspect_trend_schema
from backend.services.assistant import (
    generate_ai_executive_brief,
    generate_dynamic_suggestions,
    list_ollama_models,
    run_ai_assistant,
)
from backend.services.connector import (
    generate_optional_demo_dataset,
    inspect_excel_sheets,
    load_uploaded_file,
    query_database,
    register_dataframe,
    test_and_list_tables,
)
from backend.services.modeling import (
    forecast_multivariate,
    forecast_univariate,
    predict_single_row,
    train_tabular_ml,
)
from backend.state import sanitize_for_json, store

app = FastAPI(
    title=settings.app_title,
    version=settings.app_version,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DBConnectionConfig(BaseModel):
    db_type: str = Field(..., description="postgresql, mysql, sqlite, duckdb, mssql, custom")
    host: Optional[str] = "localhost"
    port: Optional[int] = None
    database: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None
    file_path: Optional[str] = None
    sslmode: Optional[str] = None
    driver: Optional[str] = None
    connection_url: Optional[str] = None


class DBQueryRequest(BaseModel):
    connection: DBConnectionConfig
    table_name: Optional[str] = None
    sql_query: Optional[str] = None
    dataset_name: Optional[str] = None
    limit: Optional[int] = None


class CohortRequest(BaseModel):
    dataset_id: Optional[str] = None
    entity_col: str
    date_col: str
    value_col: Optional[str] = None
    period: str = "M"
    metric: str = "retention"


class DynamicCohortRequest(BaseModel):
    dataset_id: Optional[str] = None
    date_col: Optional[str] = None
    entity_col: Optional[str] = None
    cohort_col: str
    dimension_col: Optional[str] = None
    value_col: Optional[str] = None
    status_col: Optional[str] = None
    positive_value: Optional[str] = None
    period: str = "W"
    lsl: Optional[float] = None
    usl: Optional[float] = None
    lsl_col: Optional[str] = None
    usl_col: Optional[str] = None
    unit_col: Optional[str] = None
    filters: Optional[Dict[str, Any]] = None
    deduplicate: bool = False
    drilldown_cohort: Optional[str] = None


class TrendAnomalyRequest(BaseModel):
    dataset_id: Optional[str] = None
    date_col: str
    target_col: str
    granularity: str = "D"
    agg: str = "sum"
    method: str = "zscore"
    sensitivity: float = 2.5
    rolling_window: int = 7


class DynamicTrendRequest(BaseModel):
    dataset_id: Optional[str] = None
    date_col: str
    metric: str
    granularity: str = "W"
    agg: str = "mean"
    algorithm: str = "isolation_forest"
    sensitivity_pct: float = 95.0
    rolling_window: int = 5
    decomposition_mode: str = "additive"
    category_col: Optional[str] = None
    secondary_col: Optional[str] = None
    entity_col: Optional[str] = None
    status_col: Optional[str] = None
    positive_value: Optional[str] = None
    unit_col: Optional[str] = None
    date_preset: str = "all"
    date_start: Optional[str] = None
    date_end: Optional[str] = None
    filters: Optional[Dict[str, Any]] = None
    deduplicate: bool = False


class SegmentRequest(BaseModel):
    dataset_id: Optional[str] = None
    segment_col: str
    metric_cols: List[str]
    agg: str = "mean"
    secondary_col: Optional[str] = None


class RelationshipRequest(BaseModel):
    dataset_id: Optional[str] = None
    target_col: Optional[str] = None
    method: str = "pearson"
    x_col: Optional[str] = None
    y_col: Optional[str] = None
    color_col: Optional[str] = None


class UnifiedSegmentRelationshipRequest(BaseModel):
    dataset_id: Optional[str] = None
    segment_col: str
    metric_col: Optional[str] = None
    secondary_col: Optional[str] = None
    date_col: Optional[str] = None
    entity_col: Optional[str] = None
    status_col: Optional[str] = None
    positive_value: Optional[str] = None
    unit_col: Optional[str] = None
    agg: str = "mean"
    view_metric_mode: str = "auto"
    corr_method: str = "pearson"
    x_col: Optional[str] = None
    y_col: Optional[str] = None
    granularity: str = "W"
    date_preset: str = "all"
    date_start: Optional[str] = None
    date_end: Optional[str] = None
    filters: Optional[Dict[str, Any]] = None
    deduplicate: bool = False
    drilldown_segment: Optional[str] = None


class TrainMLRequest(BaseModel):
    dataset_id: Optional[str] = None
    target_col: str
    feature_cols: Optional[List[str]] = None
    task_type: str = "auto"
    model_type: str = "compare_all"
    test_size: float = 0.2
    cv_folds: int = 5


class PredictRowRequest(BaseModel):
    model_id: str
    features: Dict[str, Any]


class UnivariateForecastRequest(BaseModel):
    dataset_id: Optional[str] = None
    date_col: str
    target_col: str
    horizon: int = 14
    freq: str = "auto"
    model_type: str = "ensemble"
    agg: str = "sum"
    confidence: float = 0.95


class MultivariateForecastRequest(BaseModel):
    dataset_id: Optional[str] = None
    date_col: str
    target_cols: List[str]
    horizon: int = 14
    freq: str = "auto"
    model_type: str = "var"
    agg: str = "sum"
    lags: int = 5
    confidence: float = 0.95


class AssistantRequest(BaseModel):
    dataset_id: Optional[str] = None
    prompt: str
    llm_config: Optional[Dict[str, Any]] = None
    history: Optional[List[Dict[str, str]]] = None


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "datasets_loaded": len(store.datasets)}


@app.get("/api/datasets")
def list_datasets() -> Dict[str, Any]:
    return {"datasets": store.list_datasets(), "active_dataset_id": store.active_dataset_id}


@app.get("/api/datasets/active")
def get_active_dataset() -> Dict[str, Any]:
    try:
        entry = store.get_dataset()
        return sanitize_for_json({
            "dataset_id": entry.dataset_id,
            "name": entry.name,
            "source_type": entry.source_type,
            "source_detail": entry.source_detail,
            "profile": entry.profile,
            "preview": entry.df.head(50).to_dict(orient="records"),
        })
    except KeyError:
        return {"dataset_id": None, "profile": None, "preview": []}


@app.post("/api/datasets/{dataset_id}/activate")
def activate_dataset(dataset_id: str) -> Dict[str, Any]:
    if dataset_id not in store.datasets:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    store.active_dataset_id = dataset_id
    return get_active_dataset()


@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> Dict[str, Any]:
    store.delete_dataset(dataset_id)
    return {"datasets": store.list_datasets(), "active_dataset_id": store.active_dataset_id}


@app.post("/api/datasets/excel-sheets")
async def get_excel_sheets(file: UploadFile = File(...)) -> Dict[str, Any]:
    try:
        content = await file.read()
        sheets = inspect_excel_sheets(content)
        return {"filename": file.filename, "sheets": sheets}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/datasets/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    sheet_name: Optional[str] = Form(None),
) -> Dict[str, Any]:
    try:
        content = await file.read()
        return load_uploaded_file(file.filename or "uploaded_file.csv", content, sheet_name=sheet_name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/datasets/demo")
def load_demo_dataset(kind: str = "retail_multivariate") -> Dict[str, Any]:
    try:
        return generate_optional_demo_dataset(kind=kind)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/connections/test")
def test_db_connection(cfg: DBConnectionConfig) -> Dict[str, Any]:
    try:
        return test_and_list_tables(cfg.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Connection failed: {exc}")


@app.post("/api/connections/preview")
def preview_db_query(req: DBQueryRequest) -> Dict[str, Any]:
    try:
        df = query_database(
            req.connection.model_dump(),
            table_name=req.table_name,
            sql_query=req.sql_query,
            limit=req.limit or 50,
        )
        return sanitize_for_json({
            "columns": [str(c) for c in df.columns],
            "rows": df.head(50).to_dict(orient="records"),
            "row_count": len(df),
        })
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Query preview failed: {exc}")


@app.post("/api/connections/import")
def import_db_dataset(req: DBQueryRequest) -> Dict[str, Any]:
    try:
        df = query_database(
            req.connection.model_dump(),
            table_name=req.table_name,
            sql_query=req.sql_query,
            limit=req.limit if (req.limit and req.limit > 0) else None,
        )
        name = req.dataset_name or req.table_name or "SQL_Query_Result"
        detail = f"{req.connection.db_type}://{req.connection.host or req.connection.file_path or 'custom'} -> {req.table_name or 'custom_sql'}"
        return register_dataframe(df, name=name, source_type=req.connection.db_type, source_detail=detail)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Database import failed: {exc}")


@app.post("/api/analytics/cohort")
def api_cohort(req: CohortRequest) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(req.dataset_id)
        return compute_cohort_evaluation(
            entry.df,
            entity_col=req.entity_col,
            date_col=req.date_col,
            value_col=req.value_col,
            period=req.period,
            metric=req.metric,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/analytics/cohort/inspect")
def api_cohort_inspect(dataset_id: Optional[str] = None) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(dataset_id)
        return inspect_cohort_schema(entry.df, entry.profile)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/analytics/cohort/evaluate")
def api_cohort_evaluate(req: DynamicCohortRequest) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(req.dataset_id)
        return evaluate_dynamic_cohorts(
            entry.df,
            date_col=req.date_col,
            entity_col=req.entity_col,
            cohort_col=req.cohort_col,
            dimension_col=req.dimension_col,
            value_col=req.value_col,
            status_col=req.status_col,
            positive_value=req.positive_value,
            period=req.period,
            lsl=req.lsl,
            usl=req.usl,
            lsl_col=req.lsl_col,
            usl_col=req.usl_col,
            unit_col=req.unit_col,
            filters=req.filters,
            deduplicate=req.deduplicate,
            drilldown_cohort=req.drilldown_cohort,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/analytics/trends-anomalies")
def api_trends_anomalies(req: TrendAnomalyRequest) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(req.dataset_id)
        return compute_trends_and_anomalies(
            entry.df,
            date_col=req.date_col,
            target_col=req.target_col,
            granularity=req.granularity,
            agg=req.agg,
            method=req.method,
            sensitivity=req.sensitivity,
            rolling_window=req.rolling_window,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/analytics/trends/inspect")
def api_trends_inspect(dataset_id: Optional[str] = None) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(dataset_id)
        return inspect_trend_schema(entry.df, entry.profile)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/analytics/trends/evaluate")
def api_trends_evaluate(req: DynamicTrendRequest) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(req.dataset_id)
        return evaluate_trend_and_anomalies(
            entry.df,
            date_col=req.date_col,
            metric=req.metric,
            granularity=req.granularity,
            agg=req.agg,
            algorithm=req.algorithm,
            sensitivity_pct=req.sensitivity_pct,
            rolling_window=req.rolling_window,
            decomposition_mode=req.decomposition_mode,
            category_col=req.category_col,
            secondary_col=req.secondary_col,
            entity_col=req.entity_col,
            status_col=req.status_col,
            positive_value=req.positive_value,
            unit_col=req.unit_col,
            date_preset=req.date_preset,
            date_start=req.date_start,
            date_end=req.date_end,
            filters=req.filters,
            deduplicate=req.deduplicate,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/analytics/segments")
def api_segments(req: SegmentRequest) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(req.dataset_id)
        return compute_segment_comparison(
            entry.df,
            segment_col=req.segment_col,
            metric_cols=req.metric_cols,
            agg=req.agg,
            secondary_col=req.secondary_col,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/analytics/relationships")
def api_relationships(req: RelationshipRequest) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(req.dataset_id)
        return compute_relationship_performance(
            entry.df,
            target_col=req.target_col,
            method=req.method,
            x_col=req.x_col,
            y_col=req.y_col,
            color_col=req.color_col,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/analytics/segment-relationship/inspect")
def api_seg_rel_inspect(dataset_id: Optional[str] = None) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(dataset_id)
        return inspect_segment_relationship_schema(entry.df, entry.profile)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/analytics/segment-relationship/evaluate")
def api_seg_rel_evaluate(req: UnifiedSegmentRelationshipRequest) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(req.dataset_id)
        return evaluate_segment_relationship(
            entry.df,
            segment_col=req.segment_col,
            metric_col=req.metric_col,
            secondary_col=req.secondary_col,
            date_col=req.date_col,
            entity_col=req.entity_col,
            status_col=req.status_col,
            positive_value=req.positive_value,
            unit_col=req.unit_col,
            agg=req.agg,
            view_metric_mode=req.view_metric_mode,
            corr_method=req.corr_method,
            x_col=req.x_col,
            y_col=req.y_col,
            granularity=req.granularity,
            date_preset=req.date_preset,
            date_start=req.date_start,
            date_end=req.date_end,
            filters=req.filters,
            deduplicate=req.deduplicate,
            drilldown_segment=req.drilldown_segment,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/ml/train")
def api_train_ml(req: TrainMLRequest) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(req.dataset_id)
        return train_tabular_ml(
            entry.df,
            dataset_id=entry.dataset_id,
            target_col=req.target_col,
            feature_cols=req.feature_cols,
            task_type=req.task_type,
            model_type=req.model_type,
            test_size=req.test_size,
            cv_folds=req.cv_folds,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/ml/predict")
def api_predict_ml(req: PredictRowRequest) -> Dict[str, Any]:
    try:
        return predict_single_row(req.model_id, req.features)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/forecast/univariate")
def api_forecast_univariate(req: UnivariateForecastRequest) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(req.dataset_id)
        return forecast_univariate(
            entry.df,
            date_col=req.date_col,
            target_col=req.target_col,
            horizon=req.horizon,
            freq=req.freq,
            model_type=req.model_type,
            agg=req.agg,
            confidence=req.confidence,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/forecast/multivariate")
def api_forecast_multivariate(req: MultivariateForecastRequest) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(req.dataset_id)
        return forecast_multivariate(
            entry.df,
            date_col=req.date_col,
            target_cols=req.target_cols,
            horizon=req.horizon,
            freq=req.freq,
            model_type=req.model_type,
            agg=req.agg,
            lags=req.lags,
            confidence=req.confidence,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/analytics/ai-brief")
def api_ai_brief(dataset_id: Optional[str] = None) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(dataset_id)
        return generate_ai_executive_brief(entry)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/assistant/ollama-models")
async def api_ollama_models(base_url: Optional[str] = None) -> Dict[str, Any]:
    return await list_ollama_models(base_url=base_url)


@app.get("/api/assistant/suggestions")
def api_assistant_suggestions(dataset_id: Optional[str] = None) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(dataset_id)
        return {"suggestions": generate_dynamic_suggestions(entry)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/assistant/chat")
async def api_assistant_chat(req: AssistantRequest) -> Dict[str, Any]:
    try:
        entry = store.get_dataset(req.dataset_id)
        return await run_ai_assistant(entry, req.prompt, llm_config=req.llm_config, history=req.history)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# Serve production React build if present (so single-process deployment works seamlessly)
from pathlib import Path
from fastapi.staticfiles import StaticFiles

_dist_dir = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _dist_dir.exists() and _dist_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(_dist_dir), html=True), name="frontend")
