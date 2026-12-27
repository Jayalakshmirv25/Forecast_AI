from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy/pandas/NaN/Inf values into JSON-safe Python primitives."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return round(val, 6) if abs(val) < 1e12 else val
    if isinstance(obj, (pd.Timestamp, datetime)):
        if pd.isna(obj):
            return None
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if pd.isna(obj):
        return None
    return obj


@dataclass
class DatasetEntry:
    dataset_id: str
    name: str
    source_type: str  # 'csv', 'excel', 'postgresql', 'mysql', 'sqlite', 'duckdb', 'custom_sql', 'demo'
    source_detail: str
    df: pd.DataFrame
    profile: Dict[str, Any]
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


@dataclass
class TrainedModelEntry:
    model_id: str
    dataset_id: str
    task_type: str
    model_name: str
    target_col: str
    feature_cols: List[str]
    pipeline: Any
    feature_metadata: Dict[str, Any]
    metrics: Dict[str, Any]
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


class WorkspaceStore:
    """In-memory registry for dynamically loaded datasets, saved DB configs (session only), and trained ML models."""

    def __init__(self) -> None:
        self.datasets: Dict[str, DatasetEntry] = {}
        self.active_dataset_id: Optional[str] = None
        self.models: Dict[str, TrainedModelEntry] = {}

    def add_dataset(self, entry: DatasetEntry) -> DatasetEntry:
        self.datasets[entry.dataset_id] = entry
        self.active_dataset_id = entry.dataset_id
        return entry

    def get_dataset(self, dataset_id: Optional[str] = None) -> DatasetEntry:
        target_id = dataset_id or self.active_dataset_id
        if not target_id or target_id not in self.datasets:
            raise KeyError("No active dataset found. Please upload a file or connect a database first.")
        return self.datasets[target_id]

    def list_datasets(self) -> List[Dict[str, Any]]:
        result = []
        for ds in self.datasets.values():
            result.append({
                "dataset_id": ds.dataset_id,
                "name": ds.name,
                "source_type": ds.source_type,
                "source_detail": ds.source_detail,
                "rows": int(len(ds.df)),
                "columns": int(len(ds.df.columns)),
                "created_at": ds.created_at,
                "is_active": ds.dataset_id == self.active_dataset_id,
            })
        return result

    def delete_dataset(self, dataset_id: str) -> None:
        if dataset_id in self.datasets:
            del self.datasets[dataset_id]
        if self.active_dataset_id == dataset_id:
            self.active_dataset_id = next(iter(self.datasets.keys()), None)

    def add_model(self, model_entry: TrainedModelEntry) -> TrainedModelEntry:
        self.models[model_entry.model_id] = model_entry
        return model_entry

    def get_model(self, model_id: str) -> TrainedModelEntry:
        if model_id not in self.models:
            raise KeyError(f"Trained model '{model_id}' not found.")
        return self.models[model_id]


store = WorkspaceStore()


def new_id(prefix: str = "ds") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"
