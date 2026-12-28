from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class AppSettings:
    """Centralized, environment-configurable settings for Forecast AI."""

    app_title: str = os.getenv("FORECAST_AI_TITLE", "Forecast AI — Enterprise Data Science & Multivariate Forecasting")
    app_version: str = os.getenv("FORECAST_AI_VERSION", "1.0.0")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    ollama_timeout_sec: float = float(os.getenv("OLLAMA_TIMEOUT_SEC", "90.0"))
    upload_dir: Path = Path(os.getenv("FORECAST_AI_UPLOAD_DIR", "workspace_uploads"))
    cors_origins: List[str] = field(
        default_factory=lambda: [
            o.strip()
            for o in os.getenv("FORECAST_AI_CORS_ORIGINS", "*").split(",")
            if o.strip()
        ]
    )

    # Dynamic analytics & sampling limits
    preview_rows: int = int(os.getenv("FORECAST_AI_PREVIEW_ROWS", "50"))
    max_cohort_periods: int = int(os.getenv("FORECAST_AI_MAX_COHORT_PERIODS", "24"))
    max_segment_categories: int = int(os.getenv("FORECAST_AI_MAX_SEGMENTS", "15"))
    max_boxplot_points: int = int(os.getenv("FORECAST_AI_MAX_BOXPLOT_POINTS", "300"))
    max_scatter_points: int = int(os.getenv("FORECAST_AI_MAX_SCATTER_POINTS", "1200"))
    max_driver_sample: int = int(os.getenv("FORECAST_AI_MAX_DRIVER_SAMPLE", "3000"))
    default_db_connect_timeout: int = int(os.getenv("FORECAST_AI_DB_TIMEOUT", "8"))


settings = AppSettings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)
