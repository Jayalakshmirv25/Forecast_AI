# PulseAI Studio — Industry Data Science, Analytics & Multivariate Forecasting

An end-to-end, industry-grade analytics, machine learning, and time-series forecasting platform with **zero hardcoded databases**. Connect any SQL database or upload CSV/Excel files directly from the UI.

## Key Capabilities
- **Dynamic Data Hub (No Hardcoded DBs)**:
  - Connect **PostgreSQL, MySQL, SQLite, DuckDB, SQL Server, or any Custom SQLAlchemy URI** directly from the UI, browse schemas/tables, preview rows, and execute read-only SQL queries.
  - Upload **CSV**, **Excel (`.xlsx` / `.xls` with multi-sheet selector)**, `.sqlite`, and `.duckdb` files.
  - Automatic schema profiling, datetime parsing, completeness & data quality scoring, and distribution histograms.
- **Cohort Evaluation**: Triangular cohort retention, active counts, cumulative LTV, and decay curves across Daily / Weekly / Monthly / Quarterly periods.
- **Trends & Anomaly Detection**: Rolling baseline, linear trendlines, half-over-half growth, and multi-method anomaly detection (**Rolling Z-Score**, **Robust MAD/IQR**, and **Isolation Forest ML**).
- **Segment Comparison**: Ranked multi-metric comparison, Pareto 80/20 concentration curves, box/IQR distributions, normalized multi-KPI radar, cross-tab heatmaps, and **ANOVA / Kruskal-Wallis statistical significance tests**.
- **Relationship Performance**: Pearson/Spearman/Kendall correlation heatmaps, interactive OLS scatter plots, and **Random Forest + Mutual Information Driver Analysis**.
- **Forecast & Prediction Lab**:
  - **Train Predictive Models**: Select any target column from the UI, pick features, benchmark **Gradient Boosting, Random Forest, Extra Trees, Ridge/Logistic Regression**, inspect actual-vs-predicted / confusion matrix, and run live **What-If single-row predictions**.
  - **Univariate Time-Series Forecasting**: Holt-Winters, SARIMAX, ML Lag + Fourier GBM, and Ensemble with holdout backtesting & 95% confidence bands.
  - **Multivariate Time-Series Forecasting (Multiple Variables Together)**: Jointly forecast 2+ variables simultaneously using **VAR (Vector Autoregression)** or **Multi-Output Gradient Boosting / Random Forest / Ridge**, complete with **Granger Causality P-Value Matrix**, synchronized normalized/absolute plots, per-variable backtest accuracy, and CSV export.
- **AI Assistant**: Built-in statistical & DuckDB SQL data scientist copilot with inline charts and optional OpenAI/Gemini API key enhancement.

## Running Locally
1. Run `.\start_app.ps1` (or start backend `.\.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000` and frontend `cd frontend && npm run dev`).
2. Or serve the built production UI directly from FastAPI at `http://127.0.0.1:8000`.
