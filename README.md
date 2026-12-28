<<<<<<< HEAD
# Forecast AI — Industry Data Science, Analytics & Multivariate Forecasting
=======
# Forecast AI — Enterprise Data Science, Analytics & Multivariate Forecasting
>>>>>>> 66ec05f (Update Forecast AI code)

An end-to-end, industry-grade analytics, machine learning, and time-series forecasting platform with **zero hardcoded databases** and **local Ollama LLM intelligence**.

## Key Capabilities
<<<<<<< HEAD
- **Dynamic Data Hub**:
=======
- **Dynamic Data Connections (Zero Hardcoded DBs)**:
>>>>>>> 66ec05f (Update Forecast AI code)
  - Connect **PostgreSQL, MySQL, SQLite, DuckDB, SQL Server, or any Custom SQLAlchemy URI** directly from the UI, browse schemas/tables, preview rows, and execute read-only SQL queries.
  - Upload **CSV**, **Excel (`.xlsx` / `.xls` with multi-sheet selector)**, `.sqlite`, and `.duckdb` files.
  - Automatic schema profiling, datetime parsing, completeness & data quality scoring, and distribution histograms.
- **Cohort Evaluation**: Triangular cohort retention, active counts, cumulative LTV, and decay curves across Daily / Weekly / Monthly / Quarterly periods.
- **Trends & Anomaly Detection**: Rolling baseline, linear trendlines, half-over-half growth, and multi-method anomaly detection (**Rolling Z-Score**, **Robust MAD/IQR**, and **Isolation Forest ML**).
- **Segment Comparison**: Ranked multi-metric comparison, Pareto 80/20 concentration curves, box/IQR distributions, normalized multi-KPI radar, cross-tab heatmaps, and **ANOVA / Kruskal-Wallis statistical significance tests**.
- **Relationship Performance**: Pearson/Spearman/Kendall correlation heatmaps, interactive OLS scatter plots, and **Random Forest + Mutual Information Driver Analysis**.
- **Forecast & Predict**:
  - **Train Predictive Models**: Select any target column from the UI, benchmark **XGBoost, Random Forest, PyTorch LSTM, PyTorch GRU, Hist Gradient Boosting, Extra Trees, Ridge/Logistic Regression**, and run live **What-If single-row predictions**.
  - **Univariate Time-Series Forecasting**: LSTM, GRU, XGBoost, Random Forest, Ensemble, Holt-Winters, and SARIMAX with holdout backtesting & 95% confidence bands.
  - **Multivariate Time-Series Forecasting (Multiple Variables Together)**: Jointly forecast 2+ variables simultaneously using **Multivariate LSTM, Multivariate GRU, Multivariate XGBoost, Multivariate Random Forest, Ensemble, or VAR**, complete with **Granger Causality P-Value Matrix** and CSV export.
- **AI Assistant (Ollama + Dynamic Analytical Engine)**:
  - Dynamically generates starter analytical questions from the active dataset's actual columns.
  - Extracts real statistical/ML/DuckDB SQL insights on demand, renders interactive Plotly charts, and provides clear **Statistical Theory & Methodology** explanations powered by your local **Ollama** models (`OLLAMA_BASE_URL`, default `http://127.0.0.1:11434`).

## Running Locally
1. Run `.\start_app.ps1` (launches FastAPI backend on `http://127.0.0.1:8000` and Vite UI on `http://localhost:5173`).
2. Or visit `http://127.0.0.1:8000` directly once `uvicorn backend.main:app --port 8000` is running.
