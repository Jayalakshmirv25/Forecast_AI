from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import duckdb
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, inspect, text

from backend.config import settings
from backend.services.profiler import auto_parse_datetimes, infer_column_roles
from backend.state import DatasetEntry, new_id, sanitize_for_json, store

UPLOAD_DIR = settings.upload_dir


def build_sqlalchemy_url(config: Dict[str, Any]) -> str:
    """Dynamically construct a SQLAlchemy connection URL from UI connection inputs (zero hardcoded DBs)."""
    db_type = (config.get("db_type") or "").strip().lower()
    raw_url = (config.get("connection_url") or "").strip()

    if db_type == "custom" or raw_url:
        if not raw_url:
            raise ValueError("Connection URL is required for custom database connection.")
        return raw_url

    if db_type == "sqlite":
        file_path = (config.get("file_path") or config.get("database") or "").strip()
        if not file_path:
            raise ValueError("SQLite database file path is required.")
        normalized = Path(file_path).as_posix()
        return f"sqlite:///{normalized}"

    if db_type == "duckdb":
        file_path = (config.get("file_path") or config.get("database") or "").strip()
        if not file_path:
            raise ValueError("DuckDB file path is required.")
        normalized = Path(file_path).as_posix()
        return f"duckdb:///{normalized}"

    host = (config.get("host") or "").strip()
    if not host:
        raise ValueError("Database host is required.")
    database = (config.get("database") or "").strip()
    username = quote_plus((config.get("username") or "").strip())
    password = quote_plus((config.get("password") or "").strip())
    port = config.get("port")

    if not database:
        raise ValueError("Database name is required.")

    auth = f"{username}:{password}@" if username else ""

    if db_type in ("postgresql", "postgres"):
        p = int(port) if port else 5432
        sslmode = (config.get("sslmode") or "").strip()
        qs = f"?sslmode={sslmode}" if sslmode else ""
        return f"postgresql+psycopg2://{auth}{host}:{p}/{database}{qs}"

    if db_type == "mysql":
        p = int(port) if port else 3306
        return f"mysql+pymysql://{auth}{host}:{p}/{database}"

    if db_type in ("mssql", "sqlserver"):
        p = int(port) if port else 1433
        driver = quote_plus(config.get("driver") or "ODBC Driver 17 for SQL Server")
        return f"mssql+pyodbc://{auth}{host}:{p}/{database}?driver={driver}"

    raise ValueError(f"Unsupported database type '{db_type}'. Use postgresql, mysql, sqlite, duckdb, mssql, or custom.")


def _is_duckdb(config: Dict[str, Any]) -> bool:
    db_type = (config.get("db_type") or "").strip().lower()
    raw_url = (config.get("connection_url") or "").strip().lower()
    return db_type == "duckdb" or raw_url.startswith("duckdb://")


def _duckdb_path(config: Dict[str, Any]) -> str:
    raw_url = (config.get("connection_url") or "").strip()
    if raw_url.lower().startswith("duckdb:///"):
        return raw_url[len("duckdb:///"):]
    return (config.get("file_path") or config.get("database") or "").strip()


def test_and_list_tables(config: Dict[str, Any]) -> Dict[str, Any]:
    """Test a dynamic database connection and return available schemas and tables."""
    if _is_duckdb(config):
        path = _duckdb_path(config)
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"DuckDB file not found: '{path}'")
        conn = duckdb.connect(path, read_only=True)
        try:
            tables_df = conn.execute(
                "SELECT table_schema, table_name, table_type FROM information_schema.tables "
                "WHERE table_schema NOT IN ('information_schema', 'pg_catalog') ORDER BY table_schema, table_name"
            ).fetchdf()
            tables = []
            for _, row in tables_df.iterrows():
                schema = row["table_schema"]
                name = row["table_name"]
                fq = f'"{schema}"."{name}"' if schema else f'"{name}"'
                try:
                    cnt = int(conn.execute(f"SELECT COUNT(*) FROM {fq}").fetchone()[0])
                except Exception:
                    cnt = None
                tables.append({
                    "schema": schema,
                    "table": name,
                    "full_name": f"{schema}.{name}" if schema and schema != "main" else name,
                    "type": str(row["table_type"]),
                    "row_count": cnt,
                })
            return sanitize_for_json({
                "status": "connected",
                "dialect": "duckdb",
                "tables": tables,
            })
        finally:
            conn.close()

    url = build_sqlalchemy_url(config)
    if url.startswith("sqlite:///"):
        sqlite_path = url[len("sqlite:///"):]
        if sqlite_path != ":memory:" and not os.path.exists(sqlite_path):
            raise FileNotFoundError(f"SQLite file not found: '{sqlite_path}'")

    engine = create_engine(
        url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": settings.default_db_connect_timeout}
        if "postgresql" in url or "mysql" in url
        else {},
    )
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        insp = inspect(engine)
        schemas = insp.get_schema_names()
        tables: List[Dict[str, Any]] = []
        skip_schemas = {"information_schema", "pg_catalog", "mysql", "performance_schema", "sys"}
        for schema in schemas:
            if schema.lower() in skip_schemas:
                continue
            for tbl in insp.get_table_names(schema=schema):
                full_name = f"{schema}.{tbl}" if schema not in ("main", "public", "dbo", "") else tbl
                tables.append({
                    "schema": schema,
                    "table": tbl,
                    "full_name": full_name,
                    "type": "TABLE",
                    "row_count": None,
                })
            try:
                for view in insp.get_view_names(schema=schema):
                    full_name = f"{schema}.{view}" if schema not in ("main", "public", "dbo", "") else view
                    tables.append({
                        "schema": schema,
                        "table": view,
                        "full_name": full_name,
                        "type": "VIEW",
                        "row_count": None,
                    })
            except Exception:
                pass
        # Fallback if get_schema_names returned nothing or single default
        if not tables:
            for tbl in insp.get_table_names():
                tables.append({"schema": "default", "table": tbl, "full_name": tbl, "type": "TABLE", "row_count": None})

        return sanitize_for_json({
            "status": "connected",
            "dialect": engine.dialect.name,
            "tables": tables,
        })
    finally:
        engine.dispose()


def _validate_safe_identifier(name: str) -> str:
    """Validate table/schema names against basic SQL injection characters."""
    if not re.match(r"^[A-Za-z0-9_.\-\s\"`\[\]]+$", name):
        raise ValueError(f"Invalid identifier: {name}")
    return name


def query_database(config: Dict[str, Any], table_name: Optional[str] = None, sql_query: Optional[str] = None, limit: Optional[int] = None) -> pd.DataFrame:
    """Execute a table read or user-supplied SELECT query against the dynamic database."""
    if not table_name and not sql_query:
        raise ValueError("Specify either a table_name or a custom SQL query.")

    if sql_query:
        q_clean = sql_query.strip().rstrip(";")
        first_word = q_clean.split()[0].lower() if q_clean else ""
        if first_word not in ("select", "with", "pragma", "show", "describe"):
            raise ValueError("Only read-only SELECT / WITH queries are permitted from the Analytics UI.")
        query = f"SELECT * FROM ({q_clean}) AS _sub LIMIT {int(limit)}" if limit and first_word in ("select", "with") else q_clean
    else:
        _validate_safe_identifier(table_name or "")
        parts = [p.strip().strip('"').strip('`') for p in (table_name or "").split(".") if p.strip()]
        quoted = ".".join(f'"{p}"' for p in parts)
        query = f"SELECT * FROM {quoted}" + (f" LIMIT {int(limit)}" if limit else "")

    if _is_duckdb(config):
        path = _duckdb_path(config)
        conn = duckdb.connect(path, read_only=True)
        try:
            return conn.execute(query).fetchdf()
        finally:
            conn.close()

    url = build_sqlalchemy_url(config)
    engine = create_engine(url, pool_pre_ping=True)
    try:
        with engine.connect() as conn:
            return pd.read_sql_query(text(query), conn)
    finally:
        engine.dispose()


def register_dataframe(df: pd.DataFrame, name: str, source_type: str, source_detail: str) -> Dict[str, Any]:
    """Clean, auto-parse datetimes, profile, and register a dataframe in the workspace store."""
    if df.empty:
        raise ValueError("The loaded dataset contains 0 rows.")
    df.columns = [str(c).strip() for c in df.columns]
    df, parsed_dates = auto_parse_datetimes(df)
    profile = infer_column_roles(df)
    ds_id = new_id("ds")
    entry = DatasetEntry(
        dataset_id=ds_id,
        name=name,
        source_type=source_type,
        source_detail=source_detail,
        df=df,
        profile=profile,
    )
    store.add_dataset(entry)
    preview = df.head(settings.preview_rows).to_dict(orient="records")
    return sanitize_for_json({
        "dataset_id": ds_id,
        "name": name,
        "source_type": source_type,
        "source_detail": source_detail,
        "parsed_date_columns": parsed_dates,
        "profile": profile,
        "preview": preview,
    })


def inspect_excel_sheets(file_bytes: bytes) -> List[str]:
    xl = pd.ExcelFile(io.BytesIO(file_bytes))
    return [str(s) for s in xl.sheet_names]


def load_uploaded_file(filename: str, file_bytes: bytes, sheet_name: Optional[str] = None) -> Dict[str, Any]:
    """Load CSV, Excel (.xlsx/.xls), or SQLite/DuckDB file uploaded via UI."""
    ext = Path(filename).suffix.lower()

    if ext == ".csv":
        try:
            df = pd.read_csv(io.BytesIO(file_bytes))
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding="latin-1")
        return register_dataframe(df, name=Path(filename).stem, source_type="csv", source_detail=filename)

    if ext in (".xlsx", ".xls"):
        sheets = inspect_excel_sheets(file_bytes)
        chosen_sheet = sheet_name if (sheet_name and sheet_name in sheets) else sheets[0]
        df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=chosen_sheet)
        ds_name = f"{Path(filename).stem} ({chosen_sheet})" if len(sheets) > 1 else Path(filename).stem
        res = register_dataframe(df, name=ds_name, source_type="excel", source_detail=f"{filename} -> {chosen_sheet}")
        res["available_sheets"] = sheets
        res["loaded_sheet"] = chosen_sheet
        return res

    if ext in (".db", ".sqlite", ".sqlite3", ".duckdb"):
        dest = UPLOAD_DIR / f"{new_id('db')}_{Path(filename).name}"
        dest.write_bytes(file_bytes)
        db_type = "duckdb" if ext == ".duckdb" else "sqlite"
        conn_info = test_and_list_tables({"db_type": db_type, "file_path": str(dest.resolve())})
        return sanitize_for_json({
            "requires_table_selection": True,
            "db_type": db_type,
            "file_path": str(dest.resolve()),
            "tables": conn_info["tables"],
        })

    raise ValueError(f"Unsupported file format '{ext}'. Upload .csv, .xlsx, .xls, .sqlite, .db, or .duckdb.")


def generate_optional_demo_dataset(kind: str = "saas_revenue") -> Dict[str, Any]:
    """Optional on-demand synthetic dataset generator (triggered ONLY by explicit user button)."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=365, freq="D")

    if kind == "retail_multivariate":
        # Rich multivariate retail time series + customer segments + cohorts
        n_rows = 2400
        order_dates = rng.choice(dates, size=n_rows)
        customers = [f"CUST_{i:04d}" for i in rng.integers(1, 350, size=n_rows)]
        segments = rng.choice(["Enterprise", "Mid-Market", "SMB", "Consumer"], size=n_rows, p=[0.2, 0.3, 0.3, 0.2])
        regions = rng.choice(["North America", "Europe", "APAC", "LATAM"], size=n_rows, p=[0.42, 0.28, 0.2, 0.1])
        channels = rng.choice(["Organic", "Paid Search", "Partner", "Social"], size=n_rows, p=[0.35, 0.3, 0.2, 0.15])

        seg_mult = {"Enterprise": 3.4, "Mid-Market": 2.0, "SMB": 1.15, "Consumer": 0.75}
        records = []
        for i in range(n_rows):
            d = pd.Timestamp(order_dates[i])
            day_idx = (d - dates[0]).days
            seasonal = 1.0 + 0.22 * np.sin(2 * np.pi * day_idx / 30.0) + 0.15 * np.sin(2 * np.pi * day_idx / 7.0)
            trend = 1.0 + 0.0012 * day_idx
            seg = segments[i]
            ad_spend = max(15.0, rng.normal(120 * seasonal * (1.2 if channels[i] == "Paid Search" else 0.7), 28))
            sessions = int(max(5, ad_spend * rng.uniform(0.8, 1.5) + rng.normal(35, 10)))
            units = int(max(1, rng.poisson(2.2 * seg_mult[seg])))
            discount_pct = round(float(np.clip(rng.normal(0.08, 0.05), 0.0, 0.35)), 3)
            base_price = 65.0 * seg_mult[seg] * seasonal * trend
            revenue = round(units * base_price * (1 - discount_pct) + 0.85 * ad_spend + rng.normal(0, 25), 2)
            cost = round(revenue * rng.uniform(0.42, 0.58) + ad_spend * 0.4, 2)
            profit = round(revenue - cost, 2)
            churn_risk = 1 if (discount_pct > 0.22 and profit < 40) or rng.random() < 0.08 else 0

            # Inject realistic anomalies on specific days
            if day_idx in (95, 210, 312):
                revenue = round(revenue * 2.8, 2)
                profit = round(profit * 2.4, 2)
            elif day_idx in (150, 275):
                revenue = round(revenue * 0.25, 2)
                profit = round(profit - 180, 2)

            records.append({
                "order_date": d,
                "customer_id": customers[i],
                "segment": seg,
                "region": regions[i],
                "channel": channels[i],
                "ad_spend": round(float(ad_spend), 2),
                "web_sessions": sessions,
                "units_sold": units,
                "discount_rate": discount_pct,
                "revenue": max(10.0, float(revenue)),
                "cost": max(5.0, float(cost)),
                "profit": float(profit),
                "churned": churn_risk,
            })

        df = pd.DataFrame(records).sort_values("order_date").reset_index(drop=True)
        return register_dataframe(df, name="Sample_Retail_Revenue_Analytics", source_type="demo", source_detail="Synthetic Multi-Variable Retail Dataset (2,400 rows)")

    # Default: SaaS subscription cohort + multivariate KPI dataset
    n_customers = 420
    signup_dates = pd.to_datetime(rng.choice(pd.date_range("2025-01-01", "2025-10-01", freq="D"), size=n_customers))
    plans = rng.choice(["Starter", "Growth", "Enterprise"], size=n_customers, p=[0.45, 0.35, 0.20])
    regions = rng.choice(["US-East", "US-West", "EU", "APAC"], size=n_customers, p=[0.35, 0.25, 0.25, 0.15])
    plan_mrr = {"Starter": 49.0, "Growth": 199.0, "Enterprise": 799.0}
    plan_retain = {"Starter": 0.72, "Growth": 0.84, "Enterprise": 0.93}

    rows = []
    for cid in range(n_customers):
        cust_id = f"USR_{cid + 1001}"
        s_date = signup_dates[cid]
        plan = plans[cid]
        reg = regions[cid]
        active = True
        for m in range(12):
            evt_date = s_date + pd.DateOffset(months=m)
            if evt_date > pd.Timestamp("2025-12-31"):
                break
            if m > 0 and rng.random() > plan_retain[plan]:
                active = False
            if not active:
                break
            mkt_spend = round(float(max(10.0, plan_mrr[plan] * rng.uniform(0.15, 0.35) + rng.normal(15, 5))), 2)
            usage_hours = round(float(max(1.0, (12 if plan == "Starter" else 35 if plan == "Growth" else 90) * rng.uniform(0.6, 1.5))), 1)
            support_tickets = int(rng.poisson(0.6 if plan == "Enterprise" else 1.1))
            expansion = rng.normal(1.03 ** m, 0.08)
            mrr = round(float(max(19.0, plan_mrr[plan] * expansion + rng.normal(0, 12))), 2)
            if evt_date.month == 8 and evt_date.day in (14, 15):
                mrr = round(mrr * 2.5, 2)
            nps = int(np.clip(rng.normal(8.4 - 0.8 * support_tickets, 1.4), 1, 10))
            rows.append({
                "event_date": evt_date,
                "customer_id": cust_id,
                "plan_tier": plan,
                "region": reg,
                "marketing_spend": mkt_spend,
                "active_usage_hours": usage_hours,
                "support_tickets": support_tickets,
                "nps_score": nps,
                "mrr_revenue": mrr,
                "retained": 1,
            })

    df = pd.DataFrame(rows).sort_values("event_date").reset_index(drop=True)
    return register_dataframe(df, name="Sample_SaaS_Cohort_Metrics", source_type="demo", source_detail="Synthetic SaaS Cohort & KPI Dataset")
