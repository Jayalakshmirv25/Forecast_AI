"""Multi-domain verification of Forecast AI Dynamic Cohort Engine & Platform APIs."""
from __future__ import annotations

import io
import sqlite3
import tempfile
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_dynamic_cohort_and_platform() -> None:
    # 1. Health check
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    # 2. Manufacturing Quality Dataset (Pass/Fail, Station, Part No, Test Type, Units, LSL/USL)
    mfg_df = pd.DataFrame({
        "test_timestamp": pd.date_range("2025-03-01", periods=120, freq="D").strftime("%Y-%m-%d"),
        "serial_id": [f"SN-{1000+i}" for i in range(120)],
        "customer_part_number": [f"CP-450{(i % 4) + 1}" for i in range(120)],
        "station": [f"Station {(i % 3) + 1}" for i in range(120)],
        "test_type": ["Pressure" if i % 2 == 0 else "Voltage" for i in range(120)],
        "unit": ["mbar" if i % 2 == 0 else "V" for i in range(120)],
        "test_value": [30.0 + (i % 7) * 2.5 + (45.0 if i % 15 == 0 else 0.0) for i in range(120)],
        "result": ["Fail" if i % 10 == 0 else "Pass" for i in range(120)],
    })
    up_mfg = client.post(
        "/api/datasets/upload",
        files={"file": ("manufacturing_quality_cohort_dataset.csv", mfg_df.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert up_mfg.status_code == 200, up_mfg.text
    mfg_id = up_mfg.json()["dataset_id"]

    insp_mfg = client.get(f"/api/analytics/cohort/inspect?dataset_id={mfg_id}")
    assert insp_mfg.status_code == 200, insp_mfg.text
    rec_m = insp_mfg.json()["recommended"]
    assert rec_m["status_col"] == "result"
    assert rec_m["positive_value"] == "Pass"
    assert rec_m["cohort_col"] == "customer_part_number"

    # Mixed units -> safely warns & sets capability None
    eval_mixed = client.post(
        "/api/analytics/cohort/evaluate",
        json={
            "dataset_id": mfg_id,
            "date_col": rec_m["date_col"],
            "entity_col": rec_m["entity_col"],
            "cohort_col": "customer_part_number",
            "dimension_col": "station",
            "value_col": "test_value",
            "status_col": "result",
            "positive_value": "Pass",
            "unit_col": "unit",
            "lsl": 15.0,
            "usl": 50.0,
            "period": "W",
        },
    )
    assert eval_mixed.status_code == 200, eval_mixed.text
    assert eval_mixed.json()["data_quality"]["unit_warning"] is not None
    assert eval_mixed.json()["capability"] is None

    # Filtered to single unit -> real Cp/Cpk + drilldown
    eval_mfg = client.post(
        "/api/analytics/cohort/evaluate",
        json={
            "dataset_id": mfg_id,
            "date_col": rec_m["date_col"],
            "entity_col": rec_m["entity_col"],
            "cohort_col": "customer_part_number",
            "dimension_col": "station",
            "value_col": "test_value",
            "status_col": "result",
            "positive_value": "Pass",
            "unit_col": "unit",
            "lsl": 15.0,
            "usl": 50.0,
            "period": "W",
            "filters": {"dimensions": {"unit": ["mbar"]}},
            "drilldown_cohort": "CP-4501",
        },
    )
    assert eval_mfg.status_code == 200, eval_mfg.text
    em_j = eval_mfg.json()
    assert em_j["kpis"]["total_records"] == 60
    assert em_j["kpis"]["pass_rate_pct"] is not None
    assert em_j["capability"]["cp"] is not None
    assert em_j["capability"]["cpk"] is not None
    assert em_j["drilldown"]["cohort"] == "CP-4501"
    assert len(em_j["drilldown"]["records"]) > 0

    # 3. Retail/SaaS Time Cohort (SQLite DB connection + Time Period Cohort D/W/M/Q/Y)
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "retail.sqlite"
        conn = sqlite3.connect(db_path)
        df_ret = pd.DataFrame({
            "order_date": pd.date_range("2025-01-01", periods=120, freq="D").strftime("%Y-%m-%d"),
            "customer_id": [f"CUST_{(i // 30) * 6 + (i % 12)}" for i in range(120)],
            "region": ["NA" if i % 2 == 0 else "EU" for i in range(120)],
            "revenue": [200.0 + i * 3.5 for i in range(120)],
        })
        df_ret.to_sql("orders", conn, index=False, if_exists="replace")
        conn.close()

        imp = client.post(
            "/api/connections/import",
            json={"connection": {"db_type": "sqlite", "file_path": str(db_path)}, "table_name": "orders"},
        )
        assert imp.status_code == 200, imp.text
        ret_id = imp.json()["dataset_id"]

    insp_ret = client.get(f"/api/analytics/cohort/inspect?dataset_id={ret_id}")
    assert insp_ret.status_code == 200, insp_ret.text
    rec_r = insp_ret.json()["recommended"]

    for p in ("D", "W", "M", "Q", "Y"):
        ev_r = client.post(
            "/api/analytics/cohort/evaluate",
            json={
                "dataset_id": ret_id,
                "date_col": rec_r["date_col"],
                "entity_col": rec_r["entity_col"],
                "cohort_col": "__time__",
                "dimension_col": rec_r["dimension_col"],
                "value_col": rec_r["value_col"],
                "period": p,
            },
        )
        assert ev_r.status_code == 200, ev_r.text
        assert ev_r.json()["kpis"]["total_records"] == 120
        assert ev_r.json()["survival_matrix"] is not None

    # 4. Dynamic Trend & Anomaly Analysis (All 5 algorithms, D/W/M/Q/Y, Additive/Multiplicative)
    insp_tr_m = client.get(f"/api/analytics/trends/inspect?dataset_id={mfg_id}")
    assert insp_tr_m.status_code == 200, insp_tr_m.text
    rec_tm = insp_tr_m.json()["recommended"]
    assert rec_tm["metric"] == "__pass_rate__"

    for algo in ("isolation_forest", "zscore", "iqr", "lof", "rolling_stat"):
        for decomp in ("additive", "multiplicative"):
            ev_tm = client.post(
                "/api/analytics/trends/evaluate",
                json={
                    "dataset_id": mfg_id,
                    "date_col": rec_tm["date_col"],
                    "metric": rec_tm["metric"],
                    "granularity": "W",
                    "algorithm": algo,
                    "sensitivity_pct": 95.0,
                    "decomposition_mode": decomp,
                    "category_col": rec_tm["category_col"],
                    "secondary_col": rec_tm["secondary_col"],
                    "status_col": rec_tm["status_col"],
                    "positive_value": rec_tm["positive_value"],
                },
            )
            assert ev_tm.status_code == 200, ev_tm.text
            j_tm = ev_tm.json()
            assert j_tm["kpis"]["total_observations"] == 120
            assert j_tm["decomposition"]["available"] is True
            assert len(j_tm["category_analysis"]) == 3
            assert len(j_tm["insights"]) >= 1
            assert len(j_tm["recommended_actions"]) >= 1

    # Numeric metric + D/W/M granularities + date preset on Retail dataset
    insp_tr_r = client.get(f"/api/analytics/trends/inspect?dataset_id={ret_id}")
    assert insp_tr_r.status_code == 200, insp_tr_r.text
    rec_tr = insp_tr_r.json()["recommended"]
    for gran in ("D", "W", "M"):
        ev_tr = client.post(
            "/api/analytics/trends/evaluate",
            json={
                "dataset_id": ret_id,
                "date_col": rec_tr["date_col"],
                "metric": "revenue",
                "granularity": gran,
                "agg": "sum",
                "algorithm": "isolation_forest",
                "sensitivity_pct": 90.0,
                "category_col": rec_tr["category_col"],
                "date_preset": "last_90d" if gran == "D" else "all",
            },
        )
        assert ev_tr.status_code == 200, ev_tr.text
        assert ev_tr.json()["kpis"]["trend_direction"] in ("Increasing", "Decreasing", "Seasonal", "Stable")

    # 5. Unified Segment & Relationship Intelligence (Manufacturing + Retail)
    insp_sr_m = client.get(f"/api/analytics/segment-relationship/inspect?dataset_id={mfg_id}")
    assert insp_sr_m.status_code == 200, insp_sr_m.text
    rec_sm = insp_sr_m.json()["recommended"]
    ev_sr_m = client.post(
        "/api/analytics/segment-relationship/evaluate",
        json={
            "dataset_id": mfg_id,
            "segment_col": "station",
            "metric_col": rec_sm["metric_col"],
            "secondary_col": "customer_part_number",
            "date_col": rec_sm["date_col"],
            "status_col": rec_sm["status_col"],
            "positive_value": rec_sm["positive_value"],
            "corr_method": "pearson",
            "granularity": "W",
            "drilldown_segment": "Station 1",
        },
    )
    assert ev_sr_m.status_code == 200, ev_sr_m.text
    jsm = ev_sr_m.json()
    assert jsm["kpis"]["total_segments"] == 3
    assert jsm["relationships"]["available"] is True
    assert jsm["cross_tab"] is not None
    assert jsm["drilldown"]["segment"] == "Station 1"
    assert len(jsm["insights"]) >= 1
    assert len(jsm["recommended_actions"]) >= 1

    print("ALL DYNAMIC COHORT, TREND & ANOMALY, SEGMENT & RELATIONSHIP TESTS PASSED!")


if __name__ == "__main__":
    test_dynamic_cohort_and_platform()
