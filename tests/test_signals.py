from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from main import app
from scripts.generate_synthetic_signals import generate_synthetic_signals
import signals_service


def test_generate_synthetic_signals_deterministic(tmp_path):
    out1 = tmp_path / "syn1.csv"
    out2 = tmp_path / "syn2.csv"
    df1 = generate_synthetic_signals(output_path=out1, seed=42)
    df2 = generate_synthetic_signals(output_path=out2, seed=42)

    assert len(df1) >= 58
    assert (df1["source"] == "synthetic").all()
    assert df1.equals(df2)
    assert {"pharmacy_antipyretic_sales_index", "school_absenteeism_rate_pct"}.issubset(df1.columns)


def test_google_trends_falls_back_to_cache_on_error(tmp_path):
    cache_file = tmp_path / "google_trends_pk.csv"
    pd.DataFrame({
        "date": ["2024-01-01", "2024-02-01"],
        "dengue_search_index": [10.0, 12.0],
        "dengue_symptoms_index": [2.0, 3.0],
        "typhoid_search_index": [35.0, 40.0],
        "typhoid_fever_index": [5.0, 6.0],
        "geo": ["PK", "PK"],
        "source": ["google_trends_pk", "google_trends_pk"],
    }).to_csv(cache_file, index=False)

    with patch("pytrends.request.TrendReq", side_effect=RuntimeError("429 Too Many Requests")):
        res = signals_service.fetch_google_trends_pk(force_refresh=True, cache_path=cache_file)

    assert res["fetch_status"] == "cached_fallback"
    assert len(res["df"]) == 2
    assert "429 Too Many Requests" in (res["warning"] or "")


def test_multisource_signals_endpoint():
    with TestClient(app) as client:
        resp = client.get("/api/v1/signals/multisource")
        assert resp.status_code == 200
        data = resp.json()
        assert data["google_trends"]["source"] == "google_trends_pk"
        assert data["synthetic_signals"]["source"] == "synthetic"
        assert data["total_months"] >= 58
        assert isinstance(data["series"], list) and len(data["series"]) == data["total_months"]
        assert "exogenous_backtest" in data
