"""
Multi-source syndromic signals service:
  1. Real external signals: Google Trends Pakistan (geo="PK") cached to
     Datasets/external/google_trends_pk.csv with graceful fallback on rate limits.
  2. Auxiliary community indicators: synthetic pharmacy OTC sales & school absenteeism
     (Datasets/synthetic/synthetic_signals.csv), strictly tagged source="synthetic".
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

import config
from scripts.generate_synthetic_signals import generate_synthetic_signals
from training.train_typhoid_forecast import load_typhoid_monthly_series


def _fetch_group(pt, keywords: list, timeframe: str, geo: str) -> pd.DataFrame:
    pt.build_payload(keywords, timeframe=timeframe, geo=geo)
    df = pt.interest_over_time()
    if df is None or df.empty:
        return pd.DataFrame()
    if "isPartial" in df.columns:
        df = df.drop(columns=["isPartial"])
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    # Resample weekly/daily responses cleanly to Month Start (MS)
    monthly = df.resample("MS").mean().round(2)
    monthly.index.name = "date"
    return monthly


def fetch_google_trends_pk(
    force_refresh: bool = False,
    start_date: str = "2020-10-01",
    end_date: str = "2026-06-30",
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Loads cached Google Trends (PK) CSV or refreshes live via pytrends.
    Falls back cleanly to cache if pytrends is unavailable or rate-limited.
    """
    target_cache = Path(cache_path) if cache_path else config.GOOGLE_TRENDS_CACHE
    target_cache.parent.mkdir(parents=True, exist_ok=True)

    if target_cache.exists() and not force_refresh:
        cached_df = pd.read_csv(target_cache)
        return {
            "df": cached_df,
            "fetch_status": "cached",
            "warning": None,
            "cache_path": str(target_cache),
        }

    timeframe = f"{start_date} {end_date}"
    try:
        from pytrends.request import TrendReq

        pt = TrendReq(hl="en-US", tz=300, timeout=(10, 25))
        df_dengue = _fetch_group(pt, ["dengue", "dengue symptoms"], timeframe=timeframe, geo="PK")
        time.sleep(1.0)
        df_typhoid = _fetch_group(pt, ["typhoid", "typhoid fever"], timeframe=timeframe, geo="PK")

        if df_dengue.empty or df_typhoid.empty:
            raise RuntimeError("Empty dataframe returned from Google Trends.")

        joined = df_dengue.join(df_typhoid, how="outer").sort_index().fillna(0.0)
        out = pd.DataFrame({
            "date": joined.index.strftime("%Y-%m-%d"),
            "dengue_search_index": pd.to_numeric(joined.get("dengue", 0.0), errors="coerce").fillna(0.0).round(2),
            "dengue_symptoms_index": pd.to_numeric(joined.get("dengue symptoms", 0.0), errors="coerce").fillna(0.0).round(2),
            "typhoid_search_index": pd.to_numeric(joined.get("typhoid", 0.0), errors="coerce").fillna(0.0).round(2),
            "typhoid_fever_index": pd.to_numeric(joined.get("typhoid fever", 0.0), errors="coerce").fillna(0.0).round(2),
            "geo": "PK",
            "source": "google_trends_pk",
        })
        out.to_csv(target_cache, index=False)
        return {
            "df": out,
            "fetch_status": "live",
            "warning": None,
            "cache_path": str(target_cache),
        }
    except Exception as exc:
        if target_cache.exists():
            cached_df = pd.read_csv(target_cache)
            return {
                "df": cached_df,
                "fetch_status": "cached_fallback",
                "warning": f"Live Google Trends fetch failed ({exc}); serving cached Pakistan series.",
                "cache_path": str(target_cache),
            }
        return {
            "df": pd.DataFrame(
                columns=[
                    "date",
                    "dengue_search_index",
                    "dengue_symptoms_index",
                    "typhoid_search_index",
                    "typhoid_fever_index",
                    "geo",
                    "source",
                ]
            ),
            "fetch_status": "unavailable",
            "warning": f"Google Trends unavailable and no local cache exists: {exc}",
            "cache_path": str(target_cache),
        }


def load_synthetic_signals(path: Optional[Path] = None) -> pd.DataFrame:
    target = Path(path) if path else config.SYNTHETIC_SIGNALS_DATA
    if not target.exists():
        return generate_synthetic_signals(output_path=target)
    df = pd.read_csv(target)
    if "source" not in df.columns:
        df["source"] = "synthetic"
    return df


def _safe_pearson(a: pd.Series, b: pd.Series) -> Optional[float]:
    pair = pd.concat([pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")], axis=1).dropna()
    if len(pair) < 6 or pair.iloc[:, 0].std() <= 1e-9 or pair.iloc[:, 1].std() <= 1e-9:
        return None
    return round(float(pair.iloc[:, 0].corr(pair.iloc[:, 1])), 4)


def get_multisource_signals(refresh_trends: bool = False) -> Dict[str, Any]:
    """
    Returns aligned Google Trends (geo="PK") and synthetic pharmacy/absenteeism signals
    alongside historical disease counts, Pearson correlations, and exogenous backtest metrics.
    """
    trends_res = fetch_google_trends_pk(force_refresh=refresh_trends)
    trends_df = trends_res["df"].copy()
    synth_df = load_synthetic_signals().copy()

    dengue_df = pd.read_csv(config.DENGUE_TS_DATA)
    dengue_df["date"] = pd.to_datetime(dengue_df["ds"]).dt.strftime("%Y-%m-%d")
    dengue_df = dengue_df.rename(columns={"y": "dengue_cases"})[["date", "dengue_cases"]]

    typhoid_df = load_typhoid_monthly_series()
    typhoid_df["date"] = pd.to_datetime(typhoid_df["ds"]).dt.strftime("%Y-%m-%d")
    typhoid_df = typhoid_df.rename(columns={"y": "typhoid_cases"})[["date", "typhoid_cases"]]

    # Merge into unified correlation frame
    base_cols = synth_df[[
        "date",
        "pharmacy_antipyretic_sales_index",
        "pharmacy_ors_sales_index",
        "school_absenteeism_rate_pct",
        "source",
    ]].rename(columns={"source": "synthetic_source"})

    merged = (
        base_cols.merge(dengue_df, on="date", how="left")
        .merge(typhoid_df, on="date", how="left")
    )
    if not trends_df.empty:
        merged = merged.merge(
            trends_df[[
                "date",
                "dengue_search_index",
                "dengue_symptoms_index",
                "typhoid_search_index",
                "typhoid_fever_index",
                "source",
            ]].rename(columns={"source": "trends_source"}),
            on="date",
            how="left",
        )
    else:
        for col in ["dengue_search_index", "dengue_symptoms_index", "typhoid_search_index", "typhoid_fever_index"]:
            merged[col] = None
        merged["trends_source"] = "unavailable"

    merged = merged.sort_values("date").reset_index(drop=True)

    correlations = {
        "dengue_vs_google_trends": _safe_pearson(merged["dengue_cases"], merged["dengue_search_index"]),
        "typhoid_vs_google_trends": _safe_pearson(merged["typhoid_cases"], merged["typhoid_search_index"]),
        "dengue_vs_synthetic_pharmacy": _safe_pearson(merged["dengue_cases"], merged["pharmacy_antipyretic_sales_index"]),
        "typhoid_vs_synthetic_absenteeism": _safe_pearson(merged["typhoid_cases"], merged["school_absenteeism_rate_pct"]),
    }

    exogenous_eval = {}
    report_path = config.SAVED_MODELS_DIR / "evaluation_report.json"
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            exogenous_eval = report.get("exogenous_signals", {})
        except Exception:
            exogenous_eval = {}

    # JSON-safe records
    clean_records = json.loads(merged.to_json(orient="records"))

    return {
        "total_months": len(clean_records),
        "google_trends": {
            "source": "google_trends_pk",
            "geo": "PK",
            "fetch_status": trends_res["fetch_status"],
            "warning": trends_res["warning"],
            "disclaimer": "Real Google Trends Pakistan normalized search interest (0-100 scale per query group).",
        },
        "synthetic_signals": {
            "source": "synthetic",
            "disclaimer": (
                "Simulated pharmacy OTC sales and school absenteeism series generated with a fixed seed (42) "
                "for multi-source architecture demonstration; not real hospital, pharmacy, or school data."
            ),
        },
        "correlations": correlations,
        "exogenous_backtest": exogenous_eval,
        "series": clean_records,
    }
