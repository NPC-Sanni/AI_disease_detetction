"""
Data Ingestion & External Surveillance Sync Service
Handles:
  1. Batch CSV Upload Evaluation:
     - Phase 3: Clinical Patient Identification (batch Random Forest inference)
     - Phase 1 & 2: Monthly Time-Series Refitting (Holt-Winters / SARIMA) & Z-score Anomaly Scan
  2. External Surveillance Sync:
     - OpenDengue Pakistan national/monthly repository (Figshare v2 API)
     - WHO Global Dengue Observatory report metadata check
     - Resilient local JSON cache fallback for offline reliability
"""

import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

import config

OPENDENGUE_FIGSHARE_ARTICLE_API = "https://api.figshare.com/v2/articles/24259573"
OPENDENGUE_FALLBACK_ZIP_URL = "https://ndownloader.figshare.com/files/71041980"
WHO_CRAWLER_REPORT_DATE_URL = (
    "https://raw.githubusercontent.com/DengueGlobalObservatory/WHOGlobal-crawler/main/data/report_date.csv"
)
OPENDENGUE_CACHE_FILE = config.SAVED_MODELS_DIR / "opendengue_pakistan_cache.json"


def _compute_forecast_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    denom = np.maximum(actual, 1.0)
    mape = float(np.mean(np.abs(actual - predicted) / denom) * 100.0)
    return {"mae": round(mae, 2), "rmse": round(rmse, 2), "mape": round(mape, 2)}


def _build_seasonal_baselines(df: pd.DataFrame) -> Dict[int, Dict[str, float]]:
    work = df.copy()
    work["month"] = pd.to_datetime(work["ds"]).dt.month
    global_mean = float(work["y"].mean()) if len(work) else 0.0
    global_std = float(work["y"].std()) if len(work) > 1 and float(work["y"].std()) > 1e-6 else max(global_mean * 0.25, 1.0)

    stats: Dict[int, Dict[str, float]] = {}
    for m in range(1, 13):
        vals = work[work["month"] == m]["y"]
        if len(vals) > 0:
            m_mean = float(vals.mean())
            m_std = float(vals.std()) if len(vals) > 1 and float(vals.std()) > 1e-6 else max(m_mean * 0.25, 1.0)
        else:
            m_mean = global_mean
            m_std = global_std
        stats[m] = {"mean": round(m_mean, 1), "std": round(m_std, 1)}
    return stats


def _fit_time_series_model(series: pd.Series, disease: str) -> Tuple[Any, str]:
    """Fits Holt-Winters (Dengue) or SARIMA (Typhoid) adapted to available history length."""
    n = len(series)
    is_dengue = disease.lower() == "dengue"

    if is_dengue:
        if n >= 24:
            model = ExponentialSmoothing(
                series,
                trend=None,
                seasonal="add",
                seasonal_periods=12,
                initialization_method="estimated",
            ).fit(optimized=True)
            return model, "Holt-Winters (12-Month Seasonal)"
        if n >= 6:
            model = ExponentialSmoothing(
                series,
                trend="add",
                damped_trend=True,
                seasonal=None,
                initialization_method="estimated",
            ).fit(optimized=True)
            return model, "Holt Damped Trend (Short Series)"
        model = SimpleExpSmoothing(series, initialization_method="estimated").fit(optimized=True)
        return model, "Simple Exponential Smoothing (<6 Months)"

    # Typhoid SARIMA
    if n >= 24:
        model = SARIMAX(
            series,
            order=(1, 0, 1),
            seasonal_order=(1, 0, 0, 12),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        return model, "SARIMA (1,0,1)x(1,0,0,12)"
    if n >= 6:
        model = SARIMAX(
            series,
            order=(1, 0, 1),
            seasonal_order=(0, 0, 0, 0),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        return model, "ARIMA (1,0,1) (Short Series)"
    model = SimpleExpSmoothing(series, initialization_method="estimated").fit(optimized=True)
    return model, "Simple Exponential Smoothing (<6 Months)"


def _ensure_continuous_monthly(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["ds"] = pd.to_datetime(work["ds"], errors="coerce")
    work["y"] = pd.to_numeric(work["y"], errors="coerce")
    work = work.dropna(subset=["ds", "y"])
    if work.empty:
        return work

    # Normalize dates to month-start and aggregate duplicates
    work["ds"] = work["ds"].dt.to_period("M").dt.to_timestamp()
    monthly = work.groupby("ds", as_index=False)["y"].sum().sort_values("ds")

    full_range = pd.date_range(start=monthly["ds"].min(), end=monthly["ds"].max(), freq="MS")
    monthly = (
        monthly.set_index("ds")
        .reindex(full_range, fill_value=0.0)
        .rename_axis("ds")
        .reset_index()
    )
    return monthly


def evaluate_time_series(
    system,
    monthly_df: pd.DataFrame,
    disease: str,
    horizon: int = 6,
    source_label: str = "uploaded_csv",
    apply_to_dashboard: bool = True,
) -> Dict[str, Any]:
    """
    Fits Phase 1 forecaster on a monthly ['ds', 'y'] DataFrame, computes validation metrics
    (when >= 18 months), runs Phase 2 RiskDetector on historical + forecast periods,
    and optionally updates the active runtime forecaster in memory.
    """
    clean_df = _ensure_continuous_monthly(monthly_df)
    if len(clean_df) < 3:
        raise ValueError(
            f"Need at least 3 valid monthly records for {disease} forecasting (found {len(clean_df)})."
        )

    series = clean_df.set_index("ds")["y"]

    # Out-of-sample evaluation when sufficient months exist
    metrics: Optional[Dict[str, float]] = None
    val_horizon = min(6, max(1, len(series) // 4))
    if len(series) >= 18:
        try:
            train_s = series.iloc[:-val_horizon]
            test_s = series.iloc[-val_horizon:]
            val_model, _ = _fit_time_series_model(train_s, disease)
            val_preds = np.maximum(val_model.forecast(steps=val_horizon).values, 0.0)
            metrics = _compute_forecast_metrics(test_s.values, val_preds)
        except Exception:
            metrics = None

    fitted_model, model_name = _fit_time_series_model(series, disease)

    if apply_to_dashboard:
        if disease.lower() == "dengue":
            system.dengue_forecaster.set_runtime_state(clean_df, fitted_model, source=source_label)
        else:
            system.typhoid_forecaster.set_runtime_state(clean_df, fitted_model, source=source_label)

    last_date = clean_df["ds"].max()
    pred_values = fitted_model.forecast(steps=horizon)
    future_dates = pd.date_range(start=last_date + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")

    raw_forecast = pd.DataFrame({
        "Date": future_dates.strftime("%Y-%m-%d"),
        "Disease": disease,
        "Predicted_Cases": np.maximum(np.asarray(pred_values, dtype=float), 0.0).round().astype(int),
    })

    mean_val = float(clean_df["y"].mean())
    std_val = float(clean_df["y"].std()) if len(clean_df) > 1 else max(mean_val * 0.25, 1.0)
    baseline_stats = {
        "disease": disease,
        "data_source": source_label,
        "mean": round(mean_val, 1),
        "std": round(std_val, 1),
        "total_months": len(clean_df),
        "last_date": str(last_date.date()),
        "last_cases": int(round(float(clean_df["y"].iloc[-1]))),
        "seasonal_baselines": _build_seasonal_baselines(clean_df),
    }

    assessed_forecast = system.risk_detector.assess_forecast(raw_forecast, baseline_stats)
    forecast_records = assessed_forecast.to_dict(orient="records")
    for item in forecast_records:
        item["Date"] = str(item["Date"])[:10]

    fitted_vals = np.asarray(fitted_model.fittedvalues, dtype=float)
    historical_scan = system.risk_detector.scan_historical(clean_df, disease, fitted_values=fitted_vals)
    historical_records = historical_scan.copy()
    historical_records["ds"] = historical_records["ds"].dt.strftime("%Y-%m-%d")
    historical_records["y"] = historical_records["y"].round().astype(int)

    historical_anomalies = historical_records[historical_records["Is_Anomaly"] == True].to_dict(orient="records")
    forecast_alerts = [row for row in forecast_records if row.get("Is_Anomaly", False)]

    return {
        "disease": disease,
        "model_used": model_name,
        "data_source": source_label,
        "applied_to_dashboard": apply_to_dashboard,
        "months_ingested": len(clean_df),
        "date_range": {
            "start": str(clean_df["ds"].min().date()),
            "end": str(last_date.date()),
        },
        "baseline_statistics": baseline_stats,
        "validation_metrics": metrics,
        "historical_series": historical_records[["ds", "y", "Z_Score", "Risk_Level", "Is_Anomaly"]].to_dict(orient="records"),
        "historical_anomalies": historical_anomalies,
        "forecast_schedule": forecast_records,
        "forecast_alerts": forecast_alerts,
    }


def _find_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    lower_map = {c.strip().lower().replace(" ", "_").replace("-", "_"): c for c in columns}
    for cand in candidates:
        norm = cand.strip().lower().replace(" ", "_").replace("-", "_")
        if norm in lower_map:
            return lower_map[norm]
    return None


def _normalize_skin(val: Any) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)) and not pd.isna(val):
        return 1 if float(val) > 0 else 0
    s = str(val).strip().lower()
    return 1 if s in {"yes", "y", "true", "1", "rash", "present", "positive"} else 0


def _normalize_gender(val: Any) -> str:
    s = str(val).strip().lower()
    if s.startswith("m"):
        return "Male"
    if s.startswith("f"):
        return "Female"
    return "Male"


def evaluate_clinical_csv(
    system,
    df: pd.DataFrame,
    horizon: int = 6,
    apply_to_dashboard: bool = False,
) -> Dict[str, Any]:
    """
    Runs Phase 3 batch identification on patient rows. If a date column exists and yields
    at least 3 monthly periods per disease, also triggers Phase 1 & 2 aggregation.
    """
    cols = list(df.columns)
    col_age = _find_column(cols, ["age", "patient_age"])
    col_gender = _find_column(cols, ["gender", "sex"])
    col_fever = _find_column(cols, ["fever_duration", "fever_duration_days", "fever_duration_(days)", "fever_days"])
    col_skin = _find_column(cols, ["skin_manifestation", "skin_manifestations", "rash", "skin_rash"])

    if not all([col_age, col_gender, col_fever, col_skin]):
        raise ValueError(
            "Clinical CSV must include Age, Gender, Fever Duration, and Skin Manifestation/Rash columns."
        )

    col_plt = _find_column(cols, ["platelet_count", "plt", "platelets"])
    col_wbc = _find_column(cols, ["wbc", "white_blood_cell_count", "wbc_count"])
    col_code = _find_column(cols, ["patient_code", "patient_id", "code", "id"])
    col_date = _find_column(cols, ["date", "screening_date", "admission_date", "ds", "enrollment_date"])

    work = pd.DataFrame()
    work["Age"] = pd.to_numeric(df[col_age], errors="coerce")
    work["Gender"] = df[col_gender].apply(_normalize_gender)
    work["Fever_Duration"] = pd.to_numeric(df[col_fever], errors="coerce")
    work["Skin_Manifestation"] = df[col_skin].apply(_normalize_skin)

    # Drop rows with missing mandatory core numbers
    valid_mask = work["Age"].notna() & work["Fever_Duration"].notna()
    work = work[valid_mask].copy()
    if work.empty:
        raise ValueError("No valid patient rows found after parsing numeric Age and Fever Duration.")

    if "Platelet_Count" in system.identifier.feature_names:
        work["Platelet_Count"] = pd.to_numeric(df.loc[valid_mask, col_plt], errors="coerce") if col_plt else np.nan
    if "WBC" in system.identifier.feature_names:
        work["WBC"] = pd.to_numeric(df.loc[valid_mask, col_wbc], errors="coerce") if col_wbc else np.nan

    predicted_df = system.identifier.predict_batch(work)
    predicted_df["Patient_Code"] = (
        df.loc[valid_mask, col_code].astype(str).values
        if col_code
        else [f"CSV-P-{i+1:03d}" for i in range(len(predicted_df))]
    )

    if col_date:
        predicted_df["Date"] = pd.to_datetime(df.loc[valid_mask, col_date], errors="coerce")

    dengue_count = int((predicted_df["Predicted_Disease"] == "Dengue").sum())
    typhoid_count = int((predicted_df["Predicted_Disease"] == "Typhoid").sum())

    confidences = []
    rows_out = []
    for _, row in predicted_df.iterrows():
        p_d = float(row.get("Prob_Dengue", 0.5))
        p_t = float(row.get("Prob_Typhoid", 0.5))
        conf = p_d if row["Predicted_Disease"] == "Dengue" else p_t
        confidences.append(conf)
        rows_out.append({
            "patient_code": row["Patient_Code"],
            "age": int(round(float(row["Age"]))),
            "gender": row["Gender"],
            "fever_duration_days": int(round(float(row["Fever_Duration"]))),
            "skin_manifestation": bool(int(row["Skin_Manifestation"])),
            "predicted_disease": row["Predicted_Disease"],
            "confidence": round(conf, 4),
            "prob_dengue": round(p_d, 4),
            "prob_typhoid": round(p_t, 4),
            "date": str(row["Date"].date()) if col_date and pd.notna(row.get("Date")) else None,
        })

    # If dated rows cover >= 3 months, aggregate identified cases into Phase 1 & Phase 2
    surveillance_extensions: Dict[str, Any] = {}
    if col_date and predicted_df["Date"].notna().sum() >= 3:
        dated = predicted_df.dropna(subset=["Date"]).copy()
        dated["ds"] = dated["Date"].dt.to_period("M").dt.to_timestamp()
        for disease_name in ["Dengue", "Typhoid"]:
            sub = dated[dated["Predicted_Disease"] == disease_name]
            if not sub.empty:
                monthly = sub.groupby("ds", as_index=False).size().rename(columns={"size": "y"})
                full_range = pd.date_range(start=dated["ds"].min(), end=dated["ds"].max(), freq="MS")
                monthly = monthly.set_index("ds").reindex(full_range, fill_value=0).rename_axis("ds").reset_index()
                if len(monthly) >= 3:
                    surveillance_extensions[disease_name] = evaluate_time_series(
                        system=system,
                        monthly_df=monthly,
                        disease=disease_name,
                        horizon=horizon,
                        source_label="uploaded_clinical_csv",
                        apply_to_dashboard=apply_to_dashboard,
                    )

    return {
        "mode": "clinical_identification",
        "total_evaluated": len(rows_out),
        "summary": {
            "dengue_identified": dengue_count,
            "typhoid_identified": typhoid_count,
            "average_confidence": round(float(np.mean(confidences)), 4) if confidences else 0.0,
        },
        "patients": rows_out[:200],
        "truncated": len(rows_out) > 200,
        "surveillance_forecasts": surveillance_extensions,
    }


def ingest_csv_payload(
    system,
    csv_content: str,
    filename: str = "upload.csv",
    mode: str = "auto",
    disease_hint: str = "Auto",
    horizon: int = 6,
    apply_to_dashboard: bool = True,
) -> Dict[str, Any]:
    """
    Auto-detects and processes uploaded hospital/surveillance CSV files across Phase 1, 2, and 3.
    """
    if not csv_content or not csv_content.strip():
        raise ValueError("Uploaded CSV content is empty.")

    try:
        df = pd.read_csv(io.StringIO(csv_content))
    except Exception as exc:
        raise ValueError(f"Unable to parse CSV file '{filename}': {exc}") from exc

    if df.empty:
        raise ValueError(f"CSV file '{filename}' contains no rows.")

    cols = list(df.columns)
    col_age = _find_column(cols, ["age", "patient_age"])
    col_fever = _find_column(cols, ["fever_duration", "fever_duration_days", "fever_duration_(days)", "fever_days"])
    col_skin = _find_column(cols, ["skin_manifestation", "skin_manifestations", "rash", "skin_rash"])
    col_date = _find_column(cols, ["ds", "date", "month", "screening_date", "calendar_start_date", "period"])
    col_dengue = _find_column(cols, ["dengue", "dengue_cases", "dengue_total"])
    col_typhoid = _find_column(cols, ["typhoid", "typhoid_cases", "typhoid_total"])
    col_y = _find_column(cols, ["y", "cases", "case_count", "count", "total_cases", "total"])
    col_status = _find_column(cols, ["case_status"])

    resolved_mode = mode.lower().strip()
    if resolved_mode == "auto":
        if col_age and col_fever and col_skin:
            resolved_mode = "clinical"
        elif col_date and col_dengue and col_typhoid:
            resolved_mode = "dual_ts"
        elif col_date and (col_y or col_dengue or col_typhoid or col_status):
            resolved_mode = "single_ts"
        else:
            raise ValueError(
                "Unrecognized CSV format. Provide either Clinical Patient columns "
                "(Age, Gender, Fever_Duration, Skin_Manifestation) OR Surveillance Time-Series columns "
                "(ds/Date and y/Cases/Dengue/Typhoid)."
            )

    if resolved_mode == "clinical":
        result = evaluate_clinical_csv(
            system=system,
            df=df,
            horizon=horizon,
            apply_to_dashboard=apply_to_dashboard,
        )
        result["filename"] = filename
        result["columns_detected"] = cols
        return result

    if not col_date:
        raise ValueError("Time-series CSV requires a Date / ds / Month column.")

    if resolved_mode == "dual_ts":
        if not (col_dengue and col_typhoid):
            raise ValueError("Dual surveillance CSV requires both Dengue and Typhoid count columns.")
        dengue_res = evaluate_time_series(
            system=system,
            monthly_df=df[[col_date, col_dengue]].rename(columns={col_date: "ds", col_dengue: "y"}),
            disease="Dengue",
            horizon=horizon,
            source_label=f"csv:{filename}",
            apply_to_dashboard=apply_to_dashboard,
        )
        typhoid_res = evaluate_time_series(
            system=system,
            monthly_df=df[[col_date, col_typhoid]].rename(columns={col_date: "ds", col_typhoid: "y"}),
            disease="Typhoid",
            horizon=horizon,
            source_label=f"csv:{filename}",
            apply_to_dashboard=apply_to_dashboard,
        )
        return {
            "mode": "dual_surveillance",
            "filename": filename,
            "columns_detected": cols,
            "results": {"Dengue": dengue_res, "Typhoid": typhoid_res},
        }

    # Single disease time-series (or surveillance line list with Case_Status)
    target_disease = disease_hint.strip().title()
    if target_disease not in {"Dengue", "Typhoid"}:
        if col_typhoid or col_status or "typhoid" in filename.lower():
            target_disease = "Typhoid"
        else:
            target_disease = "Dengue"

    if col_status and not col_y:
        confirmed = df[df[col_status].astype(str).str.lower() == "confirmed"].copy()
        confirmed["ds"] = pd.to_datetime(confirmed[col_date], errors="coerce")
        confirmed = confirmed.dropna(subset=["ds"])
        monthly_df = confirmed.groupby(confirmed["ds"].dt.to_period("M").dt.to_timestamp()).size().reset_index(name="y")
    else:
        count_col = col_y or (col_dengue if target_disease == "Dengue" else col_typhoid)
        if not count_col:
            raise ValueError("Surveillance CSV requires a numeric case count column (e.g. y, Cases).")
        monthly_df = df[[col_date, count_col]].rename(columns={col_date: "ds", count_col: "y"})

    ts_res = evaluate_time_series(
        system=system,
        monthly_df=monthly_df,
        disease=target_disease,
        horizon=horizon,
        source_label=f"csv:{filename}",
        apply_to_dashboard=apply_to_dashboard,
    )
    return {
        "mode": "single_surveillance",
        "filename": filename,
        "columns_detected": cols,
        "results": {target_disease: ts_res},
    }


def _fetch_who_latest_report_date() -> Optional[str]:
    try:
        resp = httpx.get(WHO_CRAWLER_REPORT_DATE_URL, timeout=6.0, follow_redirects=True)
        if resp.status_code == 200 and resp.text.strip():
            df = pd.read_csv(io.StringIO(resp.text))
            if "Report_date" in df.columns and not df.empty:
                return str(df["Report_date"].iloc[-1])
    except Exception:
        pass
    return None


def sync_opendengue_pakistan(
    system,
    horizon: int = 6,
    apply_to_dashboard: bool = True,
    merge_with_local: bool = False,
) -> Dict[str, Any]:
    """
    Pulls verified Pakistan Dengue surveillance data from OpenDengue (Figshare v2 API)
    and checks WHO Global Dengue Observatory report metadata. Falls back cleanly to
    local cached snapshot if the network is unavailable during offline evaluation.
    """
    sync_status = "live"
    zip_url = OPENDENGUE_FALLBACK_ZIP_URL
    dataset_version = "V1_3_1"
    who_report_date = _fetch_who_latest_report_date()

    monthly_df: Optional[pd.DataFrame] = None
    annual_records: List[Dict[str, Any]] = []

    try:
        with httpx.Client(timeout=20.0, follow_redirects=True) as client:
            meta_resp = client.get(OPENDENGUE_FIGSHARE_ARTICLE_API)
            if meta_resp.status_code == 200:
                files = meta_resp.json().get("files", [])
                for f in files:
                    fname = f.get("name", "")
                    if fname.startswith("National_extract") and fname.endswith(".zip"):
                        zip_url = f.get("download_url", zip_url)
                        dataset_version = fname.replace("National_extract_", "").replace(".zip", "")
                        break

            zip_resp = client.get(zip_url)
            zip_resp.raise_for_status()

        with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not csv_names:
                raise ValueError("No CSV extract found inside OpenDengue archive.")
            raw_df = pd.read_csv(zf.open(csv_names[0]))

        pak = raw_df[raw_df["adm_0_name"].astype(str).str.upper() == "PAKISTAN"].copy()
        if pak.empty:
            raise ValueError("Pakistan records not found in OpenDengue archive.")

        pak_monthly = pak[pak["T_res"].astype(str).str.lower() == "month"].copy()
        pak_annual = pak[pak["T_res"].astype(str).str.lower() == "year"].copy()

        monthly_df = pd.DataFrame({
            "ds": pd.to_datetime(pak_monthly["calendar_start_date"]),
            "y": pd.to_numeric(pak_monthly["dengue_total"], errors="coerce").fillna(0.0),
        }).sort_values("ds").reset_index(drop=True)

        for _, row in pak_annual.sort_values("Year").iterrows():
            annual_records.append({
                "year": int(row["Year"]),
                "cases": int(round(float(row["dengue_total"]))),
                "definition": str(row.get("case_definition_standardised", "Total")),
            })

        # Save verified offline fallback cache
        cache_payload = {
            "synced_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_version": dataset_version,
            "who_report_date": who_report_date,
            "source_url": zip_url,
            "monthly": [
                {"ds": str(r["ds"].date()), "y": int(round(float(r["y"])))}
                for _, r in monthly_df.iterrows()
            ],
            "annual": annual_records,
        }
        OPENDENGUE_CACHE_FILE.write_text(json.dumps(cache_payload, indent=2), encoding="utf-8")

    except Exception as live_err:
        if OPENDENGUE_CACHE_FILE.exists():
            sync_status = "cached_fallback"
            cached = json.loads(OPENDENGUE_CACHE_FILE.read_text(encoding="utf-8"))
            dataset_version = cached.get("dataset_version", dataset_version)
            who_report_date = who_report_date or cached.get("who_report_date")
            monthly_df = pd.DataFrame(cached["monthly"])
            monthly_df["ds"] = pd.to_datetime(monthly_df["ds"])
            annual_records = cached.get("annual", [])
        else:
            raise RuntimeError(f"OpenDengue live fetch failed and no local cache exists: {live_err}") from live_err

    if merge_with_local:
        local_df = pd.read_csv(config.DENGUE_TS_DATA)
        local_df["ds"] = pd.to_datetime(local_df["ds"])
        local_df["y"] = pd.to_numeric(local_df["y"], errors="coerce")
        combined = pd.concat([local_df[["ds", "y"]], monthly_df[["ds", "y"]]], ignore_index=True)
        # Prefer OpenDengue values for overlapping months
        monthly_df = combined.drop_duplicates(subset=["ds"], keep="last").sort_values("ds").reset_index(drop=True)

    source_tag = f"opendengue_{dataset_version}_{sync_status}"
    eval_result = evaluate_time_series(
        system=system,
        monthly_df=monthly_df,
        disease="Dengue",
        horizon=horizon,
        source_label=source_tag,
        apply_to_dashboard=apply_to_dashboard,
    )

    return {
        "provider": "OpenDengue (LSHTM) + WHO Global Dengue Observatory",
        "sync_status": sync_status,
        "dataset_version": dataset_version,
        "who_latest_report_date": who_report_date,
        "merge_with_local": merge_with_local,
        "annual_pakistan_history": annual_records,
        "dengue_evaluation": eval_result,
    }
