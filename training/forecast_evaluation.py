"""
Shared forecasting metrics, rolling-origin backtesting, baseline comparators,
freshness calculation, and evaluation report persistence.
"""

import json
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

import config


def compute_smape(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual_arr = np.asarray(actual, dtype=float)
    pred_arr = np.asarray(predicted, dtype=float)
    denom = np.abs(actual_arr) + np.abs(pred_arr)
    # When both actual and predicted are 0, error is 0
    ratio = np.where(denom > 1e-9, (2.0 * np.abs(actual_arr - pred_arr)) / denom, 0.0)
    return float(np.mean(ratio) * 100.0)


def evaluate_forecast(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    actual_arr = np.asarray(actual, dtype=float)
    pred_arr = np.maximum(np.asarray(predicted, dtype=float), 0.0)
    mae = float(mean_absolute_error(actual_arr, pred_arr))
    rmse = float(np.sqrt(mean_squared_error(actual_arr, pred_arr)))
    smape = compute_smape(actual_arr, pred_arr)
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "smape": round(smape, 2),
    }


def seasonal_naive_forecast(train_series: pd.Series, steps: int, season_length: int = 12) -> np.ndarray:
    vals = train_series.values
    if len(vals) < season_length:
        return np.repeat(float(vals[-1]), steps)
    preds = [float(vals[-season_length + (i % season_length)]) for i in range(steps)]
    return np.maximum(np.asarray(preds, dtype=float), 0.0)


def trailing_mean_forecast(train_series: pd.Series, steps: int, window: int = 6) -> np.ndarray:
    mean_val = float(train_series.iloc[-min(window, len(train_series)):].mean())
    return np.repeat(max(mean_val, 0.0), steps)


def rolling_origin_backtest(
    series: pd.Series,
    model_specs: Dict[str, Callable[[pd.Series, int], np.ndarray]],
    split_points: List[int],
    horizon: int = 6,
) -> Dict[str, Any]:
    """
    Runs expanding-window (rolling-origin) backtesting across multiple split points.
    Returns per-model aggregate MAE, RMSE, sMAPE and per-fold details.
    """
    per_model_folds: Dict[str, List[Dict[str, Any]]] = {name: [] for name in model_specs}

    for pt in split_points:
        if pt >= len(series):
            continue
        train_s = series.iloc[:pt].asfreq("MS")
        test_s = series.iloc[pt : pt + horizon]
        if len(test_s) == 0:
            continue
        steps = len(test_s)

        for name, forecast_fn in model_specs.items():
            try:
                preds = np.maximum(np.asarray(forecast_fn(train_s, steps), dtype=float), 0.0)
                metrics = evaluate_forecast(test_s.values, preds)
                per_model_folds[name].append({
                    "train_end": str(train_s.index.max().date()),
                    "test_start": str(test_s.index.min().date()),
                    "test_end": str(test_s.index.max().date()),
                    "train_months": len(train_s),
                    "test_months": steps,
                    **metrics,
                })
            except Exception as exc:
                per_model_folds[name].append({
                    "train_end": str(train_s.index.max().date()),
                    "error": str(exc),
                })

    summary: Dict[str, Any] = {}
    for name, folds in per_model_folds.items():
        valid = [f for f in folds if "mae" in f]
        if valid:
            summary[name] = {
                "folds_evaluated": len(valid),
                "mean_mae": round(float(np.mean([f["mae"] for f in valid])), 2),
                "mean_rmse": round(float(np.mean([f["rmse"] for f in valid])), 2),
                "mean_smape": round(float(np.mean([f["smape"] for f in valid])), 2),
                "folds": folds,
            }
        else:
            summary[name] = {"folds_evaluated": 0, "error": "All folds failed", "folds": folds}
    return summary


def compute_freshness_metadata(last_date: pd.Timestamp, disease: str) -> Dict[str, Any]:
    """
    Flags datasets whose last observation is > 3 months older than today's date.
    """
    last_ts = pd.Timestamp(last_date).normalize()
    today = pd.Timestamp.today().normalize()
    age_days = int((today - last_ts).days)
    months_stale = (today.year - last_ts.year) * 12 + (today.month - last_ts.month)
    is_stale = age_days > 92 or months_stale > 3

    warning = None
    if is_stale:
        next_start = (last_ts + pd.offsets.MonthBegin(1)).strftime("%Y-%m")
        next_end = (last_ts + pd.offsets.MonthBegin(6)).strftime("%Y-%m")
        warning = (
            f"{disease} surveillance data ends {last_ts.date()} ({months_stale} months behind current date {today.date()}). "
            f"A 6-month projection from the last observation covers {next_start} to {next_end}, which is already historical. "
            f"Upload recent hospital CSVs or sync external feeds for up-to-date projections."
        )

    return {
        "last_observed_date": str(last_ts.date()),
        "months_since_last_observation": months_stale,
        "data_is_stale": is_stale,
        "data_freshness_warning": warning,
    }


def save_evaluation_section(section_key: str, payload: Dict[str, Any]) -> None:
    report_path = config.SAVED_MODELS_DIR / "evaluation_report.json"
    existing: Dict[str, Any] = {}
    if report_path.exists():
        try:
            existing = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    existing["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    existing[section_key] = payload
    report_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"Updated evaluation report ({section_key}) at: {report_path}")
