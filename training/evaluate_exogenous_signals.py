"""
Exogenous Signal Backtest:
Evaluates whether adding Google Trends search interest (geo="PK") as an exogenous
regressor (SARIMAX) improves rolling-origin forecasting over univariate production baselines.

Production models ONLY integrate exogenous features if rolling-origin backtesting
demonstrates consistent improvement on MAE & RMSE; otherwise Trends are retained
strictly as supplementary early-warning indicators.
"""

import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

import config
from signals_service import fetch_google_trends_pk
from training.forecast_evaluation import evaluate_forecast, save_evaluation_section
from training.train_typhoid_forecast import load_typhoid_monthly_series

warnings.filterwarnings("ignore")


def _exog_rolling_backtest(
    target_series: pd.Series,
    exog_series: pd.Series,
    model_specs: Dict[str, Callable[[pd.Series, pd.Series, pd.Series, int], np.ndarray]],
    split_points: List[int],
    horizon: int = 6,
) -> Dict[str, Any]:
    aligned_exog = exog_series.reindex(target_series.index).ffill().bfill().astype(float)
    per_model_folds: Dict[str, List[Dict[str, Any]]] = {k: [] for k in model_specs}

    for pt in split_points:
        if pt >= len(target_series):
            continue
        train_y = target_series.iloc[:pt].asfreq("MS")
        test_y = target_series.iloc[pt : pt + horizon]
        if len(test_y) == 0:
            continue
        steps = len(test_y)

        train_x = aligned_exog.iloc[:pt].asfreq("MS")
        test_x = aligned_exog.iloc[pt : pt + steps]

        for name, fn in model_specs.items():
            try:
                preds = np.maximum(np.asarray(fn(train_y, train_x, test_x, steps), dtype=float), 0.0)
                metrics = evaluate_forecast(test_y.values, preds)
                per_model_folds[name].append({
                    "train_end": str(train_y.index.max().date()),
                    "test_start": str(test_y.index.min().date()),
                    "test_end": str(test_y.index.max().date()),
                    **metrics,
                })
            except Exception as exc:
                per_model_folds[name].append({
                    "train_end": str(train_y.index.max().date()),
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


def run_exogenous_backtest(refresh_trends: bool = False) -> Dict[str, Any]:
    trends_res = fetch_google_trends_pk(force_refresh=refresh_trends)
    trends_df = trends_res["df"].copy()
    if trends_df.empty:
        raise RuntimeError(f"Cannot run exogenous backtest without Google Trends data: {trends_res['warning']}")

    trends_df["date"] = pd.to_datetime(trends_df["date"])
    trends_df = trends_df.set_index("date").sort_index()

    # 1. Typhoid exogenous evaluation (same split points as train_typhoid_forecast.py: [34, 40, 46, 52])
    typhoid_df = load_typhoid_monthly_series()
    typhoid_df["ds"] = pd.to_datetime(typhoid_df["ds"])
    typhoid_ts = typhoid_df.set_index("ds")["y"].asfreq("MS").astype(float)
    typhoid_exog = trends_df["typhoid_search_index"]
    typhoid_exog_lag1 = typhoid_exog.shift(1).bfill()

    def _typhoid_sarima_base(train_y, train_x, test_x, steps):
        fit = SARIMAX(
            train_y, order=(1, 0, 1), seasonal_order=(1, 0, 0, 12),
            enforce_stationarity=False, enforce_invertibility=False
        ).fit(disp=False)
        return fit.forecast(steps=steps).values

    def _typhoid_sarimax_exog(train_y, train_x, test_x, steps):
        fit = SARIMAX(
            train_y, exog=train_x.to_frame("gt"), order=(1, 0, 1), seasonal_order=(1, 0, 0, 12),
            enforce_stationarity=False, enforce_invertibility=False
        ).fit(disp=False)
        return fit.forecast(steps=steps, exog=test_x.to_frame("gt")).values

    typhoid_splits = [34, 40, 46, 52]
    typhoid_concurrent = _exog_rolling_backtest(
        typhoid_ts,
        typhoid_exog,
        {
            "SARIMA_Univariate_Baseline": _typhoid_sarima_base,
            "SARIMAX_GoogleTrends_Concurrent": _typhoid_sarimax_exog,
        },
        split_points=typhoid_splits,
        horizon=6,
    )
    typhoid_lagged = _exog_rolling_backtest(
        typhoid_ts,
        typhoid_exog_lag1,
        {"SARIMAX_GoogleTrends_Lag1M": _typhoid_sarimax_exog},
        split_points=typhoid_splits,
        horizon=6,
    )
    typhoid_results = {**typhoid_concurrent, **typhoid_lagged}

    # 2. Dengue exogenous evaluation (same split points as train_dengue_forecast.py: [24, 28, 31])
    dengue_df = pd.read_csv(config.DENGUE_TS_DATA)
    dengue_df["ds"] = pd.to_datetime(dengue_df["ds"])
    dengue_ts = dengue_df.set_index("ds")["y"].asfreq("MS").astype(float)
    dengue_exog = trends_df["dengue_search_index"]
    dengue_exog_lag1 = dengue_exog.shift(1).bfill()

    def _dengue_hw_base(train_y, train_x, test_x, steps):
        fit = ExponentialSmoothing(
            train_y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12
        ).fit(optimized=True)
        return fit.forecast(steps).values

    def _dengue_sarimax_exog(train_y, train_x, test_x, steps):
        fit = SARIMAX(
            train_y, exog=train_x.to_frame("gt"), order=(1, 0, 0), seasonal_order=(1, 0, 0, 12),
            enforce_stationarity=False, enforce_invertibility=False
        ).fit(disp=False)
        return fit.forecast(steps=steps, exog=test_x.to_frame("gt")).values

    dengue_splits = [24, 28, 31]
    dengue_concurrent = _exog_rolling_backtest(
        dengue_ts,
        dengue_exog,
        {
            "HW_Additive_Damped_Baseline": _dengue_hw_base,
            "SARIMAX_GoogleTrends_Concurrent": _dengue_sarimax_exog,
        },
        split_points=dengue_splits,
        horizon=6,
    )
    dengue_lagged = _exog_rolling_backtest(
        dengue_ts,
        dengue_exog_lag1,
        {"SARIMAX_GoogleTrends_Lag1M": _dengue_sarimax_exog},
        split_points=dengue_splits,
        horizon=6,
    )
    dengue_results = {**dengue_concurrent, **dengue_lagged}

    # Honest adoption decision: only use exogenous model in production if lag-1 exogenous beats baseline MAE & RMSE
    t_base_mae = typhoid_results["SARIMA_Univariate_Baseline"]["mean_mae"]
    t_lag_mae = typhoid_results["SARIMAX_GoogleTrends_Lag1M"]["mean_mae"]
    d_base_mae = dengue_results["HW_Additive_Damped_Baseline"]["mean_mae"]
    d_lag_mae = dengue_results["SARIMAX_GoogleTrends_Lag1M"]["mean_mae"]

    typhoid_improved = (
        t_lag_mae < t_base_mae
        and typhoid_results["SARIMAX_GoogleTrends_Lag1M"]["mean_rmse"]
        < typhoid_results["SARIMA_Univariate_Baseline"]["mean_rmse"]
    )
    dengue_improved = (
        d_lag_mae < d_base_mae
        and dengue_results["SARIMAX_GoogleTrends_Lag1M"]["mean_rmse"]
        < dengue_results["HW_Additive_Damped_Baseline"]["mean_rmse"]
    )

    if typhoid_improved or dengue_improved:
        improved_list = [d for d, flag in [("Dengue", dengue_improved), ("Typhoid", typhoid_improved)] if flag]
        skipped_list = [d for d, flag in [("Dengue", dengue_improved), ("Typhoid", typhoid_improved)] if not flag]
        decision_msg = (
            f"Ex-ante lag-1 Google Trends improved rolling-origin MAE and RMSE for {', '.join(improved_list)}"
            + (f"; did not beat univariate baseline for {', '.join(skipped_list)}." if skipped_list else ".")
            + " Kept univariate production forecasters unchanged until real-time monthly Google Trends automation is scheduled."
        )
    else:
        decision_msg = (
            "Retained Google Trends as a live external monitoring indicator rather than integrating it into "
            "the production forecasters because ex-ante lag-1 search trends did not beat univariate baselines "
            "on both MAE and RMSE in rolling-origin backtesting."
        )

    payload = {
        "source": "google_trends_pk",
        "fetch_status": trends_res["fetch_status"],
        "dengue": {
            "split_points": dengue_splits,
            "horizon": 6,
            "models": dengue_results,
            "ex_ante_lag1_improves_production": dengue_improved,
        },
        "typhoid": {
            "split_points": typhoid_splits,
            "horizon": 6,
            "models": typhoid_results,
            "ex_ante_lag1_improves_production": typhoid_improved,
        },
        "production_decision": decision_msg,
    }

    save_evaluation_section("exogenous_signals", payload)
    print("\n--- Exogenous Signal Backtest Summary ---")
    print("Dengue :", {k: (v.get("mean_mae"), v.get("mean_rmse")) for k, v in dengue_results.items()})
    print("Typhoid:", {k: (v.get("mean_mae"), v.get("mean_rmse")) for k, v in typhoid_results.items()})
    print("Decision:", payload["production_decision"])
    return payload


if __name__ == "__main__":
    run_exogenous_backtest(refresh_trends=True)
