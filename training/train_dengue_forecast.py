"""
Model Training Script for Phase 1: Dengue Time-Series Forecasting
Compares Holt-Winters additive, multiplicative, damped, and log1p variants against
seasonal-naive and trailing-mean baselines via rolling-origin expanding-window backtests.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

import config
from training.forecast_evaluation import (
    rolling_origin_backtest,
    save_evaluation_section,
    seasonal_naive_forecast,
    trailing_mean_forecast,
)


def load_dengue_series() -> pd.DataFrame:
    print(f"Loading Dengue time series from: {config.DENGUE_TS_DATA}")
    df = pd.read_csv(config.DENGUE_TS_DATA)
    df["ds"] = pd.to_datetime(df["ds"])
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["ds", "y"]).sort_values("ds").reset_index(drop=True)
    print(f"Total months: {len(df)} | Start: {df['ds'].min()} | End: {df['ds'].max()}")
    return df


def _fit_hw_additive(series: pd.Series):
    return ExponentialSmoothing(
        series, trend=None, seasonal="add", seasonal_periods=12, initialization_method="estimated"
    ).fit(optimized=True)


def _fit_hw_additive_damped(series: pd.Series):
    return ExponentialSmoothing(
        series, trend="add", damped_trend=True, seasonal="add", seasonal_periods=12, initialization_method="estimated"
    ).fit(optimized=True)


def _fit_hw_multiplicative(series: pd.Series):
    pos = series.clip(lower=1.0)
    return ExponentialSmoothing(
        pos, trend=None, seasonal="mul", seasonal_periods=12, initialization_method="estimated"
    ).fit(optimized=True)


def _fit_hw_log1p_additive(series: pd.Series):
    log_s = np.log1p(series.clip(lower=0.0))
    return ExponentialSmoothing(
        log_s, trend=None, seasonal="add", seasonal_periods=12, initialization_method="estimated"
    ).fit(optimized=True)


def train_dengue_model():
    df = load_dengue_series()
    series = df.set_index("ds")["y"].asfreq("MS")
    n_months = len(series)
    approx_cycles = round(n_months / 12.0, 1)

    print(
        f"\n[NOTE] Dengue series has {n_months} monthly points (~{approx_cycles} seasonal cycles). "
        "With ~3 seasonal cycles, the 12-month seasonal estimate is statistically weak and "
        "sensitive to single extreme years (e.g., Oct 2024 peak)."
    )

    # Expanding-window rolling-origin folds (>= 24 months required for 12-month Holt-Winters seasonality)
    split_points = [pt for pt in [24, 28, 31] if pt + 3 <= n_months]
    model_specs = {
        "HW_Additive": lambda tr, h: _fit_hw_additive(tr).forecast(h).values,
        "HW_Additive_Damped": lambda tr, h: _fit_hw_additive_damped(tr).forecast(h).values,
        "HW_Multiplicative": lambda tr, h: _fit_hw_multiplicative(tr).forecast(h).values,
        "HW_Log1p_Additive": lambda tr, h: np.expm1(_fit_hw_log1p_additive(tr).forecast(h).values),
        "Baseline_Seasonal_Naive": lambda tr, h: seasonal_naive_forecast(tr, h, season_length=12),
        "Baseline_Trailing_Mean_6M": lambda tr, h: trailing_mean_forecast(tr, h, window=6),
    }

    backtest = rolling_origin_backtest(series, model_specs, split_points=split_points, horizon=6)

    print("\n" + "=" * 72)
    print("DENGUE ROLLING-ORIGIN BACKTEST COMPARISON (MAE / RMSE / sMAPE)")
    print("=" * 72)
    for name, stats in backtest.items():
        if stats.get("folds_evaluated", 0) > 0:
            print(
                f"{name:26s} | Folds={stats['folds_evaluated']} | "
                f"MAE={stats['mean_mae']:8.2f} | RMSE={stats['mean_rmse']:8.2f} | sMAPE={stats['mean_smape']:6.2f}%"
            )
        else:
            print(f"{name:26s} | FAILED: {stats.get('error')}")

    hw_candidates = ["HW_Additive", "HW_Additive_Damped", "HW_Multiplicative", "HW_Log1p_Additive"]
    valid_hw = [c for c in hw_candidates if backtest.get(c, {}).get("folds_evaluated", 0) > 0]
    best_hw = min(valid_hw, key=lambda c: (backtest[c]["mean_mae"], backtest[c]["mean_rmse"])) if valid_hw else "HW_Additive"
    print(f"\nSelected Dengue Model by Rolling Backtest MAE: {best_hw}")

    fitters = {
        "HW_Additive": (_fit_hw_additive, "none"),
        "HW_Additive_Damped": (_fit_hw_additive_damped, "none"),
        "HW_Multiplicative": (_fit_hw_multiplicative, "none"),
        "HW_Log1p_Additive": (_fit_hw_log1p_additive, "log1p"),
    }
    fitter_fn, transform_name = fitters[best_hw]
    fitted_model = fitter_fn(series)

    # Preview 6-month forecast clipped at 0
    raw_preds = fitted_model.forecast(steps=6).values
    if transform_name == "log1p":
        raw_preds = np.expm1(raw_preds)
    clipped_preds = np.maximum(raw_preds, 0.0).round().astype(int)

    future_dates = pd.date_range(start=df["ds"].max() + pd.offsets.MonthBegin(1), periods=6, freq="MS")
    forecast_df = pd.DataFrame({"Date": future_dates.strftime("%Y-%m-%d"), "Predicted_Cases": clipped_preds})
    print("\nNext 6 Months Forecast Projections (clipped >= 0):")
    print(forecast_df.to_string(index=False))

    artifact = {
        "model": fitted_model,
        "model_name": best_hw,
        "transform": transform_name,
        "months_trained": n_months,
        "seasonal_limitation_note": (
            f"Trained on {n_months} monthly observations (~{approx_cycles} seasonal cycles); "
            "seasonal component estimate is weak due to limited multi-year history."
        ),
        "backtest_summary": backtest,
    }

    save_destinations = [
        config.DENGUE_FORECAST_MODEL,
        config.BASE_DIR / "dengue" / "dengue_holt_winters_monthly.pkl",
    ]
    for p in save_destinations:
        joblib.dump(artifact, p)
        print(f"Saved Dengue forecast model to: {p}")

    save_evaluation_section(
        "dengue",
        {
            "selected_model": best_hw,
            "transform": transform_name,
            "months": n_months,
            "date_range": {"start": str(df["ds"].min().date()), "end": str(df["ds"].max().date())},
            "note": artifact["seasonal_limitation_note"],
            "backtest": backtest,
        },
    )
    return artifact


if __name__ == "__main__":
    train_dengue_model()
