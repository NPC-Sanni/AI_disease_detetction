"""
Model Training Script for Phase 1: Typhoid Time-Series Forecasting
Aggregates patient-level surveillance records into monthly counts,
evaluates SARIMA(1,0,1)x(1,0,0,12) against seasonal-naive and trailing-mean
baselines via rolling-origin expanding-window backtests.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

import config
from training.forecast_evaluation import (
    rolling_origin_backtest,
    save_evaluation_section,
    seasonal_naive_forecast,
    trailing_mean_forecast,
)


def load_typhoid_monthly_series() -> pd.DataFrame:
    print(f"Loading Typhoid surveillance dataset from: {config.TYPHOID_SURVEILLANCE_DATA}")
    df = pd.read_csv(config.TYPHOID_SURVEILLANCE_DATA)
    df["Screening_Date"] = pd.to_datetime(df["Screening_Date"])

    confirmed_df = df[df["Case_Status"].str.lower() == "confirmed"].copy()
    print(f"Total records: {len(df)} | Confirmed cases: {len(confirmed_df)}")

    monthly = (
        confirmed_df.set_index("Screening_Date")
        .resample("MS")
        .size()
        .reset_index(name="y")
        .rename(columns={"Screening_Date": "ds"})
    )

    full_range = pd.date_range(start=monthly["ds"].min(), end=monthly["ds"].max(), freq="MS")
    monthly = (
        monthly.set_index("ds")
        .reindex(full_range, fill_value=0)
        .rename_axis("ds")
        .reset_index()
    )

    print(f"Total aggregated months: {len(monthly)} | Start: {monthly['ds'].min()} | End: {monthly['ds'].max()}")
    return monthly


def _fit_sarima(series: pd.Series, order=(1, 0, 1), seasonal_order=(1, 0, 0, 12)):
    return SARIMAX(
        series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)


def train_typhoid_model():
    monthly = load_typhoid_monthly_series()
    series = monthly.set_index("ds")["y"].asfreq("MS")
    order = (1, 0, 1)
    seasonal_order = (1, 0, 0, 12)
    n_months = len(series)

    # Expanding-window rolling-origin backtest across 4 historical splits
    split_points = [pt for pt in [34, 40, 46, 52] if pt + 3 <= n_months]
    model_specs = {
        "SARIMA_101_100_12": lambda tr, h: _fit_sarima(tr, order, seasonal_order).forecast(h).values,
        "Baseline_Seasonal_Naive": lambda tr, h: seasonal_naive_forecast(tr, h, season_length=12),
        "Baseline_Trailing_Mean_6M": lambda tr, h: trailing_mean_forecast(tr, h, window=6),
    }

    backtest = rolling_origin_backtest(series, model_specs, split_points=split_points, horizon=6)

    print("\n" + "=" * 72)
    print("TYPHOID ROLLING-ORIGIN BACKTEST COMPARISON (MAE / RMSE / sMAPE)")
    print("=" * 72)
    for name, stats in backtest.items():
        if stats.get("folds_evaluated", 0) > 0:
            print(
                f"{name:26s} | Folds={stats['folds_evaluated']} | "
                f"MAE={stats['mean_mae']:8.2f} | RMSE={stats['mean_rmse']:8.2f} | sMAPE={stats['mean_smape']:6.2f}%"
            )
        else:
            print(f"{name:26s} | FAILED: {stats.get('error')}")

    fitted_model = _fit_sarima(series, order, seasonal_order)
    future_forecast = fitted_model.forecast(steps=6)
    future_dates = pd.date_range(start=monthly["ds"].max() + pd.offsets.MonthBegin(1), periods=6, freq="MS")
    forecast_df = pd.DataFrame({
        "Date": future_dates.strftime("%Y-%m-%d"),
        "Predicted_Cases": np.maximum(future_forecast.values, 0.0).round().astype(int),
    })
    print("\nNext 6 Months Forecast Sample:")
    print(forecast_df.to_string(index=False))

    artifact = {
        "model": fitted_model,
        "model_name": f"SARIMA{order}x{seasonal_order}",
        "transform": "none",
        "months_trained": n_months,
        "backtest_summary": backtest,
    }

    save_destinations = [
        config.TYPHOID_FORECAST_MODEL,
        config.BASE_DIR / "typhoid" / "typhoid_sarima_monthly.pkl",
    ]
    for p in save_destinations:
        joblib.dump(artifact, p)
        print(f"Saved Typhoid forecast model to: {p}")

    save_evaluation_section(
        "typhoid",
        {
            "selected_model": artifact["model_name"],
            "months": n_months,
            "date_range": {"start": str(monthly["ds"].min().date()), "end": str(monthly["ds"].max().date())},
            "note": "Reported honestly alongside seasonal-naive and trailing-mean baselines.",
            "backtest": backtest,
        },
    )
    return artifact


if __name__ == "__main__":
    train_typhoid_model()
