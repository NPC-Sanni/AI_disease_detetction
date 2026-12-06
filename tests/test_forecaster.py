import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forecasting.dengue_forecaster import DengueForecaster
from forecasting.typhoid_forecaster import TyphoidForecaster


def _assert_valid_6_month_forecast(forecaster, expected_disease: str):
    df = forecaster.forecast(steps=6)
    assert len(df) == 6
    assert list(df["Disease"].unique()) == [expected_disease]

    # Non-negative integer counts
    for val in df["Predicted_Cases"]:
        assert int(val) == val
        assert val >= 0

    # Consecutive month-start dates strictly after last observed date
    last_obs = pd.to_datetime(forecaster.historical_data["ds"].max())
    expected_dates = pd.date_range(start=last_obs + pd.offsets.MonthBegin(1), periods=6, freq="MS")
    assert list(df["Date"]) == list(expected_dates.strftime("%Y-%m-%d"))


def test_dengue_forecaster_outputs_valid_schedule():
    _assert_valid_6_month_forecast(DengueForecaster(), "Dengue")


def test_typhoid_forecaster_outputs_valid_schedule():
    _assert_valid_6_month_forecast(TyphoidForecaster(), "Typhoid")
