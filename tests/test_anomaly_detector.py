import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from anomaly.risk_detector import (
    RiskDetector,
    classify_combined_risk,
    classify_zscore,
    compute_modified_zscore,
)
from forecasting.dengue_forecaster import DengueForecaster
from forecasting.typhoid_forecaster import TyphoidForecaster


def test_classify_zscore_boundaries():
    assert classify_zscore(1.99) == "Normal"
    assert classify_zscore(2.0) == "Alert"
    assert classify_zscore(2.99) == "Alert"
    assert classify_zscore(3.0) == "Critical"


def test_combined_risk_rules():
    assert classify_combined_risk(z_score=1.0, modified_z=3.5, iso_flag=False) == "Critical"
    assert classify_combined_risk(z_score=2.0, modified_z=1.5, iso_flag=True) == "Critical"
    assert classify_combined_risk(z_score=2.1, modified_z=1.5, iso_flag=False) == "Alert"
    assert classify_combined_risk(z_score=1.0, modified_z=1.0, iso_flag=True) == "Alert"
    assert classify_combined_risk(z_score=1.2, modified_z=1.2, iso_flag=False, residual_z=0.5) == "Normal"


def test_dengue_2024_spike_flagged():
    detector = RiskDetector()
    dengue = DengueForecaster()
    scan = detector.scan_historical(
        dengue.historical_data,
        "Dengue",
        fitted_values=dengue.get_fitted_values(),
    )
    flagged_dates = set(scan[scan["Is_Anomaly"]]["ds"].dt.strftime("%Y-%m-%d"))
    for spike_month in ["2024-09-01", "2024-10-01", "2024-11-01"]:
        assert spike_month in flagged_dates, f"Expected {spike_month} to be flagged in Dengue scan"


def test_typhoid_historical_scan_runs():
    detector = RiskDetector()
    typhoid = TyphoidForecaster()
    scan = detector.scan_historical(
        typhoid.historical_data,
        "Typhoid",
        fitted_values=typhoid.get_fitted_values(),
    )
    assert len(scan) == len(typhoid.historical_data)
    assert "Modified_Z_Score" in scan.columns
    assert "Isolation_Forest_Flag" in scan.columns
    assert "Residual_Z_Score" in scan.columns
    assert scan["Is_Anomaly"].any()


if __name__ == "__main__":
    test_classify_zscore_boundaries()
    test_combined_risk_rules()
    test_dengue_2024_spike_flagged()
    test_typhoid_historical_scan_runs()
    print("ALL ANOMALY DETECTOR TESTS PASSED!")
