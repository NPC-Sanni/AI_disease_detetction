"""
Phase 2: Outbreak Anomaly & Risk Detection Engine
Combines:
  1. Classical Z-score (backward compatibility)
  2. Iglewicz-Hoaglin Modified Z-score: 0.6745 * (x - median) / MAD
  3. Residual-based detection against fitted forecaster expectations
  4. IsolationForest on [value, month-over-month change, rolling mean, rolling std]

Combined Risk Classification Rule (explicit):
  - Critical: modified_z >= MODIFIED_Z_CRITICAL_THRESHOLD (3.5)
              OR (isolation_forest_flag AND z_score >= Z_ALERT_THRESHOLD (2.0))
  - Alert:    z_score >= Z_ALERT_THRESHOLD (2.0)
              OR isolation_forest_flag
              OR modified_z >= MODIFIED_Z_ALERT_THRESHOLD (2.0)
              OR residual_z >= RESIDUAL_Z_ALERT_THRESHOLD (2.0)
  - Normal:   otherwise
"""

from typing import Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import config


def classify_zscore(z: float) -> str:
    """
    Standard Z-score classification rule (kept for backward compatibility):
    - Normal:   Z < 2.0
    - Alert:    2.0 <= Z < 3.0
    - Critical: Z >= 3.0
    """
    if z < config.Z_ALERT_THRESHOLD:
        return "Normal"
    elif z < config.Z_CRITICAL_THRESHOLD:
        return "Alert"
    else:
        return "Critical"


def compute_modified_zscore(values: np.ndarray) -> np.ndarray:
    """
    Iglewicz-Hoaglin modified Z-score: M_i = 0.6745 * (x_i - median) / MAD.
    Resistant to extreme spike inflation (e.g., Oct 2024 Dengue surge).
    """
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return arr
    median = float(np.median(arr))
    abs_dev = np.abs(arr - median)
    mad = float(np.median(abs_dev))
    if mad <= 1e-9:
        mean_ad = float(np.mean(abs_dev))
        scale = mean_ad * 1.2533 if mean_ad > 1e-9 else 1.0
        return 0.6745 * (arr - median) / scale
    return 0.6745 * (arr - median) / mad


def classify_combined_risk(
    z_score: float,
    modified_z: float,
    iso_flag: bool,
    residual_z: float = 0.0,
) -> str:
    """
    Combined outbreak risk rule:
      - Critical: modified_z >= 3.5 OR (IsolationForest flags AND z_score >= 2.0)
      - Alert:    z_score >= 2.0 OR IsolationForest flags OR modified_z >= 2.0 OR residual_z >= 2.0
      - Normal:   otherwise
    """
    if modified_z >= config.MODIFIED_Z_CRITICAL_THRESHOLD or (
        iso_flag and z_score >= config.Z_ALERT_THRESHOLD
    ):
        return "Critical"
    if (
        z_score >= config.Z_ALERT_THRESHOLD
        or iso_flag
        or modified_z >= config.MODIFIED_Z_ALERT_THRESHOLD
        or residual_z >= config.RESIDUAL_Z_ALERT_THRESHOLD
    ):
        return "Alert"
    return "Normal"


class RiskDetector:
    def __init__(
        self,
        alert_threshold: float = None,
        critical_threshold: float = None,
        modified_critical_threshold: float = None,
        contamination: float = None,
    ):
        self.alert_threshold = alert_threshold or config.Z_ALERT_THRESHOLD
        self.critical_threshold = critical_threshold or config.Z_CRITICAL_THRESHOLD
        self.modified_critical_threshold = modified_critical_threshold or config.MODIFIED_Z_CRITICAL_THRESHOLD
        self.contamination = contamination or config.ISOLATION_FOREST_CONTAMINATION

    def evaluate_case_count(self, cases: float, mean: float, std: float) -> dict:
        """
        Evaluate a single case observation or predicted count against historical baseline.
        """
        std = std if std > 1e-6 else 1.0
        z_score = (cases - mean) / std
        risk_level = classify_zscore(z_score)
        is_anomaly = risk_level in ["Alert", "Critical"]

        return {
            "cases": round(cases, 1),
            "baseline_mean": round(mean, 1),
            "baseline_std": round(std, 1),
            "z_score": round(float(z_score), 2),
            "risk_level": risk_level,
            "is_anomaly": is_anomaly,
        }

    def assess_forecast(self, forecast_df: pd.DataFrame, baseline_stats: dict) -> pd.DataFrame:
        """
        Annotate a forecast DataFrame with Z-score, modified-Z against global median/MAD
        (when available), and risk classification.
        Expects columns: ['Date', 'Disease', 'Predicted_Cases'].
        """
        df = forecast_df.copy()
        seasonal = baseline_stats.get("seasonal_baselines", {})

        baseline_means = []
        baseline_stds = []
        z_scores = []

        for _, row in df.iterrows():
            m_mean = baseline_stats.get("mean", 0.0)
            m_std = baseline_stats.get("std", 1.0)

            if seasonal:
                try:
                    month_num = pd.to_datetime(row["Date"]).month
                    if month_num in seasonal:
                        m_mean = seasonal[month_num].get("mean", m_mean)
                        m_std = seasonal[month_num].get("std", m_std)
                except Exception:
                    pass

            m_std = m_std if m_std > 1e-6 else 1.0
            z = (row["Predicted_Cases"] - m_mean) / m_std

            baseline_means.append(round(m_mean, 1))
            baseline_stds.append(round(m_std, 1))
            z_scores.append(round(float(z), 2))

        df["Baseline_Mean"] = baseline_means
        df["Baseline_Std"] = baseline_stds
        df["Z_Score"] = z_scores
        df["Risk_Level"] = df["Z_Score"].apply(classify_zscore)
        df["Is_Anomaly"] = df["Risk_Level"].isin(["Alert", "Critical"])

        return df

    def detect_isolation_forest(self, values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """
        Runs sklearn IsolationForest on [value, mom_change, rolling_mean, rolling_std].
        Returns (boolean anomaly flags, raw decision_function anomaly scores).
        """
        s = pd.Series(values, dtype=float).reset_index(drop=True)
        if len(s) < 6:
            return np.zeros(len(s), dtype=bool), np.zeros(len(s), dtype=float)

        feat_df = pd.DataFrame({
            "value": s,
            "mom_change": s.diff().fillna(0.0),
            "rolling_mean": s.rolling(window=3, min_periods=1).mean(),
            "rolling_std": s.rolling(window=3, min_periods=1).std().fillna(0.0),
        })
        scaled = StandardScaler().fit_transform(feat_df.values)
        iso = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_estimators=200,
        )
        preds = iso.fit_predict(scaled)
        scores = -iso.decision_function(scaled)  # higher = more anomalous
        # Flag high-magnitude or positive-spike anomalies (ignore mild drops below median)
        median_val = float(s.median())
        flags = (preds == -1) & (s.values >= median_val)
        return flags, np.round(scores, 4)

    def assess_residuals(
        self,
        actual_values: np.ndarray,
        fitted_values: Optional[np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes in-sample / one-step-ahead residuals (actual - expected) and
        robust standardized residual Z-scores using MAD of residuals.
        """
        actual_arr = np.asarray(actual_values, dtype=float)
        if fitted_values is None or len(fitted_values) != len(actual_arr):
            zeros = np.zeros(len(actual_arr), dtype=float)
            return zeros, zeros, np.zeros(len(actual_arr), dtype=bool)

        fitted_arr = np.asarray(fitted_values, dtype=float)
        residuals = actual_arr - fitted_arr
        res_z = compute_modified_zscore(residuals)
        flags = res_z >= config.RESIDUAL_Z_ALERT_THRESHOLD
        return np.round(residuals, 2), np.round(res_z, 2), flags

    def scan_historical(
        self,
        historical_df: pd.DataFrame,
        disease_name: str,
        fitted_values: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """
        Scans a historical monthly series ['ds', 'y'] using:
          - Classical Z-score
          - Iglewicz-Hoaglin Modified Z-score (median / MAD)
          - IsolationForest on [value, mom_change, rolling_mean, rolling_std]
          - Residual Z-score (when fitted_values from forecaster are supplied)
          - Combined risk classification rule
        """
        df = historical_df.copy().reset_index(drop=True)
        values = pd.to_numeric(df["y"], errors="coerce").fillna(0.0)
        mean = float(values.mean())
        std = float(values.std()) if float(values.std()) > 1e-6 else 1.0

        z_scores = ((values - mean) / std).round(2)
        mod_z = np.round(compute_modified_zscore(values.values), 2)
        iso_flags, iso_scores = self.detect_isolation_forest(values)
        residuals, res_z, res_flags = self.assess_residuals(values.values, fitted_values)

        combined_levels = [
            classify_combined_risk(
                z_score=float(z_scores.iloc[i]),
                modified_z=float(mod_z[i]),
                iso_flag=bool(iso_flags[i]),
                residual_z=float(res_z[i]),
            )
            for i in range(len(df))
        ]

        df["Disease"] = disease_name
        df["Baseline_Mean"] = round(mean, 1)
        df["Baseline_Std"] = round(std, 1)
        df["Baseline_Median"] = round(float(values.median()), 1)
        df["Z_Score"] = z_scores
        df["Modified_Z_Score"] = mod_z
        df["Isolation_Forest_Flag"] = iso_flags
        df["Isolation_Forest_Score"] = iso_scores
        df["Residual"] = residuals
        df["Residual_Z_Score"] = res_z
        df["Residual_Flag"] = res_flags
        df["Risk_Level"] = combined_levels
        df["Is_Anomaly"] = df["Risk_Level"].isin(["Alert", "Critical"])

        return df
