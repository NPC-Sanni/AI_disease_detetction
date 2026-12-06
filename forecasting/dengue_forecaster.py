import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import config
from training.forecast_evaluation import compute_freshness_metadata
from training.train_dengue_forecast import train_dengue_model, load_dengue_series


class DengueForecaster:
    def __init__(self, model_path: Path = None):
        self.model_path = model_path or config.DENGUE_FORECAST_MODEL
        self.model = None
        self.transform = "none"
        self.model_name = "Holt-Winters Exponential Smoothing"
        self.raw_artifact = self._load_or_train()
        self._unpack_artifact(self.raw_artifact)
        self._historical_df = None
        self.data_source = "baseline_csv"

    def _unpack_artifact(self, artifact) -> None:
        if isinstance(artifact, dict) and "model" in artifact:
            self.model = artifact["model"]
            self.transform = artifact.get("transform", "none")
            self.model_name = artifact.get("model_name", "Holt-Winters Exponential Smoothing")
        else:
            self.model = artifact
            self.transform = "none"
            self.model_name = "Holt-Winters Exponential Smoothing"

    def set_runtime_state(self, df: pd.DataFrame, fitted_model, source: str = "uploaded_csv", transform: str = "none") -> None:
        """Overrides active series and fitted model in memory for live ingestion or sync."""
        clean_df = df.copy()
        clean_df["ds"] = pd.to_datetime(clean_df["ds"])
        clean_df["y"] = pd.to_numeric(clean_df["y"], errors="coerce").fillna(0.0)
        self._historical_df = clean_df.sort_values("ds").reset_index(drop=True)
        self.model = fitted_model
        self.transform = transform
        self.data_source = source

    def reset_runtime_state(self) -> None:
        """Restores the original baseline dataset and pre-trained model artifact."""
        self.raw_artifact = self._load_or_train()
        self._unpack_artifact(self.raw_artifact)
        self._historical_df = None
        self.data_source = "baseline_csv"

    def _load_or_train(self):
        if self.model_path.exists():
            try:
                return joblib.load(self.model_path)
            except Exception as e:
                print(f"Warning: Failed to load {self.model_path}: {e}")

        fallback = config.BASE_DIR / "dengue" / "dengue_holt_winters_monthly.pkl"
        if fallback.exists():
            try:
                return joblib.load(fallback)
            except Exception:
                pass

        print("Dengue model not found or corrupted. Training now...")
        return train_dengue_model()

    @property
    def historical_data(self) -> pd.DataFrame:
        if self._historical_df is None:
            self._historical_df = load_dengue_series()
        return self._historical_df

    def get_monthly_seasonal_stats(self) -> dict:
        df = self.historical_data.copy()
        df["month"] = pd.to_datetime(df["ds"]).dt.month
        stats = {}
        global_mean = float(df["y"].mean())
        global_std = float(df["y"].std()) if float(df["y"].std()) > 1e-6 else max(global_mean * 0.25, 1.0)
        for m in range(1, 13):
            m_vals = df[df["month"] == m]["y"]
            if len(m_vals) > 0:
                m_mean = float(m_vals.mean())
                m_std = float(m_vals.std()) if len(m_vals) > 1 and float(m_vals.std()) > 1e-6 else max(m_mean * 0.25, 1.0)
            else:
                m_mean = global_mean
                m_std = global_std
            stats[m] = {"mean": round(m_mean, 1), "std": round(m_std, 1)}
        return stats

    def get_historical_stats(self) -> dict:
        df = self.historical_data
        mean_val = float(df["y"].mean())
        std_val = float(df["y"].std())
        last_dt = df["ds"].max()
        freshness = compute_freshness_metadata(last_dt, "Dengue")
        return {
            "disease": "Dengue",
            "model_name": self.model_name,
            "data_source": self.data_source,
            "mean": round(mean_val, 1),
            "std": round(std_val, 1),
            "total_months": len(df),
            "last_date": str(last_dt.date()),
            "last_cases": int(df["y"].iloc[-1]),
            "seasonal_baselines": self.get_monthly_seasonal_stats(),
            **freshness,
        }

    def get_fitted_values(self) -> np.ndarray:
        """Returns in-sample expected values in original case-count scale."""
        fitted = np.asarray(self.model.fittedvalues, dtype=float)
        if self.transform == "log1p":
            fitted = np.expm1(fitted)
        return np.maximum(fitted, 0.0)

    def forecast(self, steps: int = 6) -> pd.DataFrame:
        """
        Forecast Dengue cases for the next `steps` months.
        Returns a DataFrame with columns: ['Date', 'Disease', 'Predicted_Cases'].
        """
        last_date = self.historical_data["ds"].max()
        pred_raw = np.asarray(self.model.forecast(steps=steps), dtype=float)
        if self.transform == "log1p":
            pred_raw = np.expm1(pred_raw)

        future_dates = pd.date_range(
            start=last_date + pd.offsets.MonthBegin(1),
            periods=steps,
            freq="MS"
        )

        return pd.DataFrame({
            "Date": future_dates.strftime("%Y-%m-%d"),
            "Disease": "Dengue",
            "Predicted_Cases": np.maximum(pred_raw, 0.0).round().astype(int),
        })
