"""
Generate deterministic synthetic auxiliary syndromic signals (pharmacy OTC sales
and school absenteeism) correlated with historical Dengue & Typhoid surveillance data.

Every row carries explicit `source="synthetic"` provenance so simulated signals
are never confused with live hospital or external public health records.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

import config
from training.train_typhoid_forecast import load_typhoid_monthly_series

RANDOM_SEED = 42


def generate_synthetic_signals(
    output_path: Path = None,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Builds aligned monthly synthetic pharmacy sales and school absenteeism series."""
    rng = np.random.default_rng(seed)
    target_path = Path(output_path) if output_path else config.SYNTHETIC_SIGNALS_DATA
    target_path.parent.mkdir(parents=True, exist_ok=True)

    dengue_df = pd.read_csv(config.DENGUE_TS_DATA)
    dengue_df["ds"] = pd.to_datetime(dengue_df["ds"]).dt.to_period("M").dt.to_timestamp()
    dengue_df["dengue_cases"] = pd.to_numeric(dengue_df["y"], errors="coerce").fillna(0.0)

    typhoid_df = load_typhoid_monthly_series()
    typhoid_df["ds"] = pd.to_datetime(typhoid_df["ds"]).dt.to_period("M").dt.to_timestamp()
    typhoid_df["typhoid_cases"] = pd.to_numeric(typhoid_df["y"], errors="coerce").fillna(0.0)

    min_date = min(dengue_df["ds"].min(), typhoid_df["ds"].min())
    max_date = max(dengue_df["ds"].max(), typhoid_df["ds"].max())
    calendar = pd.DataFrame({"date": pd.date_range(min_date, max_date, freq="MS")})

    merged = (
        calendar.merge(dengue_df[["ds", "dengue_cases"]], left_on="date", right_on="ds", how="left")
        .drop(columns=["ds"])
        .merge(typhoid_df[["ds", "typhoid_cases"]], left_on="date", right_on="ds", how="left")
        .drop(columns=["ds"])
    )

    # Normalized disease intensity proxy where available, fallback to median when outside dataset range
    d_fill = merged["dengue_cases"].fillna(merged["dengue_cases"].median()).to_numpy(dtype=float)
    t_fill = merged["typhoid_cases"].fillna(merged["typhoid_cases"].median()).to_numpy(dtype=float)

    d_norm = d_fill / max(float(np.percentile(d_fill, 95)), 1.0)
    t_norm = t_fill / max(float(np.percentile(t_fill, 95)), 1.0)

    # Slight 1-month leading/concurrent symptom signal + seasonal winter/monsoon baseline
    month_num = merged["date"].dt.month.to_numpy(dtype=float)
    seasonal_fever = 0.25 * np.sin(2.0 * np.pi * (month_num - 7.0) / 12.0) + 0.25

    combined_burden = 0.55 * np.clip(d_norm, 0.0, 2.5) + 0.45 * np.clip(t_norm, 0.0, 2.0)
    leading_burden = np.roll(combined_burden, -1)
    leading_burden[-1] = combined_burden[-1]

    # Synthetic OTC antipyretic & ORS sales index (0-100+ index)
    antipyretic_raw = (
        32.0
        + 36.0 * (0.65 * combined_burden + 0.35 * leading_burden)
        + 10.0 * seasonal_fever
        + rng.normal(0.0, 4.2, size=len(merged))
    )
    ors_raw = (
        28.0
        + 34.0 * combined_burden
        + 12.0 * np.maximum(np.sin(2.0 * np.pi * (month_num - 5.0) / 12.0), 0.0)
        + rng.normal(0.0, 3.8, size=len(merged))
    )

    # Synthetic school absenteeism percentage (typical 2.5%-12%, lower in June-July summer break)
    summer_break = np.where(np.isin(month_num, [6, 7]), -1.4, 0.0)
    absenteeism_raw = (
        3.2
        + 4.5 * np.clip(0.5 * combined_burden + 0.5 * t_norm, 0.0, 2.0)
        + summer_break
        + rng.normal(0.0, 0.55, size=len(merged))
    )

    out_df = pd.DataFrame({
        "date": merged["date"].dt.strftime("%Y-%m-%d"),
        "dengue_cases": merged["dengue_cases"].round(1),
        "typhoid_cases": merged["typhoid_cases"].round(1),
        "pharmacy_antipyretic_sales_index": np.round(np.clip(antipyretic_raw, 10.0, 140.0), 2),
        "pharmacy_ors_sales_index": np.round(np.clip(ors_raw, 10.0, 140.0), 2),
        "school_absenteeism_rate_pct": np.round(np.clip(absenteeism_raw, 1.0, 18.0), 2),
        "source": "synthetic",
        "generator_seed": seed,
    })

    out_df.to_csv(target_path, index=False)
    print(f"Generated {len(out_df)} synthetic monthly signal rows at {target_path} (seed={seed}).")
    return out_df


if __name__ == "__main__":
    generate_synthetic_signals()
