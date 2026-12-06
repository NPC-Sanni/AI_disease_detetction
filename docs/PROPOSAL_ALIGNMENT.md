# Proposal Alignment & Architecture Rationale
**Syndromic Event Early Warning System (NUML FYP)**

This document aligns the original FYP project proposal with the current implemented system, explains model substitutions with empirical figures, and documents known dataset and modeling limitations.

---

## 1. Proposal vs. Implementation Status

| Proposal Item | Status | Implementation / Evidence |
|---|---|---|
| Time-Series Forecasting (Dengue & Typhoid) | **Changed** | Switched from Prophet/ARIMA to **Holt-Winters** (`HW_Additive_Damped`) for Dengue (`forecasting/dengue_forecaster.py`) and **SARIMA(1,0,1)x(1,0,0,12)** for Typhoid (`forecasting/typhoid_forecaster.py`) after Prophet underperformed in notebook experiments and on supervisor guidance. |
| Z-Score Anomaly Detection | **Done** | Implemented classical Z-score + upgraded Iglewicz-Hoaglin **Modified Z-score** (median/MAD) and **in-sample residual Z-score** in `anomaly/risk_detector.py`. |
| Isolation Forest Anomaly Detection | **Done** | Implemented `sklearn.ensemble.IsolationForest` on `[value, mom_change, rolling_mean, rolling_std]` inside `anomaly/risk_detector.py`. |
| Risk Level Categorization (`Normal` / `Alert` / `Critical`) | **Done** | Explicit combined risk rule in `anomaly/risk_detector.py`: `Critical` if `modified_z >= 3.5` or (`IsolationForest` flags AND `z >= 2.0`), `Alert` if `z >= 2.0` or `IsolationForest` flags or `modified_z >= 2.0` or `residual_z >= 2.0`. |
| Interactive Dashboard with Maps & Charts | **Done** | Vite + React frontend (`frontend/src/`) with Chart.js forecasts, Leaflet/SVG Pakistan surveillance map (`DiseaseMap.jsx`), and CSV/external sync (`DataIngestion.jsx`). |
| Cloud Database Persistence | **Done** | Supabase PostgreSQL integration (`db_client.py`) storing `patient_intakes`, `surveillance_forecasts`, `outbreak_alerts`, and `healthcare_centers`. |
| Email Alert Notifications | **Done** | SMTP + STARTTLS notifier (`alerts/notifier.py`) with `(disease, month, risk_level)` deduplication, dry-run `alerts_log.jsonl`, Supabase persistence, and `POST /api/v1/alerts/test`. |
| SMS Alert Notifications | **Planned** | Deferred beyond the current 40% milestone; email/log alerting prioritized first. |
| Google Trends Search Signal | **Done** | `pytrends` (`geo="PK"`) monthly signal ingestion (`signals_service.py`) cached to `Datasets/external/google_trends_pk.csv`; rolling-origin backtest evaluated (`training/evaluate_exogenous_signals.py`): ex-ante lag-1 SARIMAX improved Typhoid (`MAE 11.34` vs `12.59`, `RMSE 13.82` vs `15.06`) while Dengue RMSE did not beat `HW_Additive_Damped` (`1815.67` vs `1695.99`), so univariate production models were kept unchanged. |
| Synthetic Pharmacy Sales & School Absenteeism Signals | **Done** | Fixed-seed (`seed=42`) generator (`scripts/generate_synthetic_signals.py`) outputting `Datasets/synthetic/synthetic_signals.csv` strictly tagged `source="synthetic"` and rendered in UI charts. |
| Docker Containerization | **Done** | Backend (`backend/Dockerfile`), multi-stage React/Nginx frontend (`frontend/Dockerfile`, `frontend/nginx.conf`), `docker-compose.yml`, and `.dockerignore`. |
| Clinical Disease Identification (Dengue vs. Typhoid) | **Added** | Added at supervisor's request to support triage differentiation (`identification/identifier.py`, `training/train_identification.py`, `RandomForestClassifier`). |

---

## 2. Model Selection Rationale (Why Prophet Was Dropped)

The original proposal specified **Prophet** and standard **ARIMA**. During empirical evaluation in `typhoid/tyhpoid_forecast.ipynb` (58 monthly Typhoid surveillance counts, 46 training / 12 test months), Prophet struggled on short epidemiological monthly counts and produced substantially higher error than SARIMA:

| Experiment (from `typhoid/tyhpoid_forecast.ipynb`) | MAE | RMSE | Notes |
|---|---|---|---|
| Prophet (default yearly seasonality) | `34.69` | — | Over-extrapolated seasonal swings |
| Prophet V3 (linear growth, tuned priors) | `34.59` | `35.56` | High forecast bias on low-count months |
| Prophet V4 (flat growth, no yearly seasonality) | `15.84` | `17.23` | Improved, but still higher error |
| SARIMA `(1,1,1)x(1,0,1,12)` (12-month split) | `11.45` | — | Outperformed all Prophet variants (3-fold avg MAE `12.45`, RMSE `13.46`) |

Following supervisor/advisor guidance, Prophet was replaced in production with:
1. **Dengue — Holt-Winters (`HW_Additive_Damped`):** Selected via 3-fold expanding-window rolling-origin backtesting (`training/train_dengue_forecast.py`) over additive, multiplicative, log1p-additive, seasonal-naive, and trailing-mean baselines:
   - `HW_Additive_Damped`: MAE `1366.67`, RMSE `1695.99`, sMAPE `149.51%`
   - `HW_Log1p_Additive`: MAE `1399.84`, RMSE `1862.12`, sMAPE `78.80%`
   - `HW_Additive`: MAE `1416.68`, RMSE `1755.32`, sMAPE `144.99%`
   - `HW_Multiplicative`: MAE `1426.47`, RMSE `1926.74`, sMAPE `80.16%`
   - `Baseline_Trailing_Mean_6M`: MAE `2151.39`, RMSE `2727.35`, sMAPE `92.41%`
   - `Baseline_Seasonal_Naive`: MAE `2922.17`, RMSE `3366.44`, sMAPE `98.98%`
2. **Typhoid — SARIMA `(1,0,1)x(1,0,0,12)`:** Evaluated honestly across 4 expanding-window folds (`training/train_typhoid_forecast.py`):
   - `SARIMA_101_100_12`: MAE `12.59`, RMSE `15.06`, sMAPE `30.42%`
   - `Baseline_Trailing_Mean_6M`: MAE `11.53`, RMSE `13.92`, sMAPE `25.34%`
   - `Baseline_Seasonal_Naive`: MAE `18.42`, RMSE `21.09`, sMAPE `37.19%`
   *(Note: Trailing 6-month mean slightly outperforms SARIMA on average MAE/sMAPE over these 4 folds while SARIMA captures seasonal structure better than seasonal-naive; both are reported transparently.)*

---

## 3. System Architecture Diagram

```mermaid
flowchart LR
    DS["Data Sources<br/>(Surveillance CSVs, OpenDengue/WHO, Clinical Intake, External Signals)"] --> ING["Ingestion & Cleaning<br/>(ingestion_service.py, regional_service.py, training/)"]
    ING --> FC["Phase 1: Forecasting<br/>(Holt-Winters Dengue, SARIMA Typhoid)"]
    ING --> ID["Phase 3: Clinical Triage<br/>(RandomForestClassifier)"]
    FC --> ANOM["Phase 2: Anomaly Detection<br/>(Classical Z, Modified-Z, Residuals, IsolationForest)"]
    ANOM --> RISK["Unified Risk Engine<br/>(pipeline.py: Normal / Alert / Critical)"]
    ID --> RISK
    RISK --> ALERTS["Alerts & Persistence<br/>(Supabase DB, SMTP Notifier, logs)"]
    RISK --> UI["FastAPI + React Dashboard<br/>(Charts, Pakistan Map, Screening, Data & Sync)"]
```

---

## 4. Known Limitations

1. **Limited Seasonal Cycles for Dengue:** `Dengue_Prophet_Cleaned.csv` contains `37` monthly observations (`2023-06-01` to `2026-06-01`, ~3.1 seasonal cycles), which makes 12-month seasonal estimates sensitive to single extreme years such as October 2024 (`15,047` cases).
2. **Surveillance Data Staleness:** `Typhoid_Surveillance_Clean.csv` ends `2025-07-01` and `Dengue_Prophet_Cleaned.csv` ends `2026-06-01`. The API explicitly flags `data_is_stale: true` and returns a `data_freshness_warning` when observations lag more than 3 months behind the current date.
3. **City Coverage Gaps:** Real city-level surveillance data only exists for 4 cities in `Typhoid_Surveillance_Clean.csv` (`Islamabad`, `Karachi`, `Hyderabad`, `Lahore`). All other cities default to `risk_level="No data"` unless the user explicitly enables simulated `?demo=true` mode.
4. **Non-Pakistani Multi-Source Clinical Data:** The Phase 3 classifier is trained on `Dengue_Cleaned1.csv` (`416` hospital/travel-associated cases from 2010–2019, ~70% male) and `typhoid_clean.csv` (`9,386` confirmed cases from a separate source). Demographic features such as `Age` reflect dataset confound (removing `Age` and `Gender` drops hold-out balanced accuracy from `84.74%` to `78.06%`). The clinical module is strictly a triage-support prototype, not a diagnostic device.
