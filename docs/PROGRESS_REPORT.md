# Progress Report — 40% Review Milestone
**Project:** Syndromic Event Early Warning System (NUML Final Year Project)  
**Repository:** `d:\NUML_FYP\models`  
**Milestone Status:** 13 / 13 engineering remediation tasks implemented (`100%` of the 40% review checklist)

---

## 1. Module Completion Status (Calculated from 13-Task Checklist)

| Module / Track | Checklist Tasks | Completed | Module % | Verification Status |
|---|---|---|---|---|
| Phase 1 — Time-Series Forecasting & Freshness | Task 5, Task 12 | 2 / 2 | 100% | Rolling-origin backtests verified (`train_dengue_forecast.py`, `train_typhoid_forecast.py`, `evaluate_exogenous_signals.py`) |
| Phase 2 — Outbreak & Anomaly Detection | Task 6, Task 11 | 2 / 2 | 100% | `pytest tests/test_anomaly_detector.py` & `tests/test_notifier.py` pass; Sep–Nov 2024 Dengue spike flagged `Critical` |
| Phase 3 — Clinical Triage Identification | Task 1, Task 2, Task 3, Task 4 | 4 / 4 | 100% | `train_identification.py`, `test_pipeline.py` (5 assertions), `tests/test_identifier.py` pass |
| Regional Surveillance & External Signals | Task 7, Task 12 | 2 / 2 | 100% | 4 real cities computed; 16 cities explicitly `"No data"`; `?demo=true` isolated; `tests/test_signals.py` passes |
| Security, Testing, Docs & Deployment | Task 8, Task 9, Task 10, Task 13 | 4 / 4 | 100% | `18` pytest tests pass; `npm run build` passes; Dockerfiles verified on disk (`docker compose build` pending Docker install) |

*Scope Note:* In the broader FYP roadmap (`docs/PROPOSAL_ALIGNMENT.md`), SMS alerting remains deferred beyond the 40% milestone, and live `docker compose build` requires a Docker Engine installation not present on this Windows workstation.

---

## 2. Verified Quantitative Metrics (Real Script & API Outputs)

### A. Time-Series Forecasting
- **Dengue (`training/train_dengue_forecast.py` — 37 months, 3-fold expanding-window backtest, clipped `>= 0`):**
  - `HW_Additive_Damped` *(selected)*: MAE `1366.67`, RMSE `1695.99`, sMAPE `149.51%`
  - `HW_Log1p_Additive`: MAE `1399.84`, RMSE `1862.12`, sMAPE `78.80%`
  - `HW_Additive`: MAE `1416.68`, RMSE `1755.32`, sMAPE `144.99%`
  - `HW_Multiplicative`: MAE `1426.47`, RMSE `1926.74`, sMAPE `80.16%`
  - `Baseline_Trailing_Mean_6M`: MAE `2151.39`, RMSE `2727.35`, sMAPE `92.41%`
  - `Baseline_Seasonal_Naive`: MAE `2922.17`, RMSE `3366.44`, sMAPE `98.98%`
- **Typhoid (`training/train_typhoid_forecast.py` — 58 months, 2,720 confirmed cases, 4-fold backtest):**
  - `SARIMA_101_100_12` *(production)*: MAE `12.59`, RMSE `15.06`, sMAPE `30.42%`
  - `Baseline_Trailing_Mean_6M`: MAE `11.53`, RMSE `13.92`, sMAPE `25.34%`
  - `Baseline_Seasonal_Naive`: MAE `18.42`, RMSE `21.09`, sMAPE `37.19%`
  - *(Historical notebook rationale in `typhoid/tyhpoid_forecast.ipynb`: Prophet default MAE `34.69`, V3 MAE `34.59` / RMSE `35.56`, V4 MAE `15.84` / RMSE `17.23` vs SARIMA MAE `11.45`.)*
- **Exogenous Google Trends Backtest (`training/evaluate_exogenous_signals.py`):**
  - Dengue: `HW_Additive_Damped_Baseline` (`MAE 1366.67`, `RMSE 1695.99`) vs `SARIMAX_GoogleTrends_Lag1M` (`MAE 1348.1`, `RMSE 1815.67`) — RMSE did not beat baseline.
  - Typhoid: `SARIMA_Univariate_Baseline` (`MAE 12.59`, `RMSE 15.06`) vs `SARIMAX_GoogleTrends_Lag1M` (`MAE 11.34`, `RMSE 13.82`) — improved MAE & RMSE; univariate production models were kept unchanged pending automated monthly Trends collection.

### B. Clinical Triage Identification (`training/train_identification.py`)
- **Model Selected:** `RandomForestClassifier` (`scikit-learn 1.9.0`), validation-selected threshold `0.34` (`max_f2_with_recall>=0.90`, validation `F2=0.4559`).
- **Held-Out Test Split (`1,961` samples: `1,878` Typhoid, `83` Dengue):**
  - Accuracy `76.29%` | Balanced Accuracy `84.74%` | Macro F1 `0.5552` | ROC-AUC `0.9213` | PR-AUC `0.3080`
  - Dengue Recall `93.98%` (`78 / 83`) | Dengue Precision `14.50%` (`460` false positives)
- **Stratified 5-Fold CV (`mean ± std`):** Balanced Accuracy `82.52% ± 1.77%`, ROC-AUC `0.9059 ± 0.0102`, Dengue Recall `92.06% ± 2.61%`, Dengue Precision `13.42% ± 1.93%`.
- **Baselines & Confound Ablations:**
  - `majority_class_typhoid`: Balanced Accuracy `0.5000`
  - `clinical_rule_fever_gt_7`: Balanced Accuracy `0.8070` (`Rec=0.9639`, `Prec=0.1085`)
  - `with_labs_6_features` (`+ Platelet_Count, WBC`): Holdout Balanced Accuracy `0.9550` (5-fold CV `0.9218 ± 0.0207`)
  - `symptoms_only_no_age_gender`: Holdout Balanced Accuracy `0.7806` (5-fold CV `0.8028 ± 0.0126`); permutation drop for `Age` = `+0.1891 ± 0.0327`.

### C. Anomaly Detection (`anomaly/risk_detector.py`)
- Iglewicz-Hoaglin Modified Z-score (`alert >= 2.0`, `critical >= 3.5`), in-sample standardized residual Z-score, and `IsolationForest` (`contamination=0.10`) run cleanly; historical scan flags the Sep–Nov 2024 Dengue spike (`Oct 2024 = 15,047` cases) as `Critical`.

---

## 3. Real vs. Simulated / Synthetic Inventory

| Component | Classification | Notes |
|---|---|---|
| National Dengue series (`Datasets/Dengue_Prophet_Cleaned.csv`) | **Real historical dataset** | 37 months (`2023-06-01` to `2026-06-01`); weak seasonal horizon flagged in API/UI. |
| Typhoid national + 4 cities (`Datasets/Typhoid_Surveillance_Clean.csv`) | **Real historical dataset** | 58 months ending `2025-07-01` (`data_is_stale: true` banner active); cities: `Islamabad`, `Karachi`, `Hyderabad`, `Lahore`. |
| Remaining 16 map cities (`regional_service.py`) | **Explicit `"No data"` / Opt-in `?demo=true` simulated** | Default endpoint returns `has_data=false`, `risk_level="No data"`. Simulated demo overlay requires `?demo=true` (banner shown). |
| Clinical dataset (`Dengue_Cleaned1.csv`, `typhoid_clean.csv`) | **Real non-Pakistani hospital cohorts** | Multi-source cohort confound; flagged with triage-prototype disclaimer in API, UI, and README. |
| Google Trends (`Datasets/external/google_trends_pk.csv`) | **Real external search interest (`geo="PK"`)** | Cached from `pytrends`; falls back cleanly to CSV cache if rate-limited (`Pearson r=0.6254` Dengue, `0.2579` Typhoid). |
| Pharmacy & School indicators (`Datasets/synthetic/synthetic_signals.csv`) | **Synthetic (`source="synthetic"`, `seed=42`)** | Explicitly badged as simulated auxiliary series in API responses and UI charts. |
| Alert notifications (`alerts/notifier.py`) | **Dry-run log (`alerts_log.jsonl`) + Supabase** | Live SMTP STARTTLS supported via env vars; runs in `dry_run` mode when `SMTP_HOST`/`SMTP_USER` are unset. |
| Supabase PostgreSQL (`db_client.py`) | **Live cloud persistence** | Connected via `.env`; stores patient screenings, forecasts, alerts, and healthcare centers. |

---

## 4. Known Risks & Remaining Work Before Full Production

1. **Port 8000 Existing Process Conflict:** During smoke verification on this machine, port `8000` already had an older server bound (`Errno 10048`), so verification ran cleanly on port `8010`. Restart the machine or stop the stale process on `8000` before starting `python main.py` for the panel demo.
2. **Stale Typhoid Horizon:** `Typhoid_Surveillance_Clean.csv` ends `2025-07-01`; live demonstrations should use the CSV upload tab (`Data & Sync`) to ingest newer surveillance rows or show the explicit freshness warning intentionally.
3. **Cross-Cohort Confound in Clinical Screening:** Non-Pakistani clinical datasets create demographic leakage (`Age` importance); local Pakistani hospital validation data are required post-40% milestone.
4. **Docker & CI Runtime Verification:** `docker` is not installed locally; run `docker compose up --build` in an environment with Docker Engine to verify container builds.
5. **SMS Alerting & Real Pharmacy Feeds:** Deferred to post-40% milestones.
