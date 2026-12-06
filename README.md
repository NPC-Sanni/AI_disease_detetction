# Syndromic Event Early Warning System
**Final Year Project (FYP) — National University of Modern Languages (NUML)**

An integrated public health surveillance and clinical triage-support system for **Dengue** and **Typhoid**, combining monthly time-series forecasting, multi-method outbreak anomaly detection, regional Pakistan surveillance mapping, and clinical triage classification.

---

## System Overview

1. **Phase 1: Time-Series Forecasting (`forecasting/`)**
   - **Dengue:** Monthly case projections using **Holt-Winters Exponential Smoothing** (`HW_Additive_Damped`, selected via 3-fold rolling-origin backtesting over additive, multiplicative, and log1p variants).
   - **Typhoid:** Monthly surveillance case projections using **SARIMA(1,0,1)x(1,0,0,12)**.
   - *(See [docs/PROPOSAL_ALIGNMENT.md](docs/PROPOSAL_ALIGNMENT.md) for why Prophet was replaced after underperforming in experiments.)*
2. **Phase 2: Outbreak Anomaly & Risk Detection (`anomaly/risk_detector.py`)**
   - Evaluates observations using classical Z-score, Iglewicz-Hoaglin **Modified Z-score** (`0.6745 * (x - median) / MAD`), in-sample forecaster residuals, and `sklearn` **IsolationForest** on `[value, mom_change, rolling_mean, rolling_std]`.
   - Combined Risk Classification:
     - **Critical:** `modified_z >= 3.5` OR (`IsolationForest` flags AND `z_score >= 2.0`)
     - **Alert:** `z_score >= 2.0` OR `IsolationForest` flags OR `modified_z >= 2.0` OR `residual_z >= 2.0`
     - **Normal:** otherwise
3. **Phase 3: Clinical Patient Identification (`identification/identifier.py`)**
   - A `RandomForestClassifier` (`n_estimators=200, max_depth=6, class_weight="balanced"`, selected over Logistic Regression and Calibrated SVC on validation-tuned metrics).
   - Uses 4 intake features (`Age`, `Gender`, `Fever_Duration`, `Skin_Manifestation`) with a validation-selected threshold (`0.34`, targeting Dengue recall >= 0.90) to assist triage differentiation.
4. **Unified Pipeline, API & Dashboard (`pipeline.py`, `main.py`, `frontend/`)**
   - Connects forecasting, anomaly detection, batch CSV ingestion, OpenDengue/WHO synchronization, regional city surveillance, and Supabase cloud logging into a FastAPI REST API and React + Vite dashboard.

---

## Project Structure

```text
models/
├── .github/workflows/ci.yml              # Automated pytest + frontend build CI
├── alerts/
│   ├── __init__.py
│   └── notifier.py                       # SMTP + STARTTLS & dry-run JSONL alert notifier
├── anomaly/
│   ├── __init__.py
│   └── risk_detector.py                  # Z-score, Modified-Z, Residual & IsolationForest detector
├── Datasets/
│   ├── Dengue_Prophet_Cleaned.csv        # Dengue monthly time series (37 months: 2023-06 to 2026-06)
│   ├── Typhoid_Surveillance_Clean.csv    # Typhoid surveillance records (39,834 rows; 4 cities)
│   ├── Dengue_Cleaned1.csv               # Dengue clinical records (416 samples)
│   ├── typhoid_clean.csv                 # Typhoid clinical records (31,087 rows; 9,386 confirmed)
│   ├── Dengue_Cleaned.csv                # Dengue clinical subset
│   └── dengue.csv.csv                    # Raw dengue records
├── dengue/
│   ├── Dengue_forecast.ipynb
│   └── dengue_holt_winters_monthly.pkl
├── docs/
│   └── PROPOSAL_ALIGNMENT.md             # Proposal status matrix, rationale, and Mermaid diagram
├── forecasting/
│   ├── __init__.py
│   ├── dengue_forecaster.py              # Holt-Winters wrapper & freshness checks
│   └── typhoid_forecaster.py             # SARIMA wrapper & freshness checks
├── frontend/                             # React + Vite web dashboard (pinned dependencies)
│   ├── index.html
│   ├── package.json
│   ├── styles.css
│   └── src/
│       ├── App.jsx
│       ├── DataIngestion.jsx             # Batch CSV evaluation & OpenDengue/WHO sync
│       ├── DiseaseMap.jsx                # City surveillance map + optional ?demo=true toggle
│       ├── Login.jsx
│       ├── Profile.jsx
│       └── main.jsx
├── identification/
│   ├── __init__.py
│   ├── identifier.py                     # RandomForest inference & threshold consistency
│   ├── identification_v1.ipynb
│   └── disease_identification_rf.pkl
├── saved_models/
│   ├── dengue_holt_winters_monthly.pkl
│   ├── typhoid_sarima_monthly.pkl
│   ├── disease_identification_rf.pkl
│   ├── evaluation_report.json            # Rolling-origin forecasting backtest metrics
│   ├── identification_evaluation.json    # Classifier comparison, 5-fold CV & ablations
│   └── opendengue_pakistan_cache.json    # Offline cache for OpenDengue Pakistan feed
├── scripts/
│   └── tasks.ps1                         # PowerShell task runner (train-all, test, run-api, run-frontend)
├── tests/                                # Pytest unit and API integration tests
├── training/
│   ├── forecast_evaluation.py            # Shared rolling backtest & sMAPE utilities
│   ├── train_dengue_forecast.py
│   ├── train_typhoid_forecast.py
│   └── train_identification.py
├── typhoid/
│   ├── tyhpoid_forecast.ipynb
│   └── typhoid_sarima_monthly.pkl
├── auth_service.py                       # Scrypt password hashing & bearer session store
├── config.py                             # Central paths & anomaly thresholds
├── db_client.py                          # Supabase PostgreSQL client
├── ingestion_service.py                  # Batch CSV evaluation & OpenDengue/WHO sync
├── interactive_cli.py                    # Terminal menu runner
├── main.py                               # FastAPI REST server
├── Makefile                              # train-all, test, run-api, run-frontend targets
├── pipeline.py                           # Integrated 3-phase pipeline
├── pytest.ini
├── regional_service.py                   # Real city-level surveillance computation
├── requirements.txt                      # Pinned production dependencies (Python 3.11.9)
├── requirements-dev.txt                  # Dev/test dependencies (pytest, httpx)
├── scripts/
│   ├── generate_synthetic_signals.py     # Seed=42 synthetic pharmacy/school indicators
│   └── tasks.ps1                         # Windows task runner (train, test, run-api, run-frontend)
├── signals_service.py                    # Google Trends PK + synthetic signals alignment
├── seed_database.py
├── test_pipeline.py
├── test_supabase_connection.py
├── backend/Dockerfile
├── frontend/Dockerfile
├── docker-compose.yml
└── .dockerignore
```

---

## Setup & Execution

### 1. Environment & Dependencies (Python 3.11.9)
```bash
pip install -r requirements.txt
# For testing:
pip install -r requirements-dev.txt
```
Copy `.env.example` to `.env` and set `SUPABASE_SERVICE_KEY` (and optional `ENABLE_DEMO_USERS`, `ALLOWED_ORIGINS`).

### 2. Run Tests & Pipeline
```bash
pytest -v
python test_pipeline.py
```

### 3. Launch REST API & Web Dashboard
```bash
# Terminal 1: FastAPI backend (http://127.0.0.1:8000, docs at /docs)
python main.py

# Terminal 2: React + Vite frontend (http://localhost:5173/)
cd frontend
npm install
npm run dev
```

### 4. Containerized Launch (Docker Compose)
```bash
cp .env.example .env
# Edit .env with SUPABASE_SERVICE_KEY and optional SMTP / ENABLE_DEMO_USERS values
docker compose up --build
```
- FastAPI backend runs at `http://localhost:8000` (`/docs` for Swagger UI).
- React + Nginx frontend runs at `http://localhost:3000`.

**Core API Endpoints:**
- `GET  /api/v1/health` — Model readiness and Supabase connectivity.
- `GET  /api/v1/model/info` — Held-out metrics, model comparison, CV/ablation results, and forecast backtests.
- `POST /api/v1/patient/screen` — Clinical triage screening (`age`, `gender`, `fever_duration_days`, `skin_manifestation`).
- `GET  /api/v1/forecast/dengue` & `GET /api/v1/forecast/typhoid` — Monthly projections with `last_observed_date`, `data_is_stale`, and `data_freshness_warning`.
- `GET  /api/v1/surveillance/summary` — Combined dual-disease forecast summary.
- `GET  /api/v1/surveillance/regions` — City-level metrics computed from real data (`?demo=true` for simulated demo view).
- `GET  /api/v1/signals/multisource` — Aligned Google Trends Pakistan (`google_trends_pk`), synthetic pharmacy/school indicators (`source="synthetic"`), and exogenous backtest metrics.
- `POST /api/v1/alerts/test` — Trigger dry-run or SMTP outbreak alert dispatch.
- `POST /api/v1/ingest/csv` & `GET /api/v1/ingest/sample-templates` — Batch CSV evaluation and templates.
- `POST /api/v1/sync/opendengue` & `POST /api/v1/surveillance/reset` — External OpenDengue/WHO Dengue sync and baseline reset.
- `POST /api/v1/auth/login`, `/register`, `GET /auth/me`, `POST /auth/logout`, `PUT /auth/profile` — Authentication using `Authorization: Bearer <token>`.

---

## Training & Verified Benchmarks

### 1. Dengue Forecaster (`python training/train_dengue_forecast.py`)
3-fold expanding-window rolling-origin backtest on `37` months (`Datasets/Dengue_Prophet_Cleaned.csv`):
- **HW_Additive_Damped (selected):** MAE `1366.67`, RMSE `1695.99`, sMAPE `149.51%`
- **HW_Log1p_Additive:** MAE `1399.84`, RMSE `1862.12`, sMAPE `78.80%`
- **HW_Additive:** MAE `1416.68`, RMSE `1755.32`, sMAPE `144.99%`
- **HW_Multiplicative:** MAE `1426.47`, RMSE `1926.74`, sMAPE `80.16%`
- **Baseline_Trailing_Mean_6M:** MAE `2151.39`, RMSE `2727.35`, sMAPE `92.41%`
- **Baseline_Seasonal_Naive:** MAE `2922.17`, RMSE `3366.44`, sMAPE `98.98%`

### 2. Typhoid Forecaster (`python training/train_typhoid_forecast.py`)
4-fold expanding-window rolling-origin backtest on `58` monthly counts (`2,720` confirmed cases in `Datasets/Typhoid_Surveillance_Clean.csv`):
- **SARIMA(1,0,1)x(1,0,0,12):** MAE `12.59`, RMSE `15.06`, sMAPE `30.42%`
- **Baseline_Trailing_Mean_6M:** MAE `11.53`, RMSE `13.92`, sMAPE `25.34%`
- **Baseline_Seasonal_Naive:** MAE `18.42`, RMSE `21.09`, sMAPE `37.19%`

### 3. Clinical Disease Identifier (`python training/train_identification.py`)
Compares Logistic Regression, `RandomForestClassifier`, and `CalibratedClassifierCV(SVC)` using a Train/Validation/Test split (`64%/16%/20%`); threshold `0.34` is chosen on the validation split (`Dengue recall >= 0.90` maximizing F2), selecting `RandomForestClassifier` (`n_estimators=200, max_depth=6, class_weight="balanced"`).
- Held-out test metrics (scikit-learn `1.9.0`, validation-selected threshold `0.34`): **76.29% Accuracy**, **84.74% Balanced Accuracy**, **0.5552 Macro F1**, **0.9213 ROC-AUC**, **0.3080 PR-AUC**, **93.98% Dengue Recall**, **14.50% Dengue Precision**.
- Stratified 5-Fold CV (`mean ± std`): **82.52% ± 1.77% Balanced Accuracy**, **0.9059 ± 0.0102 ROC-AUC**, **92.06% ± 2.61% Dengue Recall**, **13.42% ± 1.93% Dengue Precision**.
- Baselines on the same split: Majority class (`BalAcc=0.5000`); `Fever_Duration > 7 -> Typhoid` rule (`BalAcc=0.8070`, `Dengue Rec=0.9639`, `Prec=0.1085`).
- Feature ablations: `include_labs=True` (`+ Platelet_Count, WBC`) reaches `BalAcc=0.9550` holdout (`0.9218 ± 0.0207` 5-fold CV); removing `Age` & `Gender` (`symptoms_only`) drops holdout `BalAcc` to `0.7806` (`0.8028 ± 0.0126` 5-fold CV).

---

## Limitations & Clinical Disclaimer
- **Triage-Support Prototype Only:** This system is a research/triage-support prototype and **not a certified medical diagnostic device**. Every screening output must be confirmed by a qualified clinician and laboratory testing (NS1/IgM/PCR for Dengue; blood culture for Typhoid).
- **Non-Pakistani Multi-Source Clinical Cohorts:** `Dengue_Cleaned1.csv` contains 416 hospital records (2010–2019, largely travel-associated cases from Guangdong/Southeast Asia, ~70% male), while `typhoid_clean.csv` (9,386 confirmed after filtering, ~50/50 sex) originates from a separate source. They are not local Pakistani hospital cohorts.
- **Cross-Dataset Confound & Sample Size:** Because the two classes originate from separate datasets and Dengue positives number only 416 (vs. 9,386 Typhoid), demographic features such as `Age` carry cohort-level differences (removing `Age` and `Gender` drops hold-out balanced accuracy from `84.74%` to `78.06%`, permutation importance of `Age` = `+0.1891`).
- **Low Positive Predictive Value under Class Imbalance:** With a 22.6:1 class imbalance (`416` Dengue vs `9,386` Typhoid), prioritizing `>= 90%` Dengue screening recall yields `14.50%` Dengue precision (`460` false positives on `1,878` Typhoid test cases).
- **Limited Historical Horizon & Staleness:** Dengue has `37` monthly observations (~3.1 cycles, weak seasonal estimate), and Typhoid surveillance ends `2025-07-01`; the API and frontend display freshness warnings when data age exceeds 3 months.
