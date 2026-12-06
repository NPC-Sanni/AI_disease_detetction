import os
from pathlib import Path

# Base project directory
BASE_DIR = Path(__file__).resolve().parent

# Data directory
DATA_DIR = BASE_DIR / "Datasets"

# Datasets
DENGUE_TS_DATA = DATA_DIR / "Dengue_Prophet_Cleaned.csv"
TYPHOID_SURVEILLANCE_DATA = DATA_DIR / "Typhoid_Surveillance_Clean.csv"
DENGUE_CLINICAL_DATA = DATA_DIR / "Dengue_Cleaned1.csv"
TYPHOID_CLINICAL_DATA = DATA_DIR / "typhoid_clean.csv"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
GOOGLE_TRENDS_CACHE = EXTERNAL_DATA_DIR / "google_trends_pk.csv"
SYNTHETIC_SIGNALS_DATA = SYNTHETIC_DATA_DIR / "synthetic_signals.csv"

# Saved models directory
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
SAVED_MODELS_DIR.mkdir(exist_ok=True)

# Model file paths
DENGUE_FORECAST_MODEL = SAVED_MODELS_DIR / "dengue_holt_winters_monthly.pkl"
TYPHOID_FORECAST_MODEL = SAVED_MODELS_DIR / "typhoid_sarima_monthly.pkl"
IDENTIFICATION_MODEL = SAVED_MODELS_DIR / "disease_identification_rf.pkl"
LEGACY_IDENTIFICATION_MODEL = SAVED_MODELS_DIR / "disease_identification_svm.pkl"

# Anomaly detection thresholds (Classical Z-score, Iglewicz-Hoaglin Modified Z-score, Residual & Isolation Forest)
Z_ALERT_THRESHOLD = 2.0
Z_CRITICAL_THRESHOLD = 3.0
MODIFIED_Z_ALERT_THRESHOLD = 2.0
MODIFIED_Z_CRITICAL_THRESHOLD = 3.5
RESIDUAL_Z_ALERT_THRESHOLD = 2.0
ISOLATION_FOREST_CONTAMINATION = 0.10
