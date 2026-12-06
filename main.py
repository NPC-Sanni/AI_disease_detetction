"""
FastAPI Server: AI-Based Infectious Disease Detection & Monitoring System
NUML Final Year Project (FYP)

Exposes RESTful endpoints for:
  - Phase 1: Time-Series Forecasting (Dengue Holt-Winters, Typhoid SARIMA)
  - Phase 2: Outbreak Anomaly & Risk Detection (Z-Score Thresholds)
  - Phase 3: Clinical Patient Disease Identification (Random Forest Classifier)
  - Cloud Database: Supabase Integration (Patient Logs, Surveillance Records, Alerts)
"""

import os
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any, Literal
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Query, Path as UrlPath, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure project root is in sys.path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from pipeline import InfectiousDiseaseSystem
import db_client
import auth_service
import ingestion_service
import regional_service
import signals_service
from alerts.notifier import default_notifier


# Global system instance singleton
_disease_system: Optional[InfectiousDiseaseSystem] = None


def get_system() -> InfectiousDiseaseSystem:
    """Returns the cached InfectiousDiseaseSystem instance, initializing if needed."""
    global _disease_system
    if _disease_system is None:
        print("Initializing InfectiousDiseaseSystem models...")
        _disease_system = InfectiousDiseaseSystem()
    return _disease_system


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes and caches models in memory on server startup."""
    print("Pre-loading ML models into memory for FastAPI...")
    get_system()
    print("Models pre-loaded successfully. FastAPI ready for requests.")
    yield
    print("Shutting down API server...")


app = FastAPI(
    title="Syndromic Event Early Warning System API",
    description="""
### NUML Final Year Project (FYP)
**Syndromic Event Early Warning System**

This REST API serves three analytical phases:
1. **Time-Series Forecasting**: Dengue (Holt-Winters) and Typhoid (SARIMA) monthly projections.
2. **Outbreak Risk & Anomaly Detection**: Statistical Z-score evaluation against historical baselines.
3. **Clinical Patient Screening**: Multi-feature Random Forest disease classifier (Dengue vs. Typhoid) with probability scoring.
4. **Cloud Database (Supabase)**: Persistent storage for patient screening logs, forecast trends, and outbreak alert alarms.
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS restricted to configured frontend origins
_raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class PatientScreenRequest(BaseModel):
    patient_code: Optional[str] = Field("P-101", description="Unique patient identifier or hospital code")
    age: int = Field(..., ge=0, le=120, description="Patient age in years", examples=[28])
    gender: Literal["Male", "Female", "Other"] = Field(..., description="Patient biological sex", examples=["Male"])
    fever_duration_days: int = Field(..., ge=1, le=120, description="Duration of fever in days", examples=[4])
    skin_manifestation: bool = Field(..., description="Presence of skin rash or petechiae (True/False)", examples=[True])
    center_id: Optional[str] = Field(None, description="Optional UUID of healthcare center")
    save_to_db: bool = Field(True, description="Whether to automatically log this consultation to Supabase")


class PatientScreenResponse(BaseModel):
    patient_code: str
    predicted_disease: str
    confidence_score: float
    confidence_percentage: str
    decision_threshold: float
    probabilities: Dict[str, float]
    community_context: Dict[str, Any]
    db_logged: bool
    details: str
    disclaimer: str = Field(
        ...,
        description="Clinical triage-support prototype disclaimer; not a diagnostic device."
    )


class MonthlyForecastItem(BaseModel):
    Date: str
    Disease: str
    Predicted_Cases: int
    Baseline_Mean: float
    Baseline_Std: float
    Z_Score: float
    Risk_Level: str
    Is_Anomaly: bool


class ForecastResponse(BaseModel):
    disease: str
    forecast_months: int
    last_observed_date: str
    data_is_stale: bool
    data_freshness_warning: Optional[str] = None
    baseline_statistics: Dict[str, Any]
    forecast_schedule: List[MonthlyForecastItem]
    active_alerts: List[MonthlyForecastItem]
    synced_to_db: bool


class SystemHealthResponse(BaseModel):
    status: str
    dengue_model: str
    typhoid_model: str
    identification_model: str
    identification_metrics: Dict[str, Any] = {}
    supabase_database: str
    message: str


class LoginRequest(BaseModel):
    email_or_username: str = Field(..., description="Institutional email or staff username", examples=["ayesha.khan@numl.edu.pk"])
    password: str = Field(..., min_length=1, description="Account password", examples=["epi2026!"])
    remember_me: bool = Field(True, description="Keep user session active across restarts")


class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, description="Staff full legal or clinical name", examples=["Dr. Zainab Tariq"])
    email: str = Field(..., description="Institutional email address", examples=["zainab.tariq@numl.edu.pk"])
    password: str = Field(..., min_length=6, description="Secure account password")
    role: Optional[str] = Field("Public Health Officer", description="Assigned clinical or surveillance role")
    institution: Optional[str] = Field("NUML Health Surveillance Hub", description="Affiliated healthcare institution")


class ProfileUpdateRequest(BaseModel):
    name: Optional[str] = Field(None, min_length=2, description="Updated full professional name")
    role: Optional[str] = Field(None, description="Updated clinical/surveillance role")
    institution: Optional[str] = Field(None, description="Updated affiliated healthcare center")
    phone: Optional[str] = Field(None, description="Contact phone or terminal extension")
    department: Optional[str] = Field(None, description="Clinical or surveillance division")
    password: Optional[str] = Field(None, min_length=6, description="Optional new security password")


class AuthResponse(BaseModel):
    success: bool
    token: str
    user: Dict[str, Any]
    message: str


class CsvIngestRequest(BaseModel):
    filename: str = Field("hospital_upload.csv", description="Uploaded CSV filename")
    csv_content: str = Field(..., min_length=5, description="Raw CSV text content")
    mode: Literal["auto", "clinical", "single_ts", "dual_ts"] = Field(
        "auto",
        description="Ingestion mode (auto-detects clinical patient records vs. time-series surveillance counts)"
    )
    disease_hint: Literal["Auto", "Dengue", "Typhoid"] = Field(
        "Auto",
        description="Target disease when uploading a single-disease time-series CSV"
    )
    horizon: int = Field(6, ge=1, le=24, description="Forecast horizon in months")
    apply_to_dashboard: bool = Field(
        True,
        description="Whether to update active in-memory forecasters for the dashboard"
    )


class OpenDengueSyncRequest(BaseModel):
    horizon: int = Field(6, ge=1, le=24, description="Forecast horizon in months")
    apply_to_dashboard: bool = Field(True, description="Update active Dengue forecaster with synced data")
    merge_with_local: bool = Field(
        False,
        description="Combine OpenDengue Pakistan records with local baseline series"
    )


class TestAlertRequest(BaseModel):
    disease: Literal["Dengue", "Typhoid"] = "Dengue"
    month: str = "2026-12-01"
    risk_level: Literal["Alert", "Critical"] = "Alert"
    z_score: float = 2.45
    region: str = "National Surveillance"
    message: str = "Test outbreak alert triggered via API."
    dry_run: Optional[bool] = None



# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["System Information"])
def root_info():
    """System overview and quick access links."""
    return {
        "project": "Syndromic Event Early Warning System",
        "institution": "National University of Modern Languages (NUML)",
        "status": "Online",
        "documentation": "/docs",
        "redoc": "/redoc",
        "endpoints": {
            "health": "/api/v1/health",
            "model_info": "/api/v1/model/info",
            "auth_login": "/api/v1/auth/login (POST)",
            "auth_register": "/api/v1/auth/register (POST)",
            "auth_me": "/api/v1/auth/me (GET)",
            "patient_screening": "/api/v1/patient/screen (POST)",
            "csv_ingest": "/api/v1/ingest/csv (POST)",
            "csv_sample_templates": "/api/v1/ingest/sample-templates (GET)",
            "opendengue_who_sync": "/api/v1/sync/opendengue (POST)",
            "dengue_forecast": "/api/v1/forecast/dengue (GET)",
            "typhoid_forecast": "/api/v1/forecast/typhoid (GET)",
            "surveillance_summary": "/api/v1/surveillance/summary (GET)",
            "surveillance_reset": "/api/v1/surveillance/reset (POST)",
            "surveillance_regions": "/api/v1/surveillance/regions (GET)",
            "recent_alerts": "/api/v1/alerts (GET)",
            "recent_patients": "/api/v1/patients/recent (GET)"
        }
    }


# ---------------------------------------------------------------------------
# Authentication Routes
# ---------------------------------------------------------------------------

@app.post("/api/v1/auth/login", response_model=AuthResponse, tags=["Authentication & Access Control"])
def login(payload: LoginRequest):
    """
    ### Clinical Personnel Authentication
    Authenticates healthcare practitioners and surveillance researchers.
    Provides session bearer token and full user profile.
    """
    user_profile = auth_service.authenticate_user(
        email_or_user=payload.email_or_username,
        password=payload.password
    )
    if not user_profile:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid institutional credentials. Please check your email and password."
        )

    token = auth_service.create_session(user_profile, remember_me=payload.remember_me)
    return {
        "success": True,
        "token": token,
        "user": user_profile,
        "message": f"Welcome back, {user_profile.get('name', 'User')}."
    }


@app.post("/api/v1/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED, tags=["Authentication & Access Control"])
def register(payload: RegisterRequest):
    """
    ### Clinical Staff Provisioning
    Registers new clinical or epidemiological personnel into the surveillance network.
    """
    try:
        user_profile = auth_service.register_user(
            full_name=payload.full_name,
            email=payload.email,
            password=payload.password,
            role=payload.role or "Public Health Officer",
            institution=payload.institution or "NUML Surveillance Hub"
        )
        token = auth_service.create_session(user_profile, remember_me=True)
        return {
            "success": True,
            "token": token,
            "user": user_profile,
            "message": f"Personnel account successfully registered for {user_profile.get('name')}."
        }
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as ex:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Registration failed: {str(ex)}")


def _extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return None


@app.get("/api/v1/auth/me", tags=["Authentication & Access Control"])
def get_current_user(authorization: Optional[str] = Header(None, description="Authorization: Bearer <token>")):
    """
    ### Verify Active Session
    Validates Bearer token from the Authorization header and returns current personnel profile.
    """
    token = _extract_bearer_token(authorization)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing Bearer authentication token.")

    user_profile = auth_service.verify_session(token)
    if not user_profile:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session expired or invalid.")

    return {"authenticated": True, "user": user_profile}


@app.post("/api/v1/auth/logout", tags=["Authentication & Access Control"])
def logout(authorization: Optional[str] = Header(None, description="Authorization: Bearer <token>")):
    """
    ### Terminal Logout
    Invalidates current active personnel session via Authorization Bearer header.
    """
    token = _extract_bearer_token(authorization)
    if token:
        auth_service.invalidate_session(token)
    return {"success": True, "message": "Successfully logged out from terminal session."}


@app.put("/api/v1/auth/profile", tags=["Authentication & Access Control"])
def update_profile(
    payload: ProfileUpdateRequest,
    authorization: Optional[str] = Header(None, description="Authorization: Bearer <token>")
):
    """
    ### Update Clinical Personnel Profile
    Modifies display name, medical role, affiliated health center, department, phone, or password
    for the authenticated Bearer session user.
    """
    token = _extract_bearer_token(authorization)
    sess_user = auth_service.verify_session(token) if token else None
    if not sess_user or not sess_user.get("email"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Valid Bearer authentication token required.")

    try:
        updated_user = auth_service.update_user_profile(
            user_id_or_email=sess_user["email"],
            name=payload.name,
            role=payload.role,
            institution=payload.institution,
            phone=payload.phone,
            department=payload.department,
            new_password=payload.password
        )
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(ve))

    return {
        "success": True,
        "user": updated_user,
        "message": f"Profile updated successfully for {updated_user.get('name')}."
    }




@app.get("/api/v1/health", response_model=SystemHealthResponse, tags=["System Information"])
def health_check():
    """Verifies operational status of all ML models and Supabase cloud connectivity."""
    disease_system = get_system()
    db_status = "UNKNOWN"
    try:
        client = db_client.get_supabase_client()
        client.table("patient_intakes").select("count", count="exact").limit(0).execute()
        db_status = "ONLINE (Authenticated)"
    except Exception as e:
        db_status = f"OFFLINE ({e})"

    id_model_name = getattr(disease_system.identifier, "model_type", "RandomForestClassifier")
    return {
        "status": "healthy" if "ONLINE" in db_status else "degraded",
        "dengue_model": "Online (Holt-Winters Exponential Smoothing)",
        "typhoid_model": "Online (SARIMA Multi-seasonal)",
        "identification_model": f"Online ({id_model_name})",
        "identification_metrics": getattr(disease_system.identifier, "metrics", {}),
        "supabase_database": db_status,
        "message": "All diagnostic and surveillance models ready for inference."
    }


@app.get("/api/v1/model/info", tags=["System Information"])
def get_model_info():
    """Returns truthful model metadata, scikit-learn version, held-out metrics, and model comparisons."""
    disease_system = get_system()
    identifier = disease_system.identifier
    eval_report = {}
    report_path = disease_system.dengue_forecaster.model_path.parent / "evaluation_report.json"
    if report_path.exists():
        try:
            import json
            eval_report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            eval_report = {}

    return {
        "identification": {
            "model_type": getattr(identifier, "model_type", "RandomForestClassifier"),
            "sklearn_version": getattr(identifier, "sklearn_version", None),
            "features": getattr(identifier, "feature_names", []),
            "classes": getattr(identifier, "classes", []),
            "optimal_threshold": getattr(identifier, "optimal_threshold", 0.5),
            "held_out_metrics": getattr(identifier, "metrics", {}),
            "model_comparison": getattr(identifier, "model_comparison", {}),
            "ablations_and_cv": getattr(identifier, "ablations_and_cv", {}),
        },
        "forecasting": {
            "dengue_model": "Holt-Winters Exponential Smoothing",
            "dengue_source": getattr(disease_system.dengue_forecaster, "data_source", "baseline_csv"),
            "typhoid_model": "SARIMA(1,0,1)x(1,0,0,12)",
            "typhoid_source": getattr(disease_system.typhoid_forecaster, "data_source", "baseline_csv"),
            "evaluation_report": eval_report,
        },
    }


@app.post("/api/v1/patient/screen", response_model=PatientScreenResponse, status_code=status.HTTP_200_OK, tags=["Clinical Diagnostic Screening"])
def screen_patient(payload: PatientScreenRequest):
    """
    ### Clinical Diagnostic Screening (Phase 3 + Phase 2)
    Evaluates patient demographics and clinical symptoms (`age`, `gender`, `fever_duration_days`, `skin_manifestation`).
    
    * **Output**: Disease prediction (*Dengue* or *Typhoid*), probability score, decision threshold, and community outbreak context.
    * **Limitations / Disclaimer**: Triage-support prototype only — NOT a standalone diagnostic device. Training data are non-Pakistani multi-source cohorts (`Dengue_Cleaned1.csv`: 416 cases; `typhoid_clean.csv`: 9,386 confirmed cases). Confirm all cases with laboratory testing.
    * **Database**: Automatically logs intake record to Supabase `patient_intakes` when `save_to_db=true`.
    """
    disease_system = get_system()

    try:
        # Run inference via Unified Pipeline
        screen_result = disease_system.screen_patient(
            age=payload.age,
            gender=payload.gender,
            fever_duration=payload.fever_duration_days,
            skin_manifestation=payload.skin_manifestation,
            patient_code=payload.patient_code,
            save_to_db=False  # Handled below for explicit control
        )

        diag = screen_result["clinical_diagnosis"]
        ctx = screen_result["community_surveillance_context"]
        db_logged = False

        if payload.save_to_db:
            try:
                db_client.log_patient_intake(
                    patient_code=payload.patient_code,
                    age=payload.age,
                    gender=payload.gender,
                    fever_duration=payload.fever_duration_days,
                    skin_manifestation=payload.skin_manifestation,
                    predicted_disease=diag["predicted_disease"],
                    confidence=diag["confidence"],
                    center_id=payload.center_id
                )
                db_logged = True
            except Exception as e:
                print(f"Warning: Failed to save to Supabase: {e}")

        summary = (
            f"Diagnosed {diag['predicted_disease']} with {diag['confidence'] * 100:.1f}% confidence. "
            f"Community {ctx['disease']} surveillance status is currently '{ctx['current_outbreak_risk']}' "
            f"(Z={ctx['current_z_score']})."
        )

        return {
            "patient_code": payload.patient_code,
            "predicted_disease": diag["predicted_disease"],
            "confidence_score": round(float(diag["confidence"]), 4),
            "confidence_percentage": f"{diag['confidence'] * 100:.1f}%",
            "decision_threshold": float(diag.get("decision_threshold", 0.5)),
            "probabilities": diag["probabilities"],
            "community_context": ctx,
            "db_logged": db_logged,
            "details": summary,
            "disclaimer": (
                "Triage-support prototype only, not a diagnostic device. "
                "Trained on non-Pakistani multi-source datasets (416 Dengue positives vs 9,386 Typhoid cases); "
                "confirm with clinical evaluation and laboratory diagnostics."
            ),
        }

    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Diagnostic screening failed: {str(ex)}")


@app.get("/api/v1/forecast/dengue", response_model=ForecastResponse, tags=["Surveillance & Forecasting"])
def forecast_dengue(
    months: int = Query(6, ge=1, le=24, description="Forecast horizon in months"),
    save_to_db: bool = Query(False, description="Persist generated forecast & alerts to Supabase")
):
    """
    ### Dengue Time-Series Forecast (Holt-Winters)
    Generates monthly case projections, computes statistical Z-scores against historical baseline,
    and categorizes alert levels (*Normal*, *Alert*, *Critical Outbreak*).
    """
    disease_system = get_system()

    try:
        stats = disease_system.dengue_forecaster.get_historical_stats()
        raw_df = disease_system.dengue_forecaster.forecast(steps=months)
        risk_df = disease_system.risk_detector.assess_forecast(raw_df, stats)

        schedule = risk_df.to_dict(orient="records")
        for item in schedule:
            item["Date"] = str(item["Date"])[:10]

        alerts = [item for item in schedule if item.get("Is_Anomaly", False)]

        if save_to_db:
            for row in schedule:
                db_client.log_forecast_record(
                    disease="Dengue",
                    forecast_month=row["Date"],
                    predicted_cases=row["Predicted_Cases"],
                    z_score=row["Z_Score"],
                    risk_level=row["Risk_Level"],
                    baseline_mean=row["Baseline_Mean"],
                    baseline_std=row["Baseline_Std"],
                    model_name="Holt-Winters"
                )
            for alert in alerts:
                db_client.create_outbreak_alert(
                    disease="Dengue",
                    region="National Surveillance",
                    risk_level=alert["Risk_Level"],
                    z_score=alert["Z_Score"],
                    message=f"Dengue outbreak alert for {alert['Date']}: {alert['Predicted_Cases']} projected cases (Z={alert['Z_Score']:.2f})."
                )

        return {
            "disease": "Dengue",
            "forecast_months": months,
            "last_observed_date": stats.get("last_observed_date", stats.get("last_date", "")),
            "data_is_stale": bool(stats.get("data_is_stale", False)),
            "data_freshness_warning": stats.get("data_freshness_warning"),
            "baseline_statistics": stats,
            "forecast_schedule": schedule,
            "active_alerts": alerts,
            "synced_to_db": save_to_db
        }

    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Dengue forecast failed: {str(ex)}")


@app.get("/api/v1/forecast/typhoid", response_model=ForecastResponse, tags=["Surveillance & Forecasting"])
def forecast_typhoid(
    months: int = Query(6, ge=1, le=24, description="Forecast horizon in months"),
    save_to_db: bool = Query(False, description="Persist generated forecast & alerts to Supabase")
):
    """
    ### Typhoid Time-Series Forecast (SARIMA)
    Generates monthly case projections, computes statistical Z-scores against historical baseline,
    and categorizes alert levels (*Normal*, *Alert*, *Critical Outbreak*).
    """
    disease_system = get_system()

    try:
        stats = disease_system.typhoid_forecaster.get_historical_stats()
        raw_df = disease_system.typhoid_forecaster.forecast(steps=months)
        risk_df = disease_system.risk_detector.assess_forecast(raw_df, stats)

        schedule = risk_df.to_dict(orient="records")
        for item in schedule:
            item["Date"] = str(item["Date"])[:10]

        alerts = [item for item in schedule if item.get("Is_Anomaly", False)]

        if save_to_db:
            for row in schedule:
                db_client.log_forecast_record(
                    disease="Typhoid",
                    forecast_month=row["Date"],
                    predicted_cases=row["Predicted_Cases"],
                    z_score=row["Z_Score"],
                    risk_level=row["Risk_Level"],
                    baseline_mean=row["Baseline_Mean"],
                    baseline_std=row["Baseline_Std"],
                    model_name="SARIMA"
                )
            for alert in alerts:
                db_client.create_outbreak_alert(
                    disease="Typhoid",
                    region="National Surveillance",
                    risk_level=alert["Risk_Level"],
                    z_score=alert["Z_Score"],
                    message=f"Typhoid outbreak alert for {alert['Date']}: {alert['Predicted_Cases']} projected cases (Z={alert['Z_Score']:.2f})."
                )

        return {
            "disease": "Typhoid",
            "forecast_months": months,
            "last_observed_date": stats.get("last_observed_date", stats.get("last_date", "")),
            "data_is_stale": bool(stats.get("data_is_stale", False)),
            "data_freshness_warning": stats.get("data_freshness_warning"),
            "baseline_statistics": stats,
            "forecast_schedule": schedule,
            "active_alerts": alerts,
            "synced_to_db": save_to_db
        }

    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Typhoid forecast failed: {str(ex)}")


@app.get("/api/v1/surveillance/summary", tags=["Surveillance & Forecasting"])
def surveillance_summary(
    months: int = Query(6, ge=1, le=12, description="Forecast horizon in months"),
    save_to_db: bool = Query(False, description="Persist all results to Supabase")
):
    """
    ### Comprehensive Surveillance Scan
    Returns dual-disease projections, baseline statistics, and unified outbreak anomaly warnings.
    """
    disease_system = get_system()

    try:
        summary = disease_system.get_surveillance_forecast(months=months, save_to_db=save_to_db)
        # Format dates nicely
        for d in summary["dengue_forecast"]:
            d["Date"] = str(d["Date"])[:10]
        for t in summary["typhoid_forecast"]:
            t["Date"] = str(t["Date"])[:10]
        for a in summary["alerts"]:
            a["Date"] = str(a["Date"])[:10]

        d_base = summary["baselines"].get("Dengue", {})
        t_base = summary["baselines"].get("Typhoid", {})
        freshness = {
            "Dengue": {
                "last_observed_date": d_base.get("last_observed_date"),
                "data_is_stale": bool(d_base.get("data_is_stale", False)),
                "data_freshness_warning": d_base.get("data_freshness_warning"),
            },
            "Typhoid": {
                "last_observed_date": t_base.get("last_observed_date"),
                "data_is_stale": bool(t_base.get("data_is_stale", False)),
                "data_freshness_warning": t_base.get("data_freshness_warning"),
            },
        }
        return {
            "forecast_months": months,
            "baselines": summary["baselines"],
            "data_freshness": freshness,
            "dengue": summary["dengue_forecast"],
            "typhoid": summary["typhoid_forecast"],
            "active_outbreak_alerts": summary["alerts"],
            "synced_to_db": save_to_db
        }
    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Surveillance summary failed: {str(ex)}")


@app.get("/api/v1/surveillance/regions", tags=["Surveillance & Forecasting"])
def get_surveillance_regions(
    disease: Optional[str] = Query(None, description="Optional filter by disease (Dengue, Typhoid)"),
    risk_level: Optional[str] = Query(None, description="Optional filter by risk level (Critical, Alert, Normal, No data)"),
    province: Optional[str] = Query(None, description="Optional filter by province (Punjab, Sindh, Federal, etc.)"),
    demo: bool = Query(False, description="Enable simulated presentation demo dataset (sets is_simulated=true)")
):
    """
    ### Geospatial Outbreak & Surveillance Regions
    Computes city-level epidemiological statistics from real surveillance datasets (`Typhoid_Surveillance_Clean.csv`)
    using `RiskDetector`. Cities without regional datasets explicitly return `risk_level='No data'`, `has_data=false`.
    Pass `?demo=true` for an explicitly marked simulated presentation view (`is_simulated=true`).
    """
    try:
        return regional_service.get_regions_payload(
            disease=disease,
            risk_level=risk_level,
            province=province,
            demo=demo,
        )
    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Failed to compile surveillance regions: {str(ex)}")


@app.post("/api/v1/ingest/csv", tags=["Data Ingestion & External Sync"])
def ingest_csv_data(payload: CsvIngestRequest):
    """
    ### Batch Hospital CSV Ingestion (Phase 1, 2 & 3)
    Evaluates an uploaded hospital CSV file automatically:
    - **Clinical Patient CSV**: Runs Phase 3 Random Forest identification (`predict_batch`) for every patient row,
      and if dates are included (>= 3 months), aggregates monthly cases for forecasting & Z-score alerts.
    - **Surveillance Time-Series CSV**: Refits Holt-Winters / SARIMA on the uploaded monthly series,
      computes Z-score historical anomalies, and produces updated multi-month outbreak forecasts.
    """
    disease_system = get_system()
    try:
        return ingestion_service.ingest_csv_payload(
            system=disease_system,
            csv_content=payload.csv_content,
            filename=payload.filename,
            mode=payload.mode,
            disease_hint=payload.disease_hint,
            horizon=payload.horizon,
            apply_to_dashboard=payload.apply_to_dashboard,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"CSV ingestion failed: {str(ex)}")


@app.get("/api/v1/ingest/sample-templates", tags=["Data Ingestion & External Sync"])
def get_csv_sample_templates():
    """Returns ready-to-use sample CSV templates for clinical batch screening and surveillance forecasting."""
    clinical_sample = (
        "Patient_Code,Date,Age,Gender,Fever_Duration,Skin_Manifestation,Platelet_Count,WBC\n"
        "HOSP-001,2026-07-04,26,Male,4,yes,85000,3200\n"
        "HOSP-002,2026-07-11,42,Female,14,no,210000,7800\n"
        "HOSP-003,2026-08-03,19,Male,3,yes,92000,3500\n"
        "HOSP-004,2026-08-18,35,Female,12,no,195000,8200\n"
        "HOSP-005,2026-09-02,29,Male,5,yes,78000,2900\n"
        "HOSP-006,2026-09-19,51,Female,16,no,220000,7400\n"
    )
    surveillance_sample = (
        "ds,Dengue,Typhoid\n"
        "2024-07-01,2904,412\n"
        "2024-08-01,5710,489\n"
        "2024-09-01,9671,520\n"
        "2024-10-01,15047,610\n"
        "2024-11-01,7661,545\n"
        "2024-12-01,4929,398\n"
        "2025-01-01,3743,355\n"
        "2025-02-01,2496,312\n"
        "2025-03-01,615,340\n"
        "2025-04-01,431,375\n"
        "2025-05-01,499,410\n"
        "2025-06-01,598,448\n"
        "2025-07-01,1029,490\n"
        "2025-08-01,1015,512\n"
        "2025-09-01,3275,580\n"
        "2025-10-01,7780,640\n"
        "2025-11-01,5115,530\n"
        "2025-12-01,884,405\n"
        "2026-01-01,1218,360\n"
        "2026-02-01,304,310\n"
        "2026-03-01,283,335\n"
        "2026-04-01,1618,390\n"
        "2026-05-01,1949,425\n"
        "2026-06-01,1171,460\n"
    )
    return {
        "clinical_template": {"filename": "sample_clinical_patients.csv", "content": clinical_sample},
        "surveillance_template": {"filename": "sample_monthly_surveillance.csv", "content": surveillance_sample},
    }


@app.post("/api/v1/sync/opendengue", tags=["Data Ingestion & External Sync"])
def sync_opendengue_who(payload: OpenDengueSyncRequest):
    """
    ### OpenDengue & WHO Global Dengue Observatory Live Sync
    Fetches standardized Pakistan national/monthly Dengue surveillance data from OpenDengue
    (Figshare v2 repository) alongside the latest WHO Global Dengue Observatory report date,
    refits Phase 1 forecasting, and evaluates Phase 2 Z-score outbreak anomalies.
    """
    disease_system = get_system()
    try:
        return ingestion_service.sync_opendengue_pakistan(
            system=disease_system,
            horizon=payload.horizon,
            apply_to_dashboard=payload.apply_to_dashboard,
            merge_with_local=payload.merge_with_local,
        )
    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"OpenDengue/WHO sync failed: {str(ex)}")


@app.post("/api/v1/surveillance/reset", tags=["Data Ingestion & External Sync"])
def reset_surveillance_models():
    """Restores Dengue and Typhoid forecasters to their original pre-trained baseline models."""
    disease_system = get_system()
    disease_system.dengue_forecaster.reset_runtime_state()
    disease_system.typhoid_forecaster.reset_runtime_state()
    return {
        "success": True,
        "message": "Forecasters restored to baseline datasets and pre-trained models."
    }


@app.get("/api/v1/signals/multisource", tags=["Surveillance & Forecasting"])
def get_multisource_signals(
    refresh_trends: bool = Query(False, description="Force refresh of live Google Trends (geo=PK) via pytrends")
):
    """Returns aligned Google Trends Pakistan (real external signal) and synthetic pharmacy/school absenteeism signals."""
    try:
        return signals_service.get_multisource_signals(refresh_trends=refresh_trends)
    except Exception as ex:
        raise HTTPException(status_code=500, detail=f"Failed to load multi-source signals: {str(ex)}")


@app.post("/api/v1/alerts/test", tags=["Cloud Database Integration"])
def trigger_test_alert(payload: TestAlertRequest):
    """Triggers a test Alert/Critical email notification (or dry-run log when SMTP is unconfigured)."""
    result = default_notifier.send_alert(
        disease=payload.disease,
        month=payload.month,
        risk_level=payload.risk_level,
        z_score=payload.z_score,
        region=payload.region,
        message=payload.message,
        force=True,
        dry_run=payload.dry_run,
        persist_db=True,
    )
    return {"success": True, "notification": result}


@app.get("/api/v1/alerts", tags=["Cloud Database Integration"])
def get_recent_alerts(limit: int = Query(10, ge=1, le=50, description="Number of recent alerts to retrieve")):
    """Retrieves live outbreak alerts from Supabase, falling back to local alert logs when offline."""
    try:
        alerts = db_client.get_recent_alerts(limit=limit)
        return {"count": len(alerts), "alerts": alerts, "db_offline": False}
    except Exception as ex:
        fallback_alerts = []
        log_file = default_notifier.log_path
        if log_file.exists():
            import json
            lines = [ln for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for ln in reversed(lines[-limit:]):
                try:
                    entry = json.loads(ln)
                    fallback_alerts.append({
                        "disease": entry.get("disease"),
                        "region": entry.get("region"),
                        "risk_level": entry.get("risk_level"),
                        "z_score": entry.get("z_score"),
                        "alert_message": entry.get("message"),
                        "created_at": entry.get("timestamp_utc"),
                        "forecast_month": entry.get("month"),
                    })
                except Exception:
                    continue
        return {
            "count": len(fallback_alerts),
            "alerts": fallback_alerts,
            "db_offline": True,
            "warning": f"Supabase unavailable ({type(ex).__name__}); verify SUPABASE_SERVICE_KEY in .env.",
        }


@app.get("/api/v1/patients/recent", tags=["Cloud Database Integration"])
def get_recent_patient_intakes(limit: int = Query(10, ge=1, le=50, description="Number of recent intakes to retrieve")):
    """Retrieves recent clinical patient consultations from Supabase, returning an empty list when offline."""
    try:
        client = db_client.get_supabase_client()
        res = (
            client.table("patient_intakes")
            .select("*")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return {"count": len(res.data), "patients": res.data, "db_offline": False}
    except Exception as ex:
        return {
            "count": 0,
            "patients": [],
            "db_offline": True,
            "warning": f"Supabase unavailable ({type(ex).__name__}); verify SUPABASE_SERVICE_KEY in .env.",
        }


if __name__ == "__main__":
    import uvicorn
    print("Launching FastAPI server on http://127.0.0.1:8000...")
    print("Interactive Swagger UI: http://127.0.0.1:8000/docs")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
