"""
Regional Surveillance Computation Service
Computes real city-level epidemiological statistics from Typhoid_Surveillance_Clean.csv
using RiskDetector. Cities without regional data return explicit 'No data' records.
An isolated simulated presentation mode (?demo=true) tags every record is_simulated=True.
"""

from typing import Any, Dict, List, Optional
import pandas as pd

import config
from anomaly.risk_detector import RiskDetector

# Geographic registry of monitored Pakistani cities (coordinates + province metadata only)
PAKISTAN_CITY_REGISTRY = [
    {"id": "reg-isb", "name": "Islamabad", "province": "Federal", "latitude": 33.6844, "longitude": 73.0479},
    {"id": "reg-khi", "name": "Karachi", "province": "Sindh", "latitude": 24.8607, "longitude": 67.0011},
    {"id": "reg-hyd", "name": "Hyderabad", "province": "Sindh", "latitude": 25.3960, "longitude": 68.3578},
    {"id": "reg-lhr", "name": "Lahore", "province": "Punjab", "latitude": 31.5204, "longitude": 74.3587},
    {"id": "reg-rwp", "name": "Rawalpindi", "province": "Punjab", "latitude": 33.5973, "longitude": 73.0479},
    {"id": "reg-fsd", "name": "Faisalabad", "province": "Punjab", "latitude": 31.4504, "longitude": 73.1350},
    {"id": "reg-mul", "name": "Multan", "province": "Punjab", "latitude": 30.1575, "longitude": 71.5249},
    {"id": "reg-gjw", "name": "Gujranwala", "province": "Punjab", "latitude": 32.1877, "longitude": 74.1945},
    {"id": "reg-skt", "name": "Sialkot", "province": "Punjab", "latitude": 32.4945, "longitude": 74.5229},
    {"id": "reg-bwp", "name": "Bahawalpur", "province": "Punjab", "latitude": 29.3544, "longitude": 71.6911},
    {"id": "reg-lrk", "name": "Larkana", "province": "Sindh", "latitude": 27.5590, "longitude": 68.2120},
    {"id": "reg-skr", "name": "Sukkur", "province": "Sindh", "latitude": 27.7052, "longitude": 68.8574},
    {"id": "reg-psh", "name": "Peshawar", "province": "Khyber Pakhtunkhwa", "latitude": 34.0151, "longitude": 71.5249},
    {"id": "reg-swt", "name": "Swat", "province": "Khyber Pakhtunkhwa", "latitude": 34.7717, "longitude": 72.3602},
    {"id": "reg-abt", "name": "Abbottabad", "province": "Khyber Pakhtunkhwa", "latitude": 34.1688, "longitude": 73.2215},
    {"id": "reg-mdn", "name": "Mardan", "province": "Khyber Pakhtunkhwa", "latitude": 34.1989, "longitude": 72.0404},
    {"id": "reg-que", "name": "Quetta", "province": "Balochistan", "latitude": 30.1798, "longitude": 66.9750},
    {"id": "reg-gwd", "name": "Gwadar", "province": "Balochistan", "latitude": 25.1264, "longitude": 62.3225},
    {"id": "reg-mzf", "name": "Muzaffarabad", "province": "Azad Jammu & Kashmir", "latitude": 34.3597, "longitude": 73.4711},
    {"id": "reg-glt", "name": "Gilgit", "province": "Gilgit-Baltistan", "latitude": 35.9221, "longitude": 74.3087},
]

_REAL_CITY_CACHE: Optional[Dict[str, Dict[str, Any]]] = None


def _compute_real_typhoid_cities() -> Dict[str, Dict[str, Any]]:
    global _REAL_CITY_CACHE
    if _REAL_CITY_CACHE is not None:
        return _REAL_CITY_CACHE

    df = pd.read_csv(config.TYPHOID_SURVEILLANCE_DATA)
    df["Screening_Date"] = pd.to_datetime(df["Screening_Date"], errors="coerce")
    df = df.dropna(subset=["Screening_Date"])
    rd = RiskDetector()

    computed: Dict[str, Dict[str, Any]] = {}
    for city_name, city_all in df.groupby("City"):
        screened_total = int(len(city_all))
        confirmed = city_all[city_all["Case_Status"].astype(str).str.lower() == "confirmed"].copy()
        confirmed_total = int(len(confirmed))
        sites = sorted(city_all["Site"].dropna().astype(str).unique().tolist())

        if confirmed.empty:
            continue

        monthly = (
            confirmed.set_index("Screening_Date")
            .resample("MS")
            .size()
            .reset_index(name="y")
            .rename(columns={"Screening_Date": "ds"})
        )
        full_range = pd.date_range(start=monthly["ds"].min(), end=monthly["ds"].max(), freq="MS")
        monthly = (
            monthly.set_index("ds")
            .reindex(full_range, fill_value=0)
            .rename_axis("ds")
            .reset_index()
        )
        scan = rd.scan_historical(monthly, "Typhoid")
        last_row = scan.iloc[-1]
        prev_cases = float(scan.iloc[-2]["y"]) if len(scan) >= 2 else float(last_row["y"])
        last_cases = int(round(float(last_row["y"])))
        pct_change = round(((last_cases - prev_cases) / prev_cases) * 100.0, 1) if prev_cases > 0 else 0.0
        peak_row = scan.loc[scan["y"].idxmax()]

        computed[str(city_name).strip().lower()] = {
            "primary_disease": "Typhoid",
            "secondary_disease": None,
            "risk_level": str(last_row["Risk_Level"]),
            "z_score": float(last_row["Z_Score"]),
            "modified_z_score": float(last_row["Modified_Z_Score"]),
            "isolation_forest_flag": bool(last_row["Isolation_Forest_Flag"]),
            "projected_cases": last_cases,
            "latest_monthly_cases": last_cases,
            "confirmed_cases_total": confirmed_total,
            "screened_total": screened_total,
            "months_observed": int(len(monthly)),
            "last_observed_month": str(pd.Timestamp(last_row["ds"]).date()),
            "peak_month": str(pd.Timestamp(peak_row["ds"]).date()),
            "peak_cases": int(round(float(peak_row["y"]))),
            "case_change_pct": pct_change,
            "status": f"Computed from {len(monthly)} monthly observations ({last_row['Risk_Level']})",
            "dominant_vector": "Salmonella enterica serovar Typhi",
            "sentinel_hospitals": sites,
            "public_health_directive": (
                f"Latest observed month ({str(pd.Timestamp(last_row['ds']).date())[:7]}): "
                f"{last_cases} confirmed cases (Z={float(last_row['Z_Score']):.2f}, "
                f"Modified-Z={float(last_row['Modified_Z_Score']):.2f})."
            ),
            "has_data": True,
            "is_simulated": False,
            "data_source": "Typhoid_Surveillance_Clean.csv",
        }

    _REAL_CITY_CACHE = computed
    return computed


def _build_simulated_demo_regions() -> List[Dict[str, Any]]:
    """Isolated presentation demo dataset; every record is explicitly marked is_simulated=True."""
    demo_specs = {
        "reg-rwp": ("Dengue", "Critical", 3.18, 432, 24.5, "Aedes aegypti (Demo)"),
        "reg-khi": ("Typhoid", "Critical", 3.25, 785, 19.8, "Salmonella Typhi (Demo)"),
        "reg-hyd": ("Typhoid", "Critical", 3.06, 275, 15.6, "Salmonella Typhi (Demo)"),
        "reg-lhr": ("Typhoid", "Alert", 2.42, 310, 12.1, "Salmonella Typhi (Demo)"),
        "reg-isb": ("Dengue", "Alert", 2.12, 145, 8.4, "Aedes aegypti (Demo)"),
        "reg-fsd": ("Typhoid", "Alert", 2.08, 198, 6.2, "Salmonella enterica (Demo)"),
        "reg-psh": ("Dengue", "Normal", 1.48, 92, -2.3, "Aedes albopictus (Demo)"),
        "reg-que": ("Typhoid", "Normal", 1.18, 54, 1.2, "Salmonella enterica (Demo)"),
    }
    rows: List[Dict[str, Any]] = []
    for city in PAKISTAN_CITY_REGISTRY:
        spec = demo_specs.get(
            city["id"],
            ("Dengue", "Normal", 1.05, 35, 0.0, "Simulated Baseline Vector"),
        )
        disease, risk_level, z_val, cases, chg, vec = spec
        rows.append({
            **city,
            "primary_disease": disease,
            "secondary_disease": None,
            "risk_level": risk_level,
            "z_score": z_val,
            "modified_z_score": z_val,
            "projected_cases": cases,
            "latest_monthly_cases": cases,
            "confirmed_cases_total": cases,
            "case_change_pct": chg,
            "status": f"SIMULATED DEMO ({risk_level})",
            "dominant_vector": vec,
            "sentinel_hospitals": [],
            "public_health_directive": "Simulated presentation scenario — not real surveillance telemetry.",
            "has_data": False,
            "is_simulated": True,
            "data_source": "simulated_demo",
        })
    return rows


def get_regions_payload(
    disease: Optional[str] = None,
    risk_level: Optional[str] = None,
    province: Optional[str] = None,
    demo: bool = False,
) -> Dict[str, Any]:
    if demo:
        regions_master = _build_simulated_demo_regions()
    else:
        real_cities = _compute_real_typhoid_cities()
        regions_master = []
        for city in PAKISTAN_CITY_REGISTRY:
            stats = real_cities.get(city["name"].lower())
            if stats:
                regions_master.append({**city, **stats})
            else:
                regions_master.append({
                    **city,
                    "primary_disease": "No data",
                    "secondary_disease": None,
                    "risk_level": "No data",
                    "z_score": None,
                    "modified_z_score": None,
                    "isolation_forest_flag": False,
                    "projected_cases": 0,
                    "latest_monthly_cases": 0,
                    "confirmed_cases_total": 0,
                    "screened_total": 0,
                    "months_observed": 0,
                    "last_observed_month": None,
                    "case_change_pct": 0.0,
                    "status": "No city-level surveillance data",
                    "dominant_vector": "Not available (no regional dataset)",
                    "sentinel_hospitals": [],
                    "public_health_directive": "No city-level records in Datasets/. Upload a district CSV to populate metrics.",
                    "has_data": False,
                    "is_simulated": False,
                    "data_source": "none",
                })

    filtered = regions_master
    if disease:
        d_lower = disease.strip().lower()
        filtered = [r for r in filtered if r["primary_disease"].lower() == d_lower]
    if risk_level:
        r_lower = risk_level.strip().lower()
        filtered = [r for r in filtered if r["risk_level"].lower() == r_lower]
    if province:
        p_lower = province.strip().lower()
        filtered = [r for r in filtered if p_lower in r["province"].lower()]

    with_data = [r for r in regions_master if r.get("has_data")]
    critical_count = sum(1 for r in regions_master if r["risk_level"] == "Critical")
    alert_count = sum(1 for r in regions_master if r["risk_level"] == "Alert")
    normal_count = sum(1 for r in regions_master if r["risk_level"] == "Normal")
    no_data_count = sum(1 for r in regions_master if r["risk_level"] == "No data")

    dengue_cases = sum(r["projected_cases"] for r in regions_master if r["primary_disease"] == "Dengue")
    typhoid_cases = sum(r["projected_cases"] for r in regions_master if r["primary_disease"] == "Typhoid")

    return {
        "demo_mode": demo,
        "is_simulated": demo,
        "total_regions": len(regions_master),
        "regions_with_data": len(with_data),
        "filtered_count": len(filtered),
        "summary_metrics": {
            "critical_hotspots": critical_count,
            "alert_zones": alert_count,
            "stable_districts": normal_count,
            "no_data_districts": no_data_count,
            "total_projected_cases": sum(r["projected_cases"] for r in regions_master),
            "total_confirmed_cases": sum(r.get("confirmed_cases_total", 0) for r in regions_master),
            "dengue_projected_cases": dengue_cases,
            "typhoid_projected_cases": typhoid_cases,
            "dengue_regions_count": sum(1 for r in regions_master if r["primary_disease"] == "Dengue"),
            "typhoid_regions_count": sum(1 for r in regions_master if r["primary_disease"] == "Typhoid"),
            "data_coverage_note": (
                "SIMULATED DEMO DATA — presentation mode only"
                if demo
                else "Computed from Typhoid_Surveillance_Clean.csv (Islamabad, Karachi, Hyderabad, Lahore). Other cities have no regional dataset."
            ),
        },
        "regions": filtered,
    }
