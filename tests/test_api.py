import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import db_client
import main


class _FakeQuery:
    def __init__(self, rows=None):
        self._rows = rows or []

    def select(self, *args, **kwargs):
        return self

    def insert(self, data):
        self._rows = [data]
        return self

    def order(self, *args, **kwargs):
        return self

    def limit(self, *args, **kwargs):
        return self

    def execute(self):
        class _Res:
            def __init__(self, data):
                self.data = data
                self.count = len(data)
        return _Res(self._rows)


class _FakeSupabaseClient:
    def table(self, name):
        return _FakeQuery([])


def test_api_endpoints_without_live_supabase(monkeypatch):
    monkeypatch.setattr(db_client, "get_supabase_client", lambda: _FakeSupabaseClient())
    monkeypatch.setattr(db_client, "log_patient_intake", lambda **kwargs: [{"ok": True}])

    with TestClient(main.app) as client:
        # 1. /api/v1/health
        health_res = client.get("/api/v1/health")
        assert health_res.status_code == 200
        h = health_res.json()
        assert h["status"] == "healthy"
        assert "RandomForestClassifier" in h["identification_model"]

        # 2. /api/v1/forecast/dengue
        fc_res = client.get("/api/v1/forecast/dengue?months=6")
        assert fc_res.status_code == 200
        fc = fc_res.json()
        assert fc["disease"] == "Dengue"
        assert len(fc["forecast_schedule"]) == 6
        assert "last_observed_date" in fc
        assert "data_is_stale" in fc

        # 3. /api/v1/patient/screen
        screen_res = client.post(
            "/api/v1/patient/screen",
            json={
                "patient_code": "TEST-P01",
                "age": 28,
                "gender": "Male",
                "fever_duration_days": 4,
                "skin_manifestation": True,
                "save_to_db": True,
            },
        )
        assert screen_res.status_code == 200
        sc = screen_res.json()
        assert sc["predicted_disease"] in {"Dengue", "Typhoid"}
        assert abs(sc["confidence_score"] - sc["probabilities"][sc["predicted_disease"]]) < 1e-6
        assert "disclaimer" in sc

        # 4. /api/v1/surveillance/regions (real data default)
        reg_res = client.get("/api/v1/surveillance/regions")
        assert reg_res.status_code == 200
        regs = reg_res.json()
        assert regs["is_simulated"] is False
        assert regs["regions_with_data"] == 4


def test_offline_supabase_graceful_fallback(monkeypatch):
    def _raise(*args, **kwargs):
        raise RuntimeError("401 Invalid API key")

    monkeypatch.setattr(db_client, "get_recent_alerts", _raise)
    monkeypatch.setattr(db_client, "get_supabase_client", _raise)

    with TestClient(main.app) as client:
        alerts_res = client.get("/api/v1/alerts?limit=10")
        assert alerts_res.status_code == 200
        assert alerts_res.json()["db_offline"] is True

        patients_res = client.get("/api/v1/patients/recent?limit=10")
        assert patients_res.status_code == 200
        assert patients_res.json()["db_offline"] is True
        assert patients_res.json()["patients"] == []


def test_bearer_auth_flow(tmp_path, monkeypatch):
    import auth_service
    monkeypatch.setattr(auth_service, "AUTH_DB_FILE", tmp_path / "auth_users.json")
    monkeypatch.setattr(auth_service, "_ACTIVE_SESSIONS", {})
    monkeypatch.setenv("ENABLE_DEMO_USERS", "false")

    with TestClient(main.app) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Dr. Bearer Test",
                "email": "bearer@numl.edu.pk",
                "password": "BearerPassword99!",
            },
        )
        assert reg.status_code == 201
        token = reg.json()["token"]

        # Query string token must NOT authenticate
        assert client.get(f"/api/v1/auth/me?token={token}").status_code == 401

        # Authorization: Bearer header succeeds
        me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me.status_code == 200
        assert me.json()["user"]["email"] == "bearer@numl.edu.pk"

        # Profile update via Bearer header
        upd = client.put(
            "/api/v1/auth/profile",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "Dr. Updated Bearer"},
        )
        assert upd.status_code == 200
        assert upd.json()["user"]["name"] == "Dr. Updated Bearer"

        # Logout invalidates session
        out = client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {token}"})
        assert out.status_code == 200
        assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401

