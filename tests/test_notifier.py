import json
import smtplib
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import db_client
import main
from alerts.notifier import AlertNotifier


def test_dry_run_and_dedupe_without_smtp(tmp_path, monkeypatch):
    for var in ["SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "ALERT_RECIPIENTS"]:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(db_client, "SUPABASE_KEY", None)

    log_file = tmp_path / "alerts_log.jsonl"
    notifier = AlertNotifier(log_path=log_file)

    # Normal risk should be skipped
    res_norm = notifier.send_alert("Dengue", "2026-07-01", "Normal", 0.5, "Baseline")
    assert res_norm["status"] == "skipped"

    # First Alert triggers dry-run and writes email body to alerts_log.jsonl
    res1 = notifier.send_alert("Dengue", "2026-10-01", "Critical", 3.8, "Spike detected")
    assert res1["status"] == "dry_run"
    assert log_file.exists()
    logged = json.loads(log_file.read_text(encoding="utf-8").strip().splitlines()[0])
    assert "Spike detected" in logged["email_body"]
    assert logged["email_status"] == "dry_run"

    # Duplicate (same disease + month + level) is deduplicated
    res2 = notifier.send_alert("Dengue", "2026-10-01", "Critical", 3.8, "Spike detected")
    assert res2["status"] == "deduped"


def test_smtp_starttls_send_with_mock(tmp_path, monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "smtp.example.org")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "alerts@example.org")
    monkeypatch.setenv("SMTP_PASSWORD", "test-secret")
    monkeypatch.setenv("ALERT_RECIPIENTS", "epi@example.org, admin@example.org")
    monkeypatch.setattr(db_client, "SUPABASE_KEY", None)

    events = {"starttls": False, "login": None, "sent": []}

    class _FakeSMTP:
        def __init__(self, host, port, timeout=15):
            events["host"] = host
            events["port"] = port

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def ehlo(self):
            pass

        def starttls(self):
            events["starttls"] = True

        def login(self, user, password):
            events["login"] = (user, password)

        def send_message(self, msg):
            events["sent"].append(msg)

    monkeypatch.setattr(smtplib, "SMTP", _FakeSMTP)

    notifier = AlertNotifier(log_path=tmp_path / "alerts_log.jsonl")
    res = notifier.send_alert("Typhoid", "2025-07-01", "Alert", 2.4, "Elevated Typhoid activity")
    assert res["status"] == "sent"
    assert events["starttls"] is True
    assert events["login"] == ("alerts@example.org", "test-secret")
    assert len(events["sent"]) == 1
    assert "Elevated Typhoid activity" in events["sent"][0].get_content()


def test_api_alerts_test_endpoint(tmp_path, monkeypatch):
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.setattr(db_client, "SUPABASE_KEY", None)
    monkeypatch.setattr(main.default_notifier, "log_path", tmp_path / "api_alerts.jsonl")

    with TestClient(main.app) as client:
        resp = client.post(
            "/api/v1/alerts/test",
            json={
                "disease": "Dengue",
                "month": "2026-10-01",
                "risk_level": "Alert",
                "z_score": 2.35,
                "message": "Manual verification alert",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["notification"]["status"] == "dry_run"
