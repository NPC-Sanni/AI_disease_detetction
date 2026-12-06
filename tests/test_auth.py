import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import auth_service


def test_register_and_login_happy_path_and_bad_password(tmp_path, monkeypatch):
    temp_users_file = tmp_path / "auth_users.json"
    monkeypatch.setattr(auth_service, "AUTH_DB_FILE", temp_users_file)
    monkeypatch.setattr(auth_service, "_ACTIVE_SESSIONS", {})

    created = auth_service.register_user(
        full_name="Dr. Test Clinician",
        email="tester@numl.edu.pk",
        password="StrongPassword99!",
        role="Public Health Officer",
        institution="NUML Test Clinic",
    )
    assert created["email"] == "tester@numl.edu.pk"
    assert "password_hash" not in created

    # Happy path login
    authed = auth_service.authenticate_user("tester@numl.edu.pk", "StrongPassword99!")
    assert authed is not None
    assert authed["email"] == "tester@numl.edu.pk"

    # Bad password must fail
    rejected = auth_service.authenticate_user("tester@numl.edu.pk", "WrongPassword123")
    assert rejected is None
