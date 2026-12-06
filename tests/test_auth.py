import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import auth_service


def test_register_and_login_happy_path_and_bad_password(tmp_path, monkeypatch):
    temp_users_file = tmp_path / "auth_users.json"
    monkeypatch.setattr(auth_service, "AUTH_DB_FILE", temp_users_file)
    monkeypatch.setattr(auth_service, "_ACTIVE_SESSIONS", {})
    monkeypatch.setenv("ENABLE_DEMO_USERS", "false")

    created = auth_service.register_user(
        full_name="Dr. Test Clinician",
        email="tester@numl.edu.pk",
        password="StrongPassword99!",
        role="Public Health Officer",
        institution="NUML Test Clinic",
    )
    assert created["email"] == "tester@numl.edu.pk"
    assert "password_hash" not in created

    # Verify salted scrypt format and unique per-call salts
    stored = json.loads(temp_users_file.read_text(encoding="utf-8"))
    assert stored[0]["password_hash"].startswith("scrypt$")
    assert auth_service.hash_password("StrongPassword99!") != auth_service.hash_password("StrongPassword99!")

    # Happy path login
    authed = auth_service.authenticate_user("tester@numl.edu.pk", "StrongPassword99!")
    assert authed is not None
    assert authed["email"] == "tester@numl.edu.pk"

    # Bad password must fail (and no auto-provisioning fallback)
    assert auth_service.authenticate_user("tester@numl.edu.pk", "WrongPassword123") is None
    assert auth_service.authenticate_user("unknown@numl.edu.pk", "SomePassword123") is None


def test_legacy_sha256_migrates_to_scrypt_on_login(tmp_path, monkeypatch):
    temp_users_file = tmp_path / "auth_users.json"
    legacy_hash = hashlib.sha256("LegacyPass123!".encode("utf-8")).hexdigest()
    temp_users_file.write_text(
        json.dumps([
            {
                "id": "usr_legacy",
                "email": "legacy@numl.edu.pk",
                "name": "Legacy Doctor",
                "role": "Consultant Physician",
                "institution": "PIMS",
                "password_hash": legacy_hash,
            }
        ]),
        encoding="utf-8",
    )
    monkeypatch.setattr(auth_service, "AUTH_DB_FILE", temp_users_file)
    monkeypatch.setattr(auth_service, "_ACTIVE_SESSIONS", {})

    authed = auth_service.authenticate_user("legacy@numl.edu.pk", "LegacyPass123!")
    assert authed is not None
    migrated = json.loads(temp_users_file.read_text(encoding="utf-8"))
    assert migrated[0]["password_hash"].startswith("scrypt$")
    assert migrated[0]["password_hash"] != legacy_hash
