"""
Authentication Service for Syndromic Event Early Warning System
NUML Final Year Project (FYP)

Handles clinical user authentication, registration, salted scrypt password hashing
with transparent legacy SHA-256 migration, and bearer session management.
"""

import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent
AUTH_DB_FILE = BASE_DIR / "auth_users.json"

# In-memory active session tokens mapping: token -> {user_info, expires_at}
_ACTIVE_SESSIONS: Dict[str, Dict[str, Any]] = {}


def hash_password(password: str) -> str:
    """Hashes password using salted hashlib.scrypt (N=16384, r=8, p=1)."""
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.strip().encode("utf-8"),
        salt=salt,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )
    return f"scrypt${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> Tuple[bool, bool]:
    """
    Verifies a password against stored hash.
    Returns (is_valid, needs_migration). Transparently accepts legacy unsalted
    SHA-256 hex digests so existing users are upgraded to scrypt on first login.
    """
    clean_pw = password.strip()
    if not stored_hash or not clean_pw:
        return False, False

    if stored_hash.startswith("scrypt$"):
        parts = stored_hash.split("$")
        if len(parts) != 3:
            return False, False
        _, salt_hex, expected_hex = parts
        try:
            salt = bytes.fromhex(salt_hex)
            expected = bytes.fromhex(expected_hex)
        except ValueError:
            return False, False
        derived = hashlib.scrypt(
            clean_pw.encode("utf-8"),
            salt=salt,
            n=16384,
            r=8,
            p=1,
            dklen=32,
        )
        return hmac.compare_digest(derived, expected), False

    # Legacy 64-char SHA-256 hex fallback for migration
    if len(stored_hash) == 64:
        legacy_sha = hashlib.sha256(clean_pw.encode("utf-8")).hexdigest()
        if hmac.compare_digest(legacy_sha, stored_hash):
            return True, True
    return False, False


def _build_demo_users() -> List[Dict[str, Any]]:
    """
    Creates demo clinical accounts ONLY when ENABLE_DEMO_USERS=true.
    Reads passwords from environment variables or generates random secrets.
    """
    demo_specs = [
        (
            "usr_001",
            "ayesha.khan@numl.edu.pk",
            "Dr. Ayesha Khan",
            "Chief Epidemiologist",
            "Pakistan Institute of Medical Sciences (PIMS)",
            "Senior Epidemiologist",
            os.getenv("DEMO_EPI_PASSWORD") or secrets.token_urlsafe(16),
        ),
        (
            "usr_002",
            "bilal.ahmed@numl.edu.pk",
            "Dr. Bilal Ahmed",
            "Infectious Disease Specialist",
            "Holy Family Hospital",
            "Consultant Physician",
            os.getenv("DEMO_DOCTOR_PASSWORD") or secrets.token_urlsafe(16),
        ),
        (
            "usr_003",
            "admin@pulsewatch.org",
            "Surveillance Directorate",
            "System Administrator",
            "National Command Hub",
            "Super Admin",
            os.getenv("DEMO_ADMIN_PASSWORD") or secrets.token_urlsafe(16),
        ),
    ]
    return [
        {
            "id": uid,
            "email": email,
            "name": name,
            "role": role,
            "institution": inst,
            "badge": badge,
            "password_hash": hash_password(pw),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        for uid, email, name, role, inst, badge, pw in demo_specs
    ]


def _load_users() -> List[Dict[str, Any]]:
    """Loads users from local JSON store; optionally seeds demo accounts if ENABLE_DEMO_USERS=true."""
    enable_demo = os.getenv("ENABLE_DEMO_USERS", "false").strip().lower() == "true"

    if not AUTH_DB_FILE.exists():
        initial = _build_demo_users() if enable_demo else []
        if initial:
            _save_users(initial)
        return initial

    try:
        with open(AUTH_DB_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if enable_demo:
            existing_emails = {u["email"].lower() for u in data}
            changed = False
            for du in _build_demo_users():
                if du["email"].lower() not in existing_emails:
                    data.append(du)
                    changed = True
            if changed:
                _save_users(data)
        return data
    except Exception as e:
        print(f"Warning: Failed to read {AUTH_DB_FILE} ({e}).")
        return []


def _save_users(users: List[Dict[str, Any]]) -> None:
    """Saves user list to local JSON store."""
    with open(AUTH_DB_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def authenticate_user(email_or_user: str, password: str) -> Optional[Dict[str, Any]]:
    """
    Validates user credentials against local clinical directory.
    Migrates legacy unsalted SHA-256 hashes to salted scrypt on first successful login.
    """
    if not email_or_user or not password:
        return None
    users = _load_users()
    query = email_or_user.strip().lower()

    for user in users:
        u_email = user.get("email", "").lower()
        u_name = user.get("name", "").lower()
        if query == u_email or (u_email and query == u_email.split("@")[0]) or query == u_name:
            valid, needs_migration = verify_password(password, user.get("password_hash", ""))
            if not valid:
                return None
            if needs_migration:
                user["password_hash"] = hash_password(password)
                _save_users(users)
            return _clean_user_profile(user)

    return None


def register_user(
    full_name: str,
    email: str,
    password: str,
    role: str = "Public Health Officer",
    institution: str = "NUML Surveillance Hub",
) -> Dict[str, Any]:
    """Registers a new healthcare personnel account using salted scrypt hashing."""
    users = _load_users()
    clean_email = email.strip().lower()

    for u in users:
        if u["email"].lower() == clean_email:
            raise ValueError(f"An account with email '{email}' already exists.")

    new_user = {
        "id": f"usr_{secrets.token_hex(4)}",
        "email": clean_email,
        "name": full_name.strip(),
        "role": (role or "Surveillance Officer").strip(),
        "institution": (institution or "Healthcare Facility").strip(),
        "badge": "Clinical Staff",
        "password_hash": hash_password(password),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    users.append(new_user)
    _save_users(users)
    return _clean_user_profile(new_user)


def create_session(user_profile: Dict[str, Any], remember_me: bool = True) -> str:
    """Generates a cryptographically random active session token."""
    token = f"pw_{secrets.token_urlsafe(32)}"
    ttl_seconds = 30 * 86400 if remember_me else 86400
    _ACTIVE_SESSIONS[token] = {
        "user": user_profile,
        "expires_at": time.time() + ttl_seconds,
    }
    return token


def verify_session(token: str) -> Optional[Dict[str, Any]]:
    """Verifies active bearer session token strictly against in-memory sessions."""
    if not token:
        return None
    session = _ACTIVE_SESSIONS.get(token)
    if not session:
        return None

    if time.time() > session["expires_at"]:
        del _ACTIVE_SESSIONS[token]
        return None

    return session["user"]


def invalidate_session(token: str) -> bool:
    """Removes token from active sessions."""
    if token in _ACTIVE_SESSIONS:
        del _ACTIVE_SESSIONS[token]
        return True
    return False


def _clean_user_profile(user: Dict[str, Any]) -> Dict[str, Any]:
    """Strips sensitive password hash before returning."""
    return {
        "id": user.get("id"),
        "email": user.get("email"),
        "name": user.get("name"),
        "role": user.get("role", "Health Officer"),
        "institution": user.get("institution", "National Surveillance Network"),
        "badge": user.get("badge", "Staff"),
        "phone": user.get("phone", "+92 (51) 9261170"),
        "department": user.get("department", "Epidemiology & Surveillance Directorate"),
        "created_at": user.get("created_at"),
    }


def update_user_profile(
    user_id_or_email: str,
    name: Optional[str] = None,
    role: Optional[str] = None,
    institution: Optional[str] = None,
    phone: Optional[str] = None,
    department: Optional[str] = None,
    new_password: Optional[str] = None,
) -> Dict[str, Any]:
    """Updates an existing clinical user profile in persistent storage."""
    users = _load_users()
    target = user_id_or_email.strip().lower()
    updated = None

    for u in users:
        if u.get("id") == user_id_or_email or u.get("email", "").lower() == target:
            if name and name.strip():
                u["name"] = name.strip()
            if role and role.strip():
                u["role"] = role.strip()
            if institution and institution.strip():
                u["institution"] = institution.strip()
            if phone and phone.strip():
                u["phone"] = phone.strip()
            if department and department.strip():
                u["department"] = department.strip()
            if new_password and len(new_password.strip()) >= 6:
                u["password_hash"] = hash_password(new_password)
            updated = u
            break

    if not updated:
        raise ValueError("Authenticated user record not found.")

    _save_users(users)
    clean = _clean_user_profile(updated)

    for _, sess in list(_ACTIVE_SESSIONS.items()):
        if sess.get("user", {}).get("email", "").lower() == clean["email"].lower():
            sess["user"] = clean

    return clean
