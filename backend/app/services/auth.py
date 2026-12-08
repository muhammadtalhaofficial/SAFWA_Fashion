"""Server-side auth primitives (stdlib only: hmac + hashlib + base64).

Issues short-lived, HMAC-signed, ROLE-AWARE session tokens, and hashes customer
passwords with PBKDF2. The admin account comes from config; customer accounts
live in the customers store. Tokens carry their role so a customer token can
never satisfy an admin check.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import time

from ..config import settings

_PBKDF2_ROUNDS = 200_000


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def _sign(payload: str) -> str:
    sig = hmac.new(settings.auth_secret.encode(), payload.encode(), hashlib.sha256).digest()
    return _b64(sig)


# ---------------------------------------------------------------- tokens ---
def make_token(subject: str, role: str = "admin") -> str:
    """Signed token carrying role + subject + expiry. role|subject|exp."""
    exp = int(time.time()) + settings.token_ttl_seconds
    payload = _b64(f"{role}|{subject}|{exp}".encode())
    return f"{payload}.{_sign(payload)}"


def verify_token(token: str | None) -> dict | None:
    """Return {"role", "subject"} if the token is valid and unexpired, else None."""
    if not token:
        return None
    try:
        payload, sig = token.split(".", 1)
        if not hmac.compare_digest(sig, _sign(payload)):
            return None
        role, subject, exp = _unb64(payload).decode().split("|", 2)
        if int(exp) < int(time.time()):
            return None
        return {"role": role, "subject": subject}
    except Exception:
        return None


# ------------------------------------------------------------- admin creds ---
def verify_credentials(user: str, password: str) -> bool:
    """Constant-time credential check against the configured admin account."""
    u_ok = hmac.compare_digest((user or "").strip().lower(), settings.admin_user.lower())
    p_ok = hmac.compare_digest(password or "", settings.admin_password)
    return u_ok and p_ok


# ----------------------------------------------------- customer passwords ---
def hash_password(password: str) -> tuple[str, str]:
    """Return (salt_hex, hash_hex) using PBKDF2-HMAC-SHA256."""
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PBKDF2_ROUNDS)
    return salt.hex(), dk.hex()


def verify_password(password: str, salt_hex: str, hash_hex: str) -> bool:
    try:
        salt = bytes.fromhex(salt_hex)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, _PBKDF2_ROUNDS)
        return hmac.compare_digest(dk.hex(), hash_hex)
    except Exception:
        return False
