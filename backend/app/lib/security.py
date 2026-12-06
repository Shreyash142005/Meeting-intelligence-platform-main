"""Passwords, OTP codes and session tokens. Standard library only (no extra packages)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets

USERNAME_RE = re.compile(r"^[A-Za-z0-9._-]{3,30}$")
EMAIL_RE = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$"
)
MAX_PASSWORD_LENGTH = 128

# (rule id, message shown to the user) - the web form shows the same checklist live.
PASSWORD_RULES = [
    ("length", "At least 8 characters"),
    ("upper", "One uppercase letter (A-Z)"),
    ("lower", "One lowercase letter (a-z)"),
    ("number", "One number (0-9)"),
    ("symbol", "One symbol (for example ! @ # $ %)"),
]


# ----------------------------------------------------------------- validation
def normalize_email(email: str) -> str:
    return email.strip().lower()


def username_problem(username: str) -> str | None:
    if not USERNAME_RE.match(username):
        return "Username must be 3-30 characters: letters, numbers, dot, underscore or hyphen."
    return None


def email_problem(email: str) -> str | None:
    if len(email) > 254 or not EMAIL_RE.match(email):
        return "Enter a valid email address."
    return None


def password_checks(password: str) -> dict[str, bool]:
    return {
        "length": len(password) >= 8,
        "upper": bool(re.search(r"[A-Z]", password)),
        "lower": bool(re.search(r"[a-z]", password)),
        "number": bool(re.search(r"[0-9]", password)),
        "symbol": bool(re.search(r"[^A-Za-z0-9\s]", password)),
    }


def password_problems(password: str, username: str | None = None) -> list[str]:
    """Messages for every rule the password breaks (empty list = strong enough)."""
    checks = password_checks(password)
    problems = [msg for rule, msg in PASSWORD_RULES if not checks[rule]]
    if len(password) > MAX_PASSWORD_LENGTH:
        problems.append(f"At most {MAX_PASSWORD_LENGTH} characters")
    if username and len(username) >= 3 and username.lower() in password.lower():
        problems.append("Must not contain your username")
    return problems


# ------------------------------------------------------------------ passwords
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2**14, 8, 1


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def hash_password(password: str) -> str:
    """scrypt (memory-hard) with a random salt. Format: scrypt$N$r$p$salt$hash"""
    salt = os.urandom(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P,
                        dklen=32, maxmem=64 * 1024 * 1024)
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64(salt)}${_b64(dk)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt_b64, hash_b64 = stored.split("$")
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(hash_b64)
        dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=int(n), r=int(r), p=int(p),
                            dklen=len(expected), maxmem=64 * 1024 * 1024)
        return hmac.compare_digest(dk, expected)
    except Exception:
        return False


_DUMMY_HASH: str | None = None


def dummy_verify(password: str) -> None:
    """Spend the same time as a real check, so unknown usernames cannot be told apart by speed."""
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = hash_password("not-a-real-password")
    verify_password(password, _DUMMY_HASH)


# ------------------------------------------------------------------------ OTP
def generate_otp() -> str:
    """A random 6-digit code such as 658907 (leading zeros kept)."""
    return f"{secrets.randbelow(10**6):06d}"


def hash_otp(secret: str, challenge_id: str, otp: str) -> str:
    """HMAC of the code, bound to its challenge: the plain code is never stored."""
    return hmac.new(secret.encode("utf-8"), f"{challenge_id}:{otp}".encode("utf-8"), hashlib.sha256).hexdigest()


def otp_matches(secret: str, challenge_id: str, otp: str, stored_hash: str) -> bool:
    return hmac.compare_digest(hash_otp(secret, challenge_id, otp), stored_hash)


# --------------------------------------------------------------------- tokens
def new_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def mask_email(email: str) -> str:
    """amit.kumar@gmail.com -> am********@gmail.com"""
    local, _, domain = email.partition("@")
    shown = local[:2]
    return f"{shown}{'*' * max(3, len(local) - len(shown))}@{domain}"
