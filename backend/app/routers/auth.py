"""Signup, login, password reset - all confirmed with a 6-digit email OTP.

Flows
  signup  : POST /auth/signup -> OTP emailed -> POST /auth/otp/verify -> account active -> log in
  login   : POST /auth/login  -> OTP emailed -> POST /auth/otp/verify -> session token (+ welcome email)
  reset   : POST /auth/password/forgot -> OTP -> POST /auth/otp/verify -> reset_token -> POST /auth/password/reset
  resend  : POST /auth/otp/resend (new code, old one stops working)

Every OTP is valid for OTP_TTL_SECONDS (default 30). Wrong guesses are limited per code.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import uuid
from datetime import timedelta

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.auth_deps import current_user, utcnow
from app.config import Settings, load_settings
from app.database import get_db
from app.lib import mailer as mail
from app.lib.security import (
    PASSWORD_RULES,
    dummy_verify,
    email_problem,
    generate_otp,
    hash_otp,
    hash_password,
    hash_token,
    mask_email,
    new_token,
    normalize_email,
    otp_matches,
    password_problems,
    username_problem,
    verify_password,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])

CHALLENGE_LIFETIME = timedelta(minutes=15)    # a verification must be finished within this time
RESET_TOKEN_LIFETIME = timedelta(minutes=10)  # time allowed to type the new password after the OTP
MAX_FAILED_LOGINS = 5
LOCK_DURATION = timedelta(minutes=5)
UNVERIFIED_ACCOUNT_LIFETIME = timedelta(hours=1)

_settings: Settings | None = None
_mailer: mail.Mailer | None = None
_fallback_secret = secrets.token_hex(32)


def configure_auth(settings: Settings, mailer: mail.Mailer | None = None) -> None:
    """Called at startup (and by tests, with a fake mailer)."""
    global _settings, _mailer
    _settings = settings
    _mailer = mailer or mail.Mailer(settings)
    if not settings.auth_secret_key:
        logger.warning("AUTH_SECRET_KEY is empty: using a random key for this run. Set a long random value in .env.")
    if not _mailer.configured:
        logger.warning(
            "SMTP is not configured: OTP emails cannot be sent. Set SMTP_HOST / SMTP_USERNAME / SMTP_PASSWORD in "
            "backend/.env%s", " (DEV mode: OTPs will be printed here)." if settings.auth_dev_log_otp else ".",
        )


def _cfg() -> Settings:
    global _settings
    if _settings is None:
        configure_auth(load_settings())
    assert _settings is not None
    return _settings


def _mail() -> mail.Mailer:
    _cfg()
    assert _mailer is not None
    return _mailer


def _secret() -> str:
    return _cfg().auth_secret_key or _fallback_secret


def _err(status: int, code: str, message: str, **extra) -> HTTPException:
    return HTTPException(status_code=status, detail={"error": code, "message": message, **extra})


def _validation(fields: dict[str, object]) -> HTTPException:
    return _err(400, "VALIDATION_ERROR", "Please fix the highlighted fields.", fields=fields)


# ------------------------------------------------------------------- requests
class SignupRequest(BaseModel):
    username: str = Field(max_length=64)
    email: str = Field(max_length=254)
    password: str = Field(max_length=256)
    confirm_password: str = Field(max_length=256)


class LoginRequest(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


class VerifyRequest(BaseModel):
    challenge_id: str = Field(max_length=64)
    otp: str = Field(max_length=12)


class ResendRequest(BaseModel):
    challenge_id: str = Field(max_length=64)


class ForgotRequest(BaseModel):
    email: str = Field(max_length=254)


class ResetRequest(BaseModel):
    reset_token: str = Field(max_length=200)
    new_password: str = Field(max_length=256)
    confirm_password: str = Field(max_length=256)


# ---------------------------------------------------------------- OTP helpers
def _challenge_response(challenge_id: str, purpose: str, email: str, next_step: str = "otp") -> dict:
    s = _cfg()
    return {
        "next": next_step,
        "challenge_id": challenge_id,
        "purpose": purpose,
        "email_masked": mask_email(email),
        "expires_in": s.otp_ttl_seconds,
        "resend_in": s.otp_resend_cooldown_seconds,
    }


async def _send_otp_email(to: str, username: str, purpose: str, otp: str) -> None:
    s = _cfg()
    subject, text, html_body = mail.otp_email(s.app_name, purpose, otp, s.otp_ttl_seconds)
    if not _mail().configured:
        if s.auth_dev_log_otp:
            logger.warning("DEV MODE (SMTP not configured) - OTP for %s [%s]: %s", to, purpose, otp)
            return
        raise _err(503, "EMAIL_NOT_CONFIGURED",
                   "Email sending is not set up on the server yet. Ask the administrator to configure SMTP.")
    try:
        await _mail().send(to, subject, text, html_body)
    except Exception as exc:
        logger.error("Could not send %s OTP email to %s: %s", purpose, to, exc)
        raise _err(502, "EMAIL_SEND_FAILED", "We could not send the email. Please try again in a moment.")


async def _new_challenge(db, user_id: str, email: str, username: str, purpose: str) -> str:
    """Create a fresh OTP challenge (replacing any open one) and email the code."""
    now, s = utcnow(), _cfg()
    await db.execute("DELETE FROM otp_challenges WHERE user_id = ? AND purpose = ? AND verified_at IS NULL", (user_id, purpose))
    challenge_id, otp = str(uuid.uuid4()), generate_otp()
    await db.execute(
        """INSERT INTO otp_challenges (id, user_id, purpose, code_hash, expires_at, attempts, send_count, created_at, last_sent_at)
           VALUES (?, ?, ?, ?, ?, 0, 1, ?, ?)""",
        (challenge_id, user_id, purpose, hash_otp(_secret(), challenge_id, otp),
         now + timedelta(seconds=s.otp_ttl_seconds), now, now),
    )
    await db.commit()
    try:
        await _send_otp_email(email, username, purpose, otp)
    except HTTPException:
        await db.execute("DELETE FROM otp_challenges WHERE id = ?", (challenge_id,))
        await db.commit()
        raise
    return challenge_id


async def _get_challenge(db, challenge_id: str) -> dict | None:
    rows = await db.execute_fetchall(
        """SELECT c.id, c.user_id, c.purpose, c.code_hash, c.expires_at, c.attempts, c.send_count, c.created_at,
                  c.last_sent_at, c.verified_at, u.username, u.email, u.last_login_at
           FROM otp_challenges c JOIN users u ON u.id = c.user_id WHERE c.id = ?""",
        (challenge_id,),
    )
    if not rows:
        return None
    keys = ["id", "user_id", "purpose", "code_hash", "expires_at", "attempts", "send_count", "created_at",
            "last_sent_at", "verified_at", "username", "email", "last_login_at"]
    return dict(zip(keys, rows[0]))


async def _create_session(db, user_id: str, user_agent: str | None) -> tuple[str, object]:
    now, s = utcnow(), _cfg()
    token, expires = new_token(), utcnow() + timedelta(hours=s.session_ttl_hours)
    await db.execute(
        "INSERT INTO auth_sessions (token_hash, user_id, created_at, expires_at, last_seen_at, user_agent) VALUES (?, ?, ?, ?, ?, ?)",
        (hash_token(token), user_id, now, expires, now, (user_agent or "")[:255] or None),
    )
    await db.commit()
    return token, expires


async def _cleanup(db) -> None:
    """Drop expired sessions, old challenges and stale unverified accounts."""
    now = utcnow()
    await db.execute("DELETE FROM auth_sessions WHERE expires_at < ?", (now,))
    await db.execute("DELETE FROM otp_challenges WHERE created_at < ?", (now - timedelta(days=1),))
    await db.execute("DELETE FROM users WHERE email_verified = 0 AND created_at < ?", (now - UNVERIFIED_ACCOUNT_LIFETIME,))
    await db.commit()


async def _send_background_mail(to: str, builder, *args) -> None:
    """Welcome / notification emails: never block or break the request that triggered them."""
    s = _cfg()
    try:
        subject, text, html_body = builder(s.app_name, *args)
        if _mail().configured:
            await _mail().send(to, subject, text, html_body)
        elif s.auth_dev_log_otp:
            logger.warning("DEV MODE (SMTP not configured) - would email %s: %s", to, subject)
    except Exception as exc:
        logger.error("Could not send email to %s: %s", to, exc)


# --------------------------------------------------------------------- signup
@router.post("/signup")
async def signup(req: SignupRequest):
    username = req.username.strip()
    email = normalize_email(req.email)

    fields: dict[str, object] = {}
    if (p := username_problem(username)):
        fields["username"] = p
    if (p := email_problem(email)):
        fields["email"] = p
    problems = password_problems(req.password, username)
    if problems:
        fields["password"] = problems
    if req.password != req.confirm_password:
        fields["confirm_password"] = "Passwords do not match."
    if fields:
        raise _validation(fields)

    db = await get_db()
    try:
        await _cleanup(db)
        by_name = await db.execute_fetchall("SELECT id, email, email_verified FROM users WHERE username_lower = ?", (username.lower(),))
        by_mail = await db.execute_fetchall("SELECT id, username_lower, email_verified FROM users WHERE email = ?", (email,))

        if by_mail and by_mail[0][2]:
            raise _validation({"email": "An account with this email already exists. Try logging in instead."})
        if by_name and (by_name[0][2] or by_name[0][1] != email):
            raise _validation({"username": "This username is already taken."})

        password_hash = await asyncio.to_thread(hash_password, req.password)
        now = utcnow()
        if by_mail:       # same person retrying an unfinished signup: update their details
            user_id = by_mail[0][0]
            await db.execute(
                "UPDATE users SET username = ?, username_lower = ?, password_hash = ?, created_at = ? WHERE id = ?",
                (username, username.lower(), password_hash, now, user_id),
            )
        else:
            user_id = str(uuid.uuid4())
            await db.execute(
                "INSERT INTO users (id, username, username_lower, email, password_hash, email_verified, created_at) VALUES (?, ?, ?, ?, ?, 0, ?)",
                (user_id, username, username.lower(), email, password_hash, now),
            )
        await db.commit()
        challenge_id = await _new_challenge(db, user_id, email, username, "signup")
        return _challenge_response(challenge_id, "signup", email)
    finally:
        await db.close()


# ---------------------------------------------------------------------- login
@router.post("/login")
async def login(req: LoginRequest, request: Request):
    username = req.username.strip()
    db = await get_db()
    try:
        rows = await db.execute_fetchall(
            "SELECT id, username, email, password_hash, email_verified, failed_logins, locked_until FROM users WHERE username_lower = ?",
            (username.lower(),),
        )
        bad = _err(401, "INVALID_CREDENTIALS", "Invalid username or password.")
        if not rows:
            await asyncio.to_thread(dummy_verify, req.password)
            raise bad
        user_id, name, email, pw_hash, verified, failed, locked_until = rows[0]
        now = utcnow()
        if locked_until and locked_until > now:
            minutes = max(1, int((locked_until - now).total_seconds() // 60) + 1)
            raise _err(429, "ACCOUNT_LOCKED", f"Too many failed attempts. Try again in {minutes} minute(s).",
                       retry_after_seconds=int((locked_until - now).total_seconds()))

        ok = await asyncio.to_thread(verify_password, req.password, pw_hash)
        if not ok:
            failed += 1
            if failed >= MAX_FAILED_LOGINS:
                await db.execute("UPDATE users SET failed_logins = 0, locked_until = ? WHERE id = ?", (now + LOCK_DURATION, user_id))
            else:
                await db.execute("UPDATE users SET failed_logins = ? WHERE id = ?", (failed, user_id))
            await db.commit()
            raise bad

        await db.execute("UPDATE users SET failed_logins = 0, locked_until = NULL WHERE id = ?", (user_id,))
        await db.commit()
        if not verified:     # correct password but the email was never confirmed: finish that first
            challenge_id = await _new_challenge(db, user_id, email, name, "signup")
            return _challenge_response(challenge_id, "signup", email, next_step="verify_email")
        challenge_id = await _new_challenge(db, user_id, email, name, "login")
        return _challenge_response(challenge_id, "login", email)
    finally:
        await db.close()


# ------------------------------------------------------------- verify / resend
@router.post("/otp/verify")
async def verify_otp(req: VerifyRequest, request: Request, background_tasks: BackgroundTasks):
    otp = req.otp.strip()
    invalid = _err(400, "INVALID_OTP", "That code is not valid. Please check it or request a new one.")
    db = await get_db()
    try:
        ch = await _get_challenge(db, req.challenge_id)
        if not ch or ch["verified_at"] is not None:
            raise invalid
        now, s = utcnow(), _cfg()
        if now > ch["expires_at"]:
            raise _err(400, "OTP_EXPIRED", "This code has expired. Please request a new one.")
        if ch["attempts"] >= s.otp_max_attempts:
            raise _err(429, "TOO_MANY_ATTEMPTS", "Too many wrong attempts. Please request a new code.")

        await db.execute("UPDATE otp_challenges SET attempts = attempts + 1 WHERE id = ?", (ch["id"],))
        await db.commit()
        if not (otp.isdigit() and len(otp) == 6 and otp_matches(_secret(), ch["id"], otp, ch["code_hash"])):
            left = s.otp_max_attempts - ch["attempts"] - 1
            raise _err(400, "INVALID_OTP", "That code is not correct." + (f" {left} attempt(s) left." if left > 0 else " Please request a new code."),
                       attempts_left=max(0, left))

        # single use: only one request can flip verified_at
        used = await db.execute("UPDATE otp_challenges SET verified_at = ? WHERE id = ? AND verified_at IS NULL", (now, ch["id"]))
        await db.commit()
        if used.rowcount != 1:
            raise invalid

        purpose = ch["purpose"]
        if purpose == "signup":
            await db.execute("UPDATE users SET email_verified = 1 WHERE id = ?", (ch["user_id"],))
            await db.commit()
            return {"purpose": "signup", "status": "verified", "message": "Email verified. Your account is ready: please log in."}

        if purpose == "login":
            token, expires = await _create_session(db, ch["user_id"], request.headers.get("user-agent"))
            first_login = ch["last_login_at"] is None
            await db.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now, ch["user_id"]))
            await db.commit()
            if s.welcome_email_every_login or first_login:
                background_tasks.add_task(_send_background_mail, ch["email"], mail.welcome_email, ch["username"])
            return {
                "purpose": "login", "status": "ok", "token": token, "expires_at": expires.isoformat() + "Z",
                "user": {"id": ch["user_id"], "username": ch["username"], "email": ch["email"]},
            }

        # reset: hand out a short-lived token that allows choosing the new password
        reset_token = new_token()
        await db.execute(
            "UPDATE otp_challenges SET reset_token_hash = ?, reset_expires_at = ? WHERE id = ?",
            (hash_token(reset_token), now + RESET_TOKEN_LIFETIME, ch["id"]),
        )
        await db.commit()
        return {"purpose": "reset", "status": "verified", "reset_token": reset_token,
                "expires_in": int(RESET_TOKEN_LIFETIME.total_seconds())}
    finally:
        await db.close()


@router.post("/otp/resend")
async def resend_otp(req: ResendRequest):
    db = await get_db()
    try:
        ch = await _get_challenge(db, req.challenge_id)
        if not ch or ch["verified_at"] is not None:
            raise _err(400, "INVALID_OTP", "This verification is no longer active. Please start again.")
        now, s = utcnow(), _cfg()
        if now - ch["created_at"] > CHALLENGE_LIFETIME:
            raise _err(400, "CHALLENGE_EXPIRED", "This verification has timed out. Please start again.")
        if ch["send_count"] >= s.otp_max_sends:
            raise _err(429, "TOO_MANY_CODES", "Too many codes were requested. Please start again in a few minutes.")
        wait = s.otp_resend_cooldown_seconds - (now - ch["last_sent_at"]).total_seconds()
        if wait > 0:
            raise _err(429, "RESEND_TOO_SOON", f"Please wait {int(wait) + 1} second(s) before requesting another code.",
                       retry_after_seconds=int(wait) + 1)

        otp = generate_otp()
        await db.execute(
            """UPDATE otp_challenges SET code_hash = ?, expires_at = ?, attempts = 0, send_count = send_count + 1, last_sent_at = ?
               WHERE id = ?""",
            (hash_otp(_secret(), ch["id"], otp), now + timedelta(seconds=s.otp_ttl_seconds), now, ch["id"]),
        )
        await db.commit()
        await _send_otp_email(ch["email"], ch["username"], ch["purpose"], otp)
        return _challenge_response(ch["id"], ch["purpose"], ch["email"])
    finally:
        await db.close()


# ------------------------------------------------------------- password reset
@router.post("/password/forgot")
async def forgot_password(req: ForgotRequest):
    email = normalize_email(req.email)
    if (p := email_problem(email)):
        raise _validation({"email": p})
    db = await get_db()
    try:
        rows = await db.execute_fetchall("SELECT id, username FROM users WHERE email = ? AND email_verified = 1", (email,))
        if not rows:
            # Same answer as for a real account, so nobody can probe which emails are registered.
            return _challenge_response(str(uuid.uuid4()), "reset", email)
        user_id, username = rows[0]
        open_row = await db.execute_fetchall(
            "SELECT last_sent_at FROM otp_challenges WHERE user_id = ? AND purpose = 'reset' AND verified_at IS NULL", (user_id,))
        if open_row:
            wait = _cfg().otp_resend_cooldown_seconds - (utcnow() - open_row[0][0]).total_seconds()
            if wait > 0:
                raise _err(429, "RESEND_TOO_SOON", f"Please wait {int(wait) + 1} second(s) before requesting another code.",
                           retry_after_seconds=int(wait) + 1)
        challenge_id = await _new_challenge(db, user_id, email, username, "reset")
        return _challenge_response(challenge_id, "reset", email)
    finally:
        await db.close()


@router.post("/password/reset")
async def reset_password(req: ResetRequest, background_tasks: BackgroundTasks):
    db = await get_db()
    try:
        now = utcnow()
        rows = await db.execute_fetchall(
            """SELECT c.id, c.user_id, u.username, u.email FROM otp_challenges c JOIN users u ON u.id = c.user_id
               WHERE c.reset_token_hash = ? AND c.purpose = 'reset' AND c.verified_at IS NOT NULL
                 AND c.reset_used_at IS NULL AND c.reset_expires_at > ?""",
            (hash_token(req.reset_token), now),
        )
        if not rows:
            raise _err(400, "RESET_EXPIRED", "This reset link has expired. Please start the password reset again.")
        challenge_id, user_id, username, email = rows[0]

        fields: dict[str, object] = {}
        problems = password_problems(req.new_password, username)
        if problems:
            fields["password"] = problems
        if req.new_password != req.confirm_password:
            fields["confirm_password"] = "Passwords do not match."
        if fields:
            raise _validation(fields)

        password_hash = await asyncio.to_thread(hash_password, req.new_password)
        used = await db.execute("UPDATE otp_challenges SET reset_used_at = ? WHERE id = ? AND reset_used_at IS NULL", (now, challenge_id))
        if used.rowcount != 1:
            raise _err(400, "RESET_EXPIRED", "This reset link has expired. Please start the password reset again.")
        await db.execute("UPDATE users SET password_hash = ?, failed_logins = 0, locked_until = NULL WHERE id = ?", (password_hash, user_id))
        await db.execute("DELETE FROM auth_sessions WHERE user_id = ?", (user_id,))     # log out everywhere
        await db.commit()
        background_tasks.add_task(_send_background_mail, email, mail.password_changed_email, username)
        return {"status": "ok", "message": "Your password was changed. Please log in."}
    finally:
        await db.close()


@router.get("/password-rules")
async def password_rules():
    """The password rules, so the web form and the server always agree."""
    return {"rules": [{"id": rid, "text": text} for rid, text in PASSWORD_RULES]}


# ------------------------------------------------------------ session / profile
@router.get("/me")
async def me(user: dict = Depends(current_user)):
    return {"id": user["id"], "username": user["username"], "email": user["email"]}


@router.post("/logout", status_code=204)
async def logout(user: dict = Depends(current_user)):
    db = await get_db()
    try:
        await db.execute("DELETE FROM auth_sessions WHERE token_hash = ?", (user["token_hash"],))
        await db.commit()
    finally:
        await db.close()
    return Response(status_code=204)
