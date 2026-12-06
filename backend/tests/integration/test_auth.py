"""Signup / login / reset with email OTPs, sessions, and per-user data isolation (real MySQL)."""

from __future__ import annotations

import asyncio
import logging
import re
from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.database import get_db
from app.main import app
from app.routers import auth, conversations
from tests.conftest import create_test_user, prepare_test_database
from tests.fixtures.mock_services import (
    MockDiarizationService,
    MockSummarizationService,
    MockTranscriptionService,
)
from tests.integration.test_create_conversation import _make_wav_bytes

PASSWORD = "Secret#2026"


class FakeMailer:
    """Captures emails instead of sending them."""

    configured = True

    def __init__(self):
        self.sent: list[dict] = []
        self.fail = False

    async def send(self, to, subject, text, html_body=None):
        if self.fail:
            raise RuntimeError("smtp is down")
        self.sent.append({"to": to, "subject": subject, "text": text, "html": html_body})

    def otps(self, to=None) -> list[str]:
        return [m.group(1) for s in self.sent if (to is None or s["to"] == to)
                if (m := re.search(r"Your code: (\d{6})", s["text"]))]

    @property
    def last_otp(self) -> str:
        return self.otps()[-1]

    def subjects(self, to=None) -> list[str]:
        return [s["subject"] for s in self.sent if to is None or s["to"] == to]


@asynccontextmanager
async def auth_api(tmp_path, mailer=None, **kw):
    await prepare_test_database()
    audio = tmp_path / "audio_files"
    audio.mkdir(exist_ok=True)
    kw.setdefault("otp_resend_cooldown_seconds", 0)
    settings = Settings(
        huggingface_token="", google_api_key="", audio_storage_path=audio, max_upload_bytes=104857600,
        low_confidence_threshold=0.5, whisper_model_size="small", allowed_origins=["http://localhost:3000"],
        auth_secret_key="test-secret", **kw,
    )
    mailer = mailer if mailer is not None else FakeMailer()
    auth.configure_auth(settings, mailer)
    conversations.configure(settings, MockTranscriptionService(), MockDiarizationService(), MockSummarizationService())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c, mailer


async def signup(c, username="priya", email="priya@example.com", password=PASSWORD, confirm=None):
    return await c.post("/auth/signup", json={"username": username, "email": email, "password": password,
                                              "confirm_password": confirm if confirm is not None else password})


async def verify(c, challenge_id, otp):
    return await c.post("/auth/otp/verify", json={"challenge_id": challenge_id, "otp": otp})


async def register(c, mailer, username="priya", email="priya@example.com", password=PASSWORD):
    r = await signup(c, username, email, password)
    assert r.status_code == 200, r.text
    v = await verify(c, r.json()["challenge_id"], mailer.last_otp)
    assert v.status_code == 200 and v.json()["status"] == "verified", v.text


async def login(c, mailer, username="priya", password=PASSWORD):
    """Full login: password step, then the emailed OTP. Returns the verify response."""
    r = await c.post("/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    assert r.json()["next"] == "otp"
    return await verify(c, r.json()["challenge_id"], mailer.last_otp)


async def rows(sql, params=()):
    db = await get_db()
    try:
        return await db.execute_fetchall(sql, params)
    finally:
        await db.close()


# =================================================================== signup
async def test_signup_sends_otp_then_verification_activates_the_account(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        r = await signup(c)
        body = r.json()
        assert r.status_code == 200 and body["next"] == "otp" and body["purpose"] == "signup"
        assert body["expires_in"] == 30 and body["email_masked"] == "pr***@example.com"
        assert mailer.sent[0]["to"] == "priya@example.com" and len(mailer.last_otp) == 6

        user = (await rows("SELECT username, email, password_hash, email_verified FROM users"))[0]
        assert user[:2] == ("priya", "priya@example.com") and user[3] == 0
        assert "Secret" not in user[2] and user[2].startswith("scrypt$")        # only a hash is stored
        assert "658907" not in str(await rows("SELECT code_hash FROM otp_challenges"))

        v = await verify(c, body["challenge_id"], mailer.last_otp)
        assert v.json()["status"] == "verified"
        assert (await rows("SELECT email_verified FROM users"))[0][0] == 1


async def test_signup_validation_messages(tmp_path):
    async with auth_api(tmp_path) as (c, _):
        r = await signup(c, username="a", email="nope", password="weak", confirm="other")
        fields = r.json()["detail"]["fields"]
        assert r.status_code == 400 and r.json()["detail"]["error"] == "VALIDATION_ERROR"
        assert set(fields) == {"username", "email", "password", "confirm_password"}
        assert "At least 8 characters" in fields["password"] and "One symbol (for example ! @ # $ %)" in fields["password"]
        assert fields["confirm_password"] == "Passwords do not match."
        assert (await rows("SELECT COUNT(*) FROM users"))[0][0] == 0


async def test_duplicates_are_rejected_but_unfinished_signup_can_be_retried(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        first = await signup(c)                                   # started, never verified
        again = await signup(c, password="Another#2027")          # same person tries again
        assert again.status_code == 200 and len(mailer.otps()) == 2
        old = await verify(c, first.json()["challenge_id"], mailer.otps()[0])
        assert old.status_code == 400                             # the first challenge was replaced
        assert (await verify(c, again.json()["challenge_id"], mailer.last_otp)).status_code == 200

        taken_email = await signup(c, username="other")
        taken_name = await signup(c, email="other@example.com")
        assert taken_email.json()["detail"]["fields"]["email"].startswith("An account with this email already exists")
        assert taken_name.json()["detail"]["fields"]["username"] == "This username is already taken."
        assert (await signup(c, username="PRIYA", email="x@example.com")).status_code == 400   # case-insensitive


async def test_login_with_the_password_set_on_the_retry(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await signup(c)
        r = await signup(c, password="Another#2027")
        await verify(c, r.json()["challenge_id"], mailer.last_otp)
        assert (await login(c, mailer, password="Another#2027")).status_code == 200


# ==================================================================== login
async def test_login_needs_the_otp_then_returns_a_session_and_sends_welcome_mail(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await register(c, mailer)
        step1 = await c.post("/auth/login", json={"username": "priya", "password": PASSWORD})
        assert step1.json()["next"] == "otp" and "token" not in step1.json()      # no access yet
        assert (await c.get("/auth/me")).status_code == 401

        v = await verify(c, step1.json()["challenge_id"], mailer.last_otp)
        body = v.json()
        assert body["status"] == "ok" and body["user"]["username"] == "priya" and len(body["token"]) > 30

        me = await c.get("/auth/me", headers={"Authorization": f"Bearer {body['token']}"})
        assert me.json() == {"id": body["user"]["id"], "username": "priya", "email": "priya@example.com"}
        assert "Welcome back to Meeting Intelligence, priya!" in mailer.subjects("priya@example.com")
        assert (await rows("SELECT last_login_at FROM users"))[0][0] is not None


async def test_welcome_mail_every_login_by_default_or_only_the_first_time(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await register(c, mailer)
        await login(c, mailer)
        await login(c, mailer)
        assert sum("Welcome back" in s for s in mailer.subjects()) == 2

    async with auth_api(tmp_path, welcome_email_every_login=False) as (c, mailer):
        await register(c, mailer)
        await login(c, mailer)
        await login(c, mailer)
        assert sum("Welcome back" in s for s in mailer.subjects()) == 1


async def test_wrong_credentials_give_one_generic_message(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await register(c, mailer)
        wrong_pw = await c.post("/auth/login", json={"username": "priya", "password": "Wrong#2026"})
        unknown = await c.post("/auth/login", json={"username": "nobody", "password": PASSWORD})
        assert wrong_pw.status_code == unknown.status_code == 401
        assert wrong_pw.json()["detail"] == unknown.json()["detail"]
        assert len(mailer.otps()) == 1                                           # no OTP for bad passwords


async def test_account_locks_after_five_wrong_passwords(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await register(c, mailer)
        for _ in range(5):
            assert (await c.post("/auth/login", json={"username": "priya", "password": "Wrong#2026"})).status_code == 401
        locked = await c.post("/auth/login", json={"username": "priya", "password": PASSWORD})   # even the right one
        assert locked.status_code == 429 and locked.json()["detail"]["error"] == "ACCOUNT_LOCKED"


async def test_login_is_case_insensitive_on_username(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await register(c, mailer, username="Priya")
        assert (await login(c, mailer, username="pRIYA")).json()["user"]["username"] == "Priya"   # shown as signed up


async def test_login_before_email_verification_goes_to_verify_email(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await signup(c)                                          # never verified
        r = await c.post("/auth/login", json={"username": "priya", "password": PASSWORD})
        assert r.json()["next"] == "verify_email" and r.json()["purpose"] == "signup"
        assert (await verify(c, r.json()["challenge_id"], mailer.last_otp)).json()["status"] == "verified"
        assert (await login(c, mailer)).status_code == 200


async def test_logout_and_expired_session(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await register(c, mailer)
        token = (await login(c, mailer)).json()["token"]
        h = {"Authorization": f"Bearer {token}"}
        assert (await c.get("/auth/me", headers=h)).status_code == 200
        assert (await c.post("/auth/logout", headers=h)).status_code == 204
        assert (await c.get("/auth/me", headers=h)).status_code == 401

        token = (await login(c, mailer)).json()["token"]
        h = {"Authorization": f"Bearer {token}"}
        db = await get_db()
        await db.execute("UPDATE auth_sessions SET expires_at = '2000-01-01 00:00:00'")
        await db.commit()
        await db.close()
        assert (await c.get("/auth/me", headers=h)).status_code == 401


# ===================================================================== OTP
async def test_otp_expires_after_the_configured_time(tmp_path):
    async with auth_api(tmp_path, otp_ttl_seconds=1) as (c, mailer):
        r = await signup(c)
        await asyncio.sleep(1.3)
        late = await verify(c, r.json()["challenge_id"], mailer.last_otp)
        assert late.status_code == 400 and late.json()["detail"]["error"] == "OTP_EXPIRED"
        again = await c.post("/auth/otp/resend", json={"challenge_id": r.json()["challenge_id"]})
        assert again.status_code == 200
        assert (await verify(c, r.json()["challenge_id"], mailer.last_otp)).status_code == 200


async def test_otp_is_valid_for_30_seconds_by_default(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await signup(c)
        expires, sent = (await rows("SELECT expires_at, created_at FROM otp_challenges"))[0]
        assert (expires - sent).total_seconds() == 30


async def test_wrong_codes_are_limited_and_a_resend_starts_fresh(tmp_path):
    async with auth_api(tmp_path, otp_max_attempts=3) as (c, mailer):
        r = await signup(c)
        cid, real = r.json()["challenge_id"], mailer.last_otp
        wrong = "000000" if real != "000000" else "111111"
        left = [(await verify(c, cid, wrong)).json()["detail"].get("attempts_left") for _ in range(3)]
        assert left == [2, 1, 0]
        blocked = await verify(c, cid, real)                       # even the right code is now refused
        assert blocked.status_code == 429 and blocked.json()["detail"]["error"] == "TOO_MANY_ATTEMPTS"
        await c.post("/auth/otp/resend", json={"challenge_id": cid})
        assert (await verify(c, cid, mailer.last_otp)).status_code == 200


@pytest.mark.parametrize("bad", ["12345", "1234567", "abcdef", "12 456", "", "٣٣٣٣٣٣"])
async def test_malformed_codes_are_rejected(tmp_path, bad):
    async with auth_api(tmp_path) as (c, _):
        r = await signup(c)
        assert (await verify(c, r.json()["challenge_id"], bad)).status_code == 400


async def test_a_code_works_once_only(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await register(c, mailer)
        step = await c.post("/auth/login", json={"username": "priya", "password": PASSWORD})
        otp = mailer.last_otp
        assert (await verify(c, step.json()["challenge_id"], otp)).status_code == 200
        assert (await verify(c, step.json()["challenge_id"], otp)).status_code == 400


async def test_unknown_challenge_is_rejected(tmp_path):
    async with auth_api(tmp_path) as (c, _):
        assert (await verify(c, "not-a-challenge", "123456")).status_code == 400
        assert (await c.post("/auth/otp/resend", json={"challenge_id": "nope"})).status_code == 400


async def test_resend_replaces_the_old_code(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        r = await signup(c)
        cid, old = r.json()["challenge_id"], mailer.last_otp
        resent = await c.post("/auth/otp/resend", json={"challenge_id": cid})
        assert resent.status_code == 200 and resent.json()["challenge_id"] == cid
        new = mailer.last_otp
        assert len(mailer.otps()) == 2
        if new != old:                                                   # (a repeat is a 1-in-a-million chance)
            assert (await verify(c, cid, old)).status_code == 400
        assert (await verify(c, cid, new)).status_code == 200


async def test_resend_cooldown_and_send_limit(tmp_path):
    async with auth_api(tmp_path, otp_resend_cooldown_seconds=5) as (c, mailer):
        r = await signup(c)
        too_soon = await c.post("/auth/otp/resend", json={"challenge_id": r.json()["challenge_id"]})
        assert too_soon.status_code == 429 and too_soon.json()["detail"]["error"] == "RESEND_TOO_SOON"
        assert 1 <= too_soon.json()["detail"]["retry_after_seconds"] <= 6
        assert len(mailer.otps()) == 1                                  # nothing was sent

    async with auth_api(tmp_path, otp_max_sends=3) as (c, mailer):
        cid = (await signup(c)).json()["challenge_id"]
        assert (await c.post("/auth/otp/resend", json={"challenge_id": cid})).status_code == 200
        assert (await c.post("/auth/otp/resend", json={"challenge_id": cid})).status_code == 200
        capped = await c.post("/auth/otp/resend", json={"challenge_id": cid})
        assert capped.status_code == 429 and capped.json()["detail"]["error"] == "TOO_MANY_CODES"


# ================================================================== SMTP
async def test_failed_email_is_reported_and_no_code_is_left_behind(tmp_path):
    mailer = FakeMailer()
    async with auth_api(tmp_path, mailer=mailer) as (c, _):
        mailer.fail = True
        r = await signup(c)
        assert r.status_code == 502 and r.json()["detail"]["error"] == "EMAIL_SEND_FAILED"
        assert (await rows("SELECT COUNT(*) FROM otp_challenges"))[0][0] == 0


async def test_smtp_not_configured(tmp_path, caplog):
    from app.lib.mailer import Mailer

    async def run(**kw):
        await prepare_test_database()
        settings = Settings(huggingface_token="", google_api_key="", audio_storage_path=tmp_path, max_upload_bytes=1,
                            low_confidence_threshold=0.5, whisper_model_size="small", allowed_origins=[],
                            auth_secret_key="k", **kw)
        auth.configure_auth(settings, Mailer(settings))
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
            return await signup(c)

    r = await run()
    assert r.status_code == 503 and r.json()["detail"]["error"] == "EMAIL_NOT_CONFIGURED"
    assert (await rows("SELECT COUNT(*) FROM otp_challenges"))[0][0] == 0

    with caplog.at_level(logging.WARNING):
        r = await run(auth_dev_log_otp=True)                      # explicit developer switch
    assert r.status_code == 200 and re.search(r"DEV MODE .* OTP for priya@example.com \[signup\]: \d{6}", caplog.text)


# ============================================================ password reset
async def test_reset_password_end_to_end(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await register(c, mailer)
        old_token = (await login(c, mailer)).json()["token"]

        f = await c.post("/auth/password/forgot", json={"email": "PRIYA@example.com"})
        assert f.status_code == 200 and f.json()["purpose"] == "reset" and f.json()["expires_in"] == 30
        otp = mailer.last_otp
        v = await verify(c, f.json()["challenge_id"], otp)
        token = v.json()["reset_token"]
        assert v.json()["status"] == "verified"

        weak = await c.post("/auth/password/reset", json={"reset_token": token, "new_password": "weak", "confirm_password": "weak"})
        mismatch = await c.post("/auth/password/reset", json={"reset_token": token, "new_password": "Brand#New2027", "confirm_password": "x"})
        assert "password" in weak.json()["detail"]["fields"] and "confirm_password" in mismatch.json()["detail"]["fields"]

        ok = await c.post("/auth/password/reset", json={"reset_token": token, "new_password": "Brand#New2027", "confirm_password": "Brand#New2027"})
        assert ok.status_code == 200
        assert (await c.get("/auth/me", headers={"Authorization": f"Bearer {old_token}"})).status_code == 401   # logged out everywhere
        assert "Your Meeting Intelligence password was changed" in mailer.subjects("priya@example.com")

        again = await c.post("/auth/password/reset", json={"reset_token": token, "new_password": "Third#Pass2028", "confirm_password": "Third#Pass2028"})
        assert again.status_code == 400 and again.json()["detail"]["error"] == "RESET_EXPIRED"      # single use
        assert (await c.post("/auth/login", json={"username": "priya", "password": PASSWORD})).status_code == 401
        assert (await login(c, mailer, password="Brand#New2027")).status_code == 200


async def test_forgot_password_does_not_reveal_whether_an_email_exists(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await register(c, mailer)
        sent_before = len(mailer.sent)
        real = await c.post("/auth/password/forgot", json={"email": "priya@example.com"})
        ghost = await c.post("/auth/password/forgot", json={"email": "ghost@example.com"})
        assert real.status_code == ghost.status_code == 200
        assert set(real.json()) == set(ghost.json())                       # same shape
        assert len(mailer.sent) == sent_before + 1                          # but only the real one got mail
        assert (await verify(c, ghost.json()["challenge_id"], "123456")).status_code == 400
        assert (await c.post("/auth/password/forgot", json={"email": "bad"})).status_code == 400


async def test_forgot_password_for_unverified_account_sends_nothing(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await signup(c)
        n = len(mailer.sent)
        assert (await c.post("/auth/password/forgot", json={"email": "priya@example.com"})).status_code == 200
        assert len(mailer.sent) == n


async def test_reset_needs_a_verified_otp_first(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await register(c, mailer)
        f = await c.post("/auth/password/forgot", json={"email": "priya@example.com"})
        r = await c.post("/auth/password/reset", json={"reset_token": f.json()["challenge_id"], "new_password": "Brand#New2027", "confirm_password": "Brand#New2027"})
        assert r.status_code == 400                                         # a challenge id is not a reset token
        assert (await c.post("/auth/password/reset", json={"reset_token": "x", "new_password": "A#b2cdefg", "confirm_password": "A#b2cdefg"})).status_code == 400


async def test_reset_otp_cannot_be_used_to_log_in(tmp_path):
    async with auth_api(tmp_path) as (c, mailer):
        await register(c, mailer)
        f = await c.post("/auth/password/forgot", json={"email": "priya@example.com"})
        v = await verify(c, f.json()["challenge_id"], mailer.last_otp)
        assert "token" not in v.json()                                      # only a reset token, never a session


# =========================================================== access control
@pytest.mark.parametrize("method,path", [
    ("GET", "/conversations"), ("POST", "/conversations"), ("GET", "/conversations/abc"),
    ("DELETE", "/conversations/abc"), ("POST", "/conversations/abc/process"), ("GET", "/conversations/abc/audio"),
    ("GET", "/conversations/abc/chat"), ("POST", "/conversations/abc/email"), ("GET", "/auth/me"), ("POST", "/auth/logout"),
])
async def test_everything_needs_a_login(tmp_path, method, path):
    async with auth_api(tmp_path) as (c, _):
        assert (await c.request(method, path)).status_code == 401
        bad = await c.request(method, path, headers={"Authorization": "Bearer not-a-real-token"})
        assert bad.status_code == 401 and bad.json()["detail"]["error"] == "UNAUTHORIZED"


async def test_public_endpoints_stay_public(tmp_path):
    async with auth_api(tmp_path) as (c, _):
        assert (await c.get("/languages")).status_code == 200
        assert (await c.get("/auth/password-rules")).json()["rules"][0] == {"id": "length", "text": "At least 8 characters"}
        assert (await c.post("/auth/login", json={"username": "x", "password": "y"})).json()["detail"]["error"] == "INVALID_CREDENTIALS"


async def test_token_in_the_url_works_for_gets_only(tmp_path):
    """<audio> elements cannot send headers, so GET accepts ?access_token=."""
    async with auth_api(tmp_path) as (c, _):
        user = await create_test_user()
        assert (await c.get(f"/auth/me?access_token={user['token']}")).status_code == 200
        assert (await c.post(f"/auth/logout?access_token={user['token']}")).status_code == 401


async def test_users_only_see_and_touch_their_own_meetings(tmp_path):
    async with auth_api(tmp_path) as (c, _):
        a, b = await create_test_user("alice"), await create_test_user("bob")
        wav = ("m.wav", _make_wav_bytes(), "audio/wav")
        cid = (await c.post("/conversations", files={"audio_file": wav}, headers=a["headers"])).json()["id"]
        assert (await c.post("/conversations", files={"audio_file": wav}, headers=b["headers"])).status_code == 201

        mine = (await c.get("/conversations", headers=a["headers"])).json()["items"]
        theirs = (await c.get("/conversations", headers=b["headers"])).json()["items"]
        assert [i["id"] for i in mine] == [cid] and cid not in [i["id"] for i in theirs]
        assert (await rows("SELECT user_id FROM conversations WHERE id = ?", (cid,)))[0][0] == a["id"]

        for method, path, kw in [
            ("GET", f"/conversations/{cid}", {}), ("DELETE", f"/conversations/{cid}", {}),
            ("POST", f"/conversations/{cid}/process", {}), ("GET", f"/conversations/{cid}/audio", {}),
            ("GET", f"/conversations/{cid}/export?format=text", {}), ("GET", f"/conversations/{cid}/chat", {}),
            ("POST", f"/conversations/{cid}/chat", {"json": {"message": "hi"}}),
            ("POST", f"/conversations/{cid}/email", {"json": {}}),
            ("POST", f"/conversations/{cid}/summary/translate", {"json": {"language": "hi"}}),
            ("POST", f"/conversations/{cid}/redetect-speakers", {}),
        ]:
            r = await c.request(method, path, headers=b["headers"], **kw)
            assert r.status_code == 404, f"{method} {path} -> {r.status_code}"       # same as "does not exist"

        assert (await c.get(f"/conversations/{cid}", headers=a["headers"])).status_code == 200   # still the owner's


async def test_deleting_a_user_removes_their_meetings_and_sessions(tmp_path):
    async with auth_api(tmp_path) as (c, _):
        a = await create_test_user("alice")
        await c.post("/conversations", files={"audio_file": ("m.wav", _make_wav_bytes(), "audio/wav")}, headers=a["headers"])
        db = await get_db()
        await db.execute("DELETE FROM users WHERE id = ?", (a["id"],))
        await db.commit()
        await db.close()
        for table in ("conversations", "auth_sessions"):
            assert (await rows(f"SELECT COUNT(*) FROM {table}"))[0][0] == 0
