"""Password rules, hashing, OTP codes, tokens."""

import pytest

from app.config import Settings, load_settings
from app.lib import security as sec
from app.lib.mailer import otp_email, welcome_email


# ------------------------------------------------------------ password rules
@pytest.mark.parametrize("password,ok", [
    ("Abcdef1!", True),            # exactly 8 characters, all rules met
    ("Meeting#2026", True),
    ("Abcde1!", False),            # 7 characters
    ("abcdefg1!", False),          # no uppercase
    ("ABCDEFG1!", False),          # no lowercase
    ("Abcdefgh!", False),          # no number
    ("Abcdefg12", False),          # no symbol
    ("Abc def1 2", False),         # a space is not a symbol
    ("A1!" + "a" * 126, False),    # 129 characters: too long
])
def test_password_rules(password, ok):
    assert (sec.password_problems(password) == []) is ok


def test_each_failed_rule_gets_a_message():
    assert sec.password_problems("abc") == [
        "At least 8 characters", "One uppercase letter (A-Z)", "One number (0-9)", "One symbol (for example ! @ # $ %)"]


def test_password_must_not_contain_username():
    assert "Must not contain your username" in sec.password_problems("Priya#2026x", "priya")
    assert sec.password_problems("Secret#2026x", "priya") == []


def test_username_and_email_validation():
    for good in ("amit", "Amit_K.7", "a-b"):
        assert sec.username_problem(good) is None
    for bad in ("ab", "x" * 31, "has space", "नमस्ते", "a@b"):
        assert sec.username_problem(bad)
    assert sec.email_problem("amit.k+test@mail.example.co") is None
    for bad in ("nope", "a@b", "a b@c.com", "@x.com", "a@.com"):
        assert sec.email_problem(bad)
    assert sec.normalize_email("  Amit@Example.COM ") == "amit@example.com"


# ----------------------------------------------------------------- hashing
def test_password_hash_is_salted_verifiable_and_never_plain():
    h1, h2 = sec.hash_password("Secret#2026"), sec.hash_password("Secret#2026")
    assert h1 != h2 and h1.startswith("scrypt$") and "Secret" not in h1
    assert sec.verify_password("Secret#2026", h1) and sec.verify_password("Secret#2026", h2)
    assert not sec.verify_password("secret#2026", h1)
    assert not sec.verify_password("x", "garbage") and not sec.verify_password("x", "")


def test_unicode_password_works():
    h = sec.hash_password("पासवर्ड#2026")
    assert sec.verify_password("पासवर्ड#2026", h) and not sec.verify_password("पासवर्ड#2027", h)


# --------------------------------------------------------------------- OTP
def test_otp_is_six_digits_with_leading_zeros(monkeypatch):
    for _ in range(200):
        otp = sec.generate_otp()
        assert len(otp) == 6 and otp.isdigit()
    monkeypatch.setattr(sec.secrets, "randbelow", lambda n: 5)
    assert sec.generate_otp() == "000005"


def test_otp_hash_is_bound_to_challenge_and_secret():
    h = sec.hash_otp("secret", "challenge-1", "658907")
    assert "658907" not in h and len(h) == 64
    assert sec.otp_matches("secret", "challenge-1", "658907", h)
    assert not sec.otp_matches("secret", "challenge-1", "658908", h)
    assert not sec.otp_matches("secret", "challenge-2", "658907", h)     # same code, other challenge
    assert not sec.otp_matches("other-secret", "challenge-1", "658907", h)


def test_tokens_and_masking():
    a, b = sec.new_token(), sec.new_token()
    assert a != b and len(a) >= 40
    assert sec.hash_token(a) != a and sec.hash_token(a) == sec.hash_token(a)
    assert sec.mask_email("amit.kumar@gmail.com") == "am********@gmail.com"
    assert sec.mask_email("ab@x.com").startswith("ab***@")


# ---------------------------------------------------------------- settings
def test_otp_defaults_match_the_requirement(monkeypatch):
    for key in ("OTP_TTL_SECONDS", "OTP_RESEND_COOLDOWN_SECONDS"):
        monkeypatch.delenv(key, raising=False)
    s = load_settings()
    assert s.otp_ttl_seconds == 30 and s.otp_max_attempts == 5
    assert Settings(huggingface_token="", google_api_key="", audio_storage_path=".", max_upload_bytes=1,
                    low_confidence_threshold=0.5, whisper_model_size="small", allowed_origins=[]).otp_ttl_seconds == 30


def test_email_templates_contain_the_code_and_the_name():
    subject, text, html = otp_email("Meeting Intelligence", "login", "658907", 30)
    assert "658907" in subject and "658907" in text and "30 seconds" in text
    assert all(f">{d}<" in html for d in "658907")                 # one box per digit
    subject, text, html = welcome_email("Meeting Intelligence", "Priya <b>")
    assert "Priya" in subject and "&lt;b&gt;" in html and "<b>" not in html.split("Welcome back, ")[1][:20]
