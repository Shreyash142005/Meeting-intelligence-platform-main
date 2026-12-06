"""Configuration module — loads .env and exposes typed config values."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the backend root directory
_env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_env_path)

DEFAULT_MAX_UPLOAD_BYTES = 104857600  # 100 MiB


@dataclass(frozen=True)
class Settings:
    """Immutable application configuration."""

    huggingface_token: str
    google_api_key: str
    audio_storage_path: Path
    max_upload_bytes: int
    low_confidence_threshold: float
    whisper_model_size: str
    allowed_origins: list[str]
    # --- speed tuning (all optional; defaults keep old tests/configs working) ---
    whisper_device: str = "auto"          # auto | cpu | cuda
    whisper_compute_type: str = "auto"    # auto | int8 | float16 | int8_float16
    whisper_batch_size: int = 16          # chunks decoded in parallel
    whisper_beam_size: int = 1            # 1 = greedy (fastest); 5 = old default
    long_audio_minutes: int = 20          # above this, use the "long audio" model
    long_audio_model_size: str = ""       # e.g. "base"; "" = same as whisper_model_size
    cpu_threads: int = 0                  # 0 = auto (all cores)
    gemini_model: str = "gemini-2.5-flash"
    parallel_steps: str = "auto"          # auto | true | false  (auto = sequential on GPUs < 8 GB)
    whisper_language: str = ""            # e.g. "en" skips language detection (saves ~10 s)
    non_english_model_size: str = "medium"  # used for Hindi/Marathi/Gujarati/etc. ("small" is weak there)
    audio_normalize: bool = True           # even out loud/quiet speakers before processing
    summary_language: str = "auto"         # auto = same language as the meeting, or a code like "en"
    unclear_logprob: float = -1.0          # segments below this Whisper score are flagged as unclear
    # --- MySQL ---
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = ""
    mysql_database: str = "meeting_intel"
    # --- SMTP (sends OTP and welcome emails) ---
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_from: str = ""                    # defaults to smtp_username
    smtp_security: str = "starttls"        # starttls (port 587) | ssl (port 465) | none
    # --- Login / OTP ---
    app_name: str = "Meeting Intelligence"
    auth_secret_key: str = ""              # signs OTP hashes; set a long random string
    otp_ttl_seconds: int = 30              # every OTP is valid for this long
    otp_resend_cooldown_seconds: int = 10  # earliest the "Resend OTP" button works
    otp_max_attempts: int = 5              # wrong tries per code
    otp_max_sends: int = 5                 # codes per verification (first + resends)
    session_ttl_hours: int = 168           # stay logged in for 7 days
    auth_dev_log_otp: bool = False         # DEV ONLY: print OTPs in the server log when SMTP is not set up
    welcome_email_every_login: bool = True
    diarization_fallback: bool = True     # keep transcript (single speaker) if diarization is unavailable


def load_settings() -> Settings:
    """Read environment variables and return a frozen Settings instance."""
    return Settings(
        huggingface_token=os.getenv("HUGGINGFACE_TOKEN", ""),
        google_api_key=os.getenv("GOOGLE_API_KEY", ""),
        audio_storage_path=Path(os.getenv("AUDIO_STORAGE_PATH", "./audio_files")),
        max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES))),
        low_confidence_threshold=float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.5")),
        whisper_model_size=os.getenv("WHISPER_MODEL_SIZE", "small"),
        allowed_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(","),
        whisper_device=os.getenv("WHISPER_DEVICE", "auto"),
        whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "auto"),
        whisper_batch_size=int(os.getenv("WHISPER_BATCH_SIZE", "16")),
        whisper_beam_size=int(os.getenv("WHISPER_BEAM_SIZE", "1")),
        long_audio_minutes=int(os.getenv("LONG_AUDIO_MINUTES", "20")),
        long_audio_model_size=os.getenv("LONG_AUDIO_MODEL_SIZE", ""),
        cpu_threads=int(os.getenv("CPU_THREADS", "0")),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        parallel_steps=os.getenv("PARALLEL_STEPS", "auto"),
        whisper_language=os.getenv("WHISPER_LANGUAGE", ""),
        non_english_model_size=os.getenv("WHISPER_MODEL_SIZE_NON_ENGLISH", "medium"),
        audio_normalize=os.getenv("AUDIO_NORMALIZE", "true").lower() in ("1", "true", "yes"),
        summary_language=os.getenv("SUMMARY_LANGUAGE", "auto"),
        unclear_logprob=float(os.getenv("UNCLEAR_LOGPROB", "-1.0")),
        mysql_host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        mysql_port=int(os.getenv("MYSQL_PORT", "3306")),
        mysql_user=os.getenv("MYSQL_USER", "root"),
        mysql_password=os.getenv("MYSQL_PASSWORD", ""),
        mysql_database=os.getenv("MYSQL_DATABASE", "meeting_intel"),
        smtp_host=os.getenv("SMTP_HOST", ""),
        smtp_port=int(os.getenv("SMTP_PORT", "587")),
        smtp_username=os.getenv("SMTP_USERNAME", ""),
        smtp_password=os.getenv("SMTP_PASSWORD", ""),
        smtp_from=os.getenv("SMTP_FROM", ""),
        smtp_security=os.getenv("SMTP_SECURITY", "starttls").lower(),
        app_name=os.getenv("APP_NAME", "Meeting Intelligence"),
        auth_secret_key=os.getenv("AUTH_SECRET_KEY", ""),
        otp_ttl_seconds=int(os.getenv("OTP_TTL_SECONDS", "30")),
        otp_resend_cooldown_seconds=int(os.getenv("OTP_RESEND_COOLDOWN_SECONDS", "10")),
        otp_max_attempts=int(os.getenv("OTP_MAX_ATTEMPTS", "5")),
        otp_max_sends=int(os.getenv("OTP_MAX_SENDS", "5")),
        session_ttl_hours=int(os.getenv("SESSION_TTL_HOURS", "168")),
        auth_dev_log_otp=os.getenv("AUTH_DEV_LOG_OTP", "false").lower() in ("1", "true", "yes"),
        welcome_email_every_login=os.getenv("WELCOME_EMAIL_EVERY_LOGIN", "true").lower() in ("1", "true", "yes"),
        diarization_fallback=os.getenv("DIARIZATION_FALLBACK", "true").lower() in ("1", "true", "yes"),
    )
