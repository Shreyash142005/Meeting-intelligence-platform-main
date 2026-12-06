"""Shared pytest fixtures: a real MySQL test database plus mock services.

The tests run against MySQL (not a fake). Point them at any MySQL 8 server with:

    TEST_MYSQL_HOST (default 127.0.0.1)   TEST_MYSQL_PORT (3306)
    TEST_MYSQL_USER (root)                TEST_MYSQL_PASSWORD ("")
    TEST_MYSQL_DATABASE (meeting_intel_test)   <- created if missing; emptied before every test

NEVER point TEST_MYSQL_DATABASE at your real database: its tables are wiped.
"""

from __future__ import annotations

import asyncio
import os

import pytest
import pytest_asyncio

from app import database
from app.database import ALL_TABLES, DbConfig, get_db, init_db
from tests.fixtures.mock_services import (
    MockDiarizationService,
    MockSummarizationService,
    MockTranscriptionService,
)

TEST_DB = DbConfig(
    host=os.getenv("TEST_MYSQL_HOST", "127.0.0.1"),
    port=int(os.getenv("TEST_MYSQL_PORT", "3306")),
    user=os.getenv("TEST_MYSQL_USER", "root"),
    password=os.getenv("TEST_MYSQL_PASSWORD", ""),
    database=os.getenv("TEST_MYSQL_DATABASE", "meeting_intel_test"),
)
_schema_ready = False


async def prepare_test_database() -> None:
    """Point the app at the test database, make sure the tables exist, and empty them."""
    global _schema_ready
    database.configure(TEST_DB)
    try:
        if not _schema_ready:
            await init_db()
            _schema_ready = True
        conn = await get_db()
    except Exception as exc:
        pytest.skip(f"MySQL test database not reachable ({exc}). Start MySQL and set TEST_MYSQL_* (see tests/conftest.py).")
    try:
        await conn.execute("SET FOREIGN_KEY_CHECKS = 0")
        for table in ALL_TABLES:
            await conn.execute(f"TRUNCATE TABLE {table}")
        await conn.execute("SET FOREIGN_KEY_CHECKS = 1")
        await conn.commit()
    finally:
        await conn.close()


async def create_test_user(username: str = "tester", email: str | None = None) -> dict:
    """A verified user with a live session (skips the OTP steps). Returns id, username, token, headers."""
    import uuid
    from datetime import timedelta

    from app.auth_deps import utcnow
    from app.lib.security import hash_password, hash_token, new_token

    email = email or f"{username.lower()}@example.com"
    user_id, token, now = str(uuid.uuid4()), new_token(), utcnow()
    conn = await get_db()
    try:
        await conn.execute(
            "INSERT INTO users (id, username, username_lower, email, password_hash, email_verified, created_at) VALUES (?, ?, ?, ?, ?, 1, ?)",
            (user_id, username, username.lower(), email, hash_password("Test@1234"), now),
        )
        await conn.execute(
            "INSERT INTO auth_sessions (token_hash, user_id, created_at, expires_at, last_seen_at) VALUES (?, ?, ?, ?, ?)",
            (hash_token(token), user_id, now, now + timedelta(days=1), now),
        )
        await conn.commit()
    finally:
        await conn.close()
    return {"id": user_id, "username": username, "email": email, "token": token,
            "headers": {"Authorization": f"Bearer {token}"}}


@pytest.fixture(scope="session")
def event_loop():
    """Create a session-scoped event loop for async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture
async def db():
    """An open connection to a freshly emptied MySQL test database."""
    await prepare_test_database()
    conn = await get_db()
    yield conn
    await conn.close()


@pytest.fixture
def mock_transcription():
    """Provide a mock transcription service."""
    return MockTranscriptionService()


@pytest.fixture
def mock_diarization():
    """Provide a mock diarization service."""
    return MockDiarizationService()


@pytest.fixture
def mock_summarization():
    """Provide a mock summarization service."""
    return MockSummarizationService()


@pytest.fixture
def sample_audio_path(tmp_path) -> str:
    """Create a minimal valid WAV file for testing."""
    import struct

    # Generate a minimal 1-second mono WAV at 8000 Hz
    sample_rate = 8000
    num_samples = sample_rate  # 1 second
    samples = bytes(num_samples * 2)  # 16-bit silence

    wav_path = tmp_path / "test_audio.wav"
    with open(wav_path, "wb") as f:
        # RIFF header
        data_size = len(samples)
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + data_size))
        f.write(b"WAVE")
        # fmt chunk
        f.write(b"fmt ")
        f.write(struct.pack("<I", 16))  # chunk size
        f.write(struct.pack("<H", 1))   # PCM
        f.write(struct.pack("<H", 1))   # mono
        f.write(struct.pack("<I", sample_rate))
        f.write(struct.pack("<I", sample_rate * 2))  # byte rate
        f.write(struct.pack("<H", 2))   # block align
        f.write(struct.pack("<H", 16))  # bits per sample
        # data chunk
        f.write(b"data")
        f.write(struct.pack("<I", data_size))
        f.write(samples)

    return str(wav_path)
