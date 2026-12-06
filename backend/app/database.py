"""MySQL database module (async, via aiomysql).

Provides:
  * init_db()  - creates the database (if the MySQL user may) and all tables
  * get_db()   - opens a connection that behaves like the old SQLite one:
                 `await db.execute(sql, params)`, `execute_fetchall`, `executemany`,
                 `commit`, `rollback`, `close`, and `cursor.lastrowid / rowcount`.

SQL in the rest of the project is written once with `?` placeholders; this module translates
it for MySQL (`?` -> `%s`, `INSERT OR REPLACE` -> `REPLACE`, `INSERT OR IGNORE` -> `INSERT IGNORE`).

Connection notes
  * utf8mb4 everywhere, so Marathi / Gujarati / Hindi text and emoji are stored correctly.
  * READ COMMITTED isolation: a long-running pipeline connection always sees fresh data.
  * CLIENT.FOUND_ROWS: `rowcount` on UPDATE counts matched rows (as SQLite did), so setting a
    value to what it already is does not look like "not found".
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

import aiomysql
from pymysql.constants import CLIENT

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DbConfig:
    host: str = "127.0.0.1"
    port: int = 3306
    user: str = "root"
    password: str = ""
    database: str = "meeting_intel"


_config: DbConfig | None = None


def configure(settings_or_config) -> None:
    """Set the MySQL connection details (a Settings object or a DbConfig)."""
    global _config
    if isinstance(settings_or_config, DbConfig):
        _config = settings_or_config
    else:
        s = settings_or_config
        _config = DbConfig(s.mysql_host, s.mysql_port, s.mysql_user, s.mysql_password, s.mysql_database)


def get_config() -> DbConfig:
    if _config is None:
        from app.config import load_settings

        configure(load_settings())
    assert _config is not None
    return _config


# ---------------------------------------------------------------------------
# SQL translation (SQLite-style -> MySQL)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=512)
def translate(sql: str, has_params: bool) -> str:
    """`?` -> `%s`; with parameters, literal `%` is doubled so the driver leaves it alone."""
    out: list[str] = []
    quote: str | None = None
    for ch in sql:
        if quote:
            out.append("%%" if ch == "%" and has_params else ch)
            if ch == quote:
                quote = None
        elif ch in ("'", '"', "`"):
            quote = ch
            out.append(ch)
        elif ch == "?":
            out.append("%s")
        elif ch == "%" and has_params:
            out.append("%%")
        else:
            out.append(ch)
    text = "".join(out)
    stripped = text.lstrip()
    upper = stripped[:20].upper()
    if upper.startswith("INSERT OR REPLACE"):
        text = text.replace(stripped[:17], "REPLACE", 1)
    elif upper.startswith("INSERT OR IGNORE"):
        text = text.replace(stripped[:16], "INSERT IGNORE", 1)
    return text


class Cursor:
    """Result of `execute()`: carries lastrowid / rowcount and the fetched rows."""

    def __init__(self, rows: list[tuple], lastrowid: int | None, rowcount: int) -> None:
        self._rows = rows
        self.lastrowid = lastrowid
        self.rowcount = rowcount

    async def fetchall(self) -> list[tuple]:
        return self._rows

    async def fetchone(self) -> tuple | None:
        return self._rows[0] if self._rows else None


class Database:
    """Thin wrapper over an aiomysql connection (one transaction until commit/rollback)."""

    def __init__(self, conn: aiomysql.Connection) -> None:
        self._conn = conn

    async def execute(self, sql: str, params: Sequence[Any] | None = None) -> Cursor:
        has_params = bool(params)
        async with self._conn.cursor() as cur:
            await cur.execute(translate(sql, has_params), tuple(params) if has_params else None)
            rows = list(await cur.fetchall()) if cur.description else []
            return Cursor(rows, cur.lastrowid, cur.rowcount)

    async def execute_fetchall(self, sql: str, params: Sequence[Any] | None = None) -> list[tuple]:
        return (await self.execute(sql, params))._rows

    async def executemany(self, sql: str, seq: Sequence[Sequence[Any]]) -> None:
        rows = [tuple(r) for r in seq]
        if not rows:
            return
        async with self._conn.cursor() as cur:
            await cur.executemany(translate(sql, True), rows)

    async def commit(self) -> None:
        await self._conn.commit()

    async def rollback(self) -> None:
        await self._conn.rollback()

    async def close(self) -> None:
        try:
            await self._conn.ensure_closed()
        except Exception:  # connection already gone
            pass


async def _connect(database: str | None) -> aiomysql.Connection:
    c = get_config()
    return await aiomysql.connect(
        host=c.host, port=c.port, user=c.user, password=c.password, db=database,
        charset="utf8mb4", autocommit=False, client_flag=CLIENT.FOUND_ROWS,
        init_command="SET SESSION transaction_isolation='READ-COMMITTED'",
        connect_timeout=10,
    )


async def get_db() -> Database:
    """Open a new connection to the project database."""
    return Database(await _connect(get_config().database))


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
_TABLE_OPTS = "ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci"

# Column ORDER matters: the API reads some rows by position. New columns go at the END.
_DDL: list[str] = [
    f"""CREATE TABLE IF NOT EXISTS users (
        id               CHAR(36)     NOT NULL PRIMARY KEY,
        username         VARCHAR(50)  NOT NULL,
        username_lower   VARCHAR(50)  NOT NULL,
        email            VARCHAR(254) NOT NULL,
        password_hash    VARCHAR(255) NOT NULL,
        email_verified   TINYINT(1)   NOT NULL DEFAULT 0,
        created_at       DATETIME(6)  NOT NULL,
        last_login_at    DATETIME(6)  NULL,
        failed_logins    INT          NOT NULL DEFAULT 0,
        locked_until     DATETIME(6)  NULL,
        UNIQUE KEY uq_users_username (username_lower),
        UNIQUE KEY uq_users_email (email)
    ) {_TABLE_OPTS}""",
    f"""CREATE TABLE IF NOT EXISTS conversations (
        id                  CHAR(36)    NOT NULL PRIMARY KEY,
        title               TEXT        NOT NULL,
        created_at          VARCHAR(40) NOT NULL,
        duration_seconds    DOUBLE      NULL,
        speaker_count_hint  INT         NULL,
        processing_status   VARCHAR(20) NOT NULL DEFAULT 'uploading',
        is_debate           TINYINT(1)  NOT NULL DEFAULT 0,
        consent_granted_at  VARCHAR(40) NOT NULL,
        last_completed_step VARCHAR(20) NULL,
        error_message       TEXT        NULL,
        language            VARCHAR(10) NULL,
        multilingual        TINYINT(1)  NOT NULL DEFAULT 0,
        detected_language   VARCHAR(10) NULL,
        notes               TEXT        NULL,
        summary_language    VARCHAR(10) NULL,
        user_id             CHAR(36)    NULL,
        CONSTRAINT chk_speaker_hint CHECK (speaker_count_hint IS NULL OR (speaker_count_hint BETWEEN 1 AND 10)),
        CONSTRAINT fk_conversations_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
        INDEX idx_conversations_user_created (user_id, created_at),
        INDEX idx_conversations_created (created_at)
    ) {_TABLE_OPTS}""",
    f"""CREATE TABLE IF NOT EXISTS audio_files (
        id                CHAR(36)     NOT NULL PRIMARY KEY,
        conversation_id   CHAR(36)     NOT NULL,
        file_path         TEXT         NOT NULL,
        original_filename VARCHAR(512) NOT NULL,
        format            VARCHAR(10)  NOT NULL,
        size_bytes        BIGINT       NOT NULL,
        duration_seconds  DOUBLE       NULL,
        CONSTRAINT fk_audio_conversation FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
        INDEX idx_audio_conversation (conversation_id)
    ) {_TABLE_OPTS}""",
    f"""CREATE TABLE IF NOT EXISTS speakers (
        id              CHAR(36)     NOT NULL PRIMARY KEY,
        conversation_id CHAR(36)     NOT NULL,
        system_label    VARCHAR(64)  NOT NULL,
        display_name    VARCHAR(255) NOT NULL,
        color_index     INT          NOT NULL,
        order_index     INT          NOT NULL,
        CONSTRAINT chk_color CHECK (color_index BETWEEN 0 AND 9),
        CONSTRAINT fk_speakers_conversation FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
        INDEX idx_speakers_conversation (conversation_id, order_index)
    ) {_TABLE_OPTS}""",
    f"""CREATE TABLE IF NOT EXISTS segments (
        id                CHAR(36)    NOT NULL PRIMARY KEY,
        conversation_id   CHAR(36)    NOT NULL,
        speaker_id        CHAR(36)    NOT NULL,
        start_time        DOUBLE      NOT NULL,
        end_time          DOUBLE      NOT NULL,
        text              TEXT        NOT NULL,
        confidence        DOUBLE      NULL,
        is_low_confidence TINYINT(1)  NOT NULL DEFAULT 0,
        language_code     VARCHAR(10) NULL,
        order_index       INT         NOT NULL,
        no_speech_prob    DOUBLE      NULL,
        compression_ratio DOUBLE      NULL,
        unclear_reasons   VARCHAR(255) NULL,
        CONSTRAINT chk_segment_time CHECK (end_time > start_time),
        CONSTRAINT fk_segments_conversation FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
        CONSTRAINT fk_segments_speaker FOREIGN KEY (speaker_id) REFERENCES speakers(id) ON DELETE CASCADE,
        INDEX idx_segments_conversation (conversation_id, order_index)
    ) {_TABLE_OPTS}""",
    f"""CREATE TABLE IF NOT EXISTS analytics (
        id                     CHAR(36)    NOT NULL PRIMARY KEY,
        conversation_id        CHAR(36)    NOT NULL,
        computed_at            VARCHAR(40) NOT NULL,
        total_duration_seconds DOUBLE      NOT NULL,
        interruption_count     INT         NOT NULL DEFAULT 0,
        UNIQUE KEY uq_analytics_conversation (conversation_id),
        CONSTRAINT fk_analytics_conversation FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
    ) {_TABLE_OPTS}""",
    f"""CREATE TABLE IF NOT EXISTS speaker_metrics (
        id                      CHAR(36) NOT NULL PRIMARY KEY,
        analytics_id            CHAR(36) NOT NULL,
        speaker_id              CHAR(36) NOT NULL,
        talk_time_seconds       DOUBLE   NOT NULL,
        talk_time_pct           DOUBLE   NOT NULL,
        turn_count              INT      NOT NULL,
        avg_turn_length_seconds DOUBLE   NOT NULL,
        interruption_count      INT      NOT NULL DEFAULT 0,
        CONSTRAINT fk_metrics_analytics FOREIGN KEY (analytics_id) REFERENCES analytics(id) ON DELETE CASCADE,
        CONSTRAINT fk_metrics_speaker FOREIGN KEY (speaker_id) REFERENCES speakers(id) ON DELETE CASCADE,
        INDEX idx_speaker_metrics_analytics (analytics_id)
    ) {_TABLE_OPTS}""",
    f"""CREATE TABLE IF NOT EXISTS summaries (
        id              CHAR(36)    NOT NULL PRIMARY KEY,
        conversation_id CHAR(36)    NOT NULL,
        overview        MEDIUMTEXT  NOT NULL,
        key_points      MEDIUMTEXT  NOT NULL,
        decisions       MEDIUMTEXT  NOT NULL,
        action_items    MEDIUMTEXT  NOT NULL,
        debate_claims   MEDIUMTEXT  NULL,
        generated_at    VARCHAR(40) NOT NULL,
        transcript_hash VARCHAR(64) NOT NULL,
        model_used      VARCHAR(100) NOT NULL,
        UNIQUE KEY uq_summaries_conversation (conversation_id),
        CONSTRAINT fk_summaries_conversation FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
    ) {_TABLE_OPTS}""",
    f"""CREATE TABLE IF NOT EXISTS summary_translations (
        id              CHAR(36)    NOT NULL PRIMARY KEY,
        conversation_id CHAR(36)    NOT NULL,
        language        VARCHAR(10) NOT NULL,
        overview        MEDIUMTEXT  NOT NULL,
        key_points      MEDIUMTEXT  NOT NULL,
        decisions       MEDIUMTEXT  NOT NULL,
        action_items    MEDIUMTEXT  NOT NULL,
        debate_claims   MEDIUMTEXT  NULL,
        generated_at    VARCHAR(40) NOT NULL,
        source_hash     VARCHAR(64) NOT NULL,
        model_used      VARCHAR(100) NOT NULL,
        UNIQUE KEY uq_translation (conversation_id, language),
        CONSTRAINT fk_translations_conversation FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
    ) {_TABLE_OPTS}""",
    f"""CREATE TABLE IF NOT EXISTS meeting_emails (
        id              CHAR(36)     NOT NULL PRIMARY KEY,
        conversation_id CHAR(36)     NOT NULL,
        subject         VARCHAR(500) NOT NULL,
        body            MEDIUMTEXT   NOT NULL,
        tone            VARCHAR(20)  NOT NULL,
        length          VARCHAR(20)  NOT NULL,
        language        VARCHAR(10)  NULL,
        generated_at    VARCHAR(40)  NOT NULL,
        model_used      VARCHAR(100) NOT NULL,
        UNIQUE KEY uq_email_conversation (conversation_id),
        CONSTRAINT fk_emails_conversation FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
    ) {_TABLE_OPTS}""",
    f"""CREATE TABLE IF NOT EXISTS chat_messages (
        id              BIGINT      NOT NULL AUTO_INCREMENT PRIMARY KEY,
        conversation_id CHAR(36)    NOT NULL,
        role            VARCHAR(10) NOT NULL,
        content         MEDIUMTEXT  NOT NULL,
        citations       MEDIUMTEXT  NULL,
        created_at      VARCHAR(40) NOT NULL,
        CONSTRAINT chk_chat_role CHECK (role IN ('user', 'assistant')),
        CONSTRAINT fk_chat_conversation FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
        INDEX idx_chat_conversation (conversation_id, id)
    ) {_TABLE_OPTS}""",
    f"""CREATE TABLE IF NOT EXISTS otp_challenges (
        id               CHAR(36)    NOT NULL PRIMARY KEY,
        user_id          CHAR(36)    NOT NULL,
        purpose          VARCHAR(12) NOT NULL,
        code_hash        CHAR(64)    NOT NULL,
        expires_at       DATETIME(6) NOT NULL,
        attempts         INT         NOT NULL DEFAULT 0,
        send_count       INT         NOT NULL DEFAULT 1,
        created_at       DATETIME(6) NOT NULL,
        last_sent_at     DATETIME(6) NOT NULL,
        verified_at      DATETIME(6) NULL,
        reset_token_hash CHAR(64)    NULL,
        reset_expires_at DATETIME(6) NULL,
        reset_used_at    DATETIME(6) NULL,
        CONSTRAINT fk_otp_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
        INDEX idx_otp_user (user_id, purpose),
        INDEX idx_otp_reset_token (reset_token_hash)
    ) {_TABLE_OPTS}""",
    f"""CREATE TABLE IF NOT EXISTS auth_sessions (
        token_hash   CHAR(64)    NOT NULL PRIMARY KEY,
        user_id      CHAR(36)    NOT NULL,
        created_at   DATETIME(6) NOT NULL,
        expires_at   DATETIME(6) NOT NULL,
        last_seen_at DATETIME(6) NOT NULL,
        user_agent   VARCHAR(255) NULL,
        CONSTRAINT fk_sessions_user FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
        INDEX idx_sessions_user (user_id),
        INDEX idx_sessions_expires (expires_at)
    ) {_TABLE_OPTS}""",
]

ALL_TABLES = [
    "auth_sessions", "otp_challenges", "chat_messages", "meeting_emails", "summary_translations",
    "summaries", "speaker_metrics", "analytics", "segments", "speakers", "audio_files",
    "conversations", "users",
]


async def init_db() -> None:
    """Create the database (when the MySQL user is allowed to) and every table."""
    cfg = get_config()
    try:
        conn = await _connect(None)
        try:
            async with conn.cursor() as cur:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    await cur.execute(
                        f"CREATE DATABASE IF NOT EXISTS `{cfg.database}` "
                        "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                    )
            await conn.commit()
        finally:
            await conn.ensure_closed()
    except Exception as exc:   # e.g. the user may not create databases but the database already exists
        logger.warning("Could not create database '%s' (%s); assuming it already exists.", cfg.database, str(exc)[:120])

    db = await get_db()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # "table already exists" notes are expected
            for ddl in _DDL:
                await db.execute(ddl)
        await db.commit()
    finally:
        await db.close()
