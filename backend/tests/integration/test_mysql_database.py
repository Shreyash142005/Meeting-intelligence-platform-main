"""The MySQL layer: SQL translation, unicode, cascades, rowcount, isolation."""

import uuid

import pytest

from app.database import ALL_TABLES, get_db, init_db, translate


# ------------------------------------------------------------- translation
def test_placeholders_and_replace_are_translated():
    assert translate("SELECT * FROM t WHERE a = ? AND b = ?", True) == "SELECT * FROM t WHERE a = %s AND b = %s"
    assert translate("INSERT OR REPLACE INTO t (a) VALUES (?)", True).startswith("REPLACE INTO t")
    assert translate("INSERT OR IGNORE INTO t (a) VALUES (?)", True).startswith("INSERT IGNORE INTO t")


def test_question_marks_and_percents_inside_quotes_are_left_alone():
    assert translate("SELECT '?' , a FROM t WHERE x = ?", True) == "SELECT '?' , a FROM t WHERE x = %s"
    assert translate("SELECT a FROM t WHERE n LIKE '%x%' AND b = ?", True) == "SELECT a FROM t WHERE n LIKE '%%x%%' AND b = %s"
    assert translate("SELECT '100%'", False) == "SELECT '100%'"          # no params: nothing to escape


# ---------------------------------------------------------------- database
async def test_schema_is_created_and_init_is_repeatable(db):
    await init_db()
    await init_db()
    rows = await db.execute_fetchall("SHOW TABLES")
    assert {r[0] for r in rows} >= set(ALL_TABLES)


async def _conversation(db, cid=None, title="t"):
    cid = cid or str(uuid.uuid4())
    await db.execute(
        "INSERT INTO conversations (id, title, created_at, processing_status, consent_granted_at) VALUES (?, ?, ?, 'uploading', ?)",
        (cid, title, "2026-12-05T10:00:00+00:00", "2026-12-05T10:00:00+00:00"),
    )
    await db.commit()
    return cid


async def test_indian_languages_and_emoji_survive_a_round_trip(db):
    text = "ही बैठक उद्या आहे • આપણે કાલે મળીશું • हम कल मिलेंगे 🎙️"
    cid = await _conversation(db, title=text)
    sid = str(uuid.uuid4())
    await db.execute("INSERT INTO speakers (id, conversation_id, system_label, display_name, color_index, order_index) VALUES (?, ?, 'S0', ?, 0, 0)",
                     (sid, cid, "प्रिया"))
    await db.execute("INSERT INTO segments (id, conversation_id, speaker_id, start_time, end_time, text, order_index) VALUES (?, ?, ?, 0, 1, ?, 0)",
                     (str(uuid.uuid4()), cid, sid, text))
    await db.commit()
    assert (await db.execute_fetchall("SELECT title FROM conversations WHERE id = ?", (cid,)))[0][0] == text
    assert (await db.execute_fetchall("SELECT text FROM segments WHERE conversation_id = ?", (cid,)))[0][0] == text
    assert (await db.execute_fetchall("SELECT display_name FROM speakers WHERE id = ?", (sid,)))[0][0] == "प्रिया"


async def test_deleting_a_conversation_removes_everything_belonging_to_it(db):
    cid = await _conversation(db)
    sid, seg = str(uuid.uuid4()), str(uuid.uuid4())
    await db.execute("INSERT INTO speakers (id, conversation_id, system_label, display_name, color_index, order_index) VALUES (?, ?, 'S0', 'A', 0, 0)", (sid, cid))
    await db.execute("INSERT INTO segments (id, conversation_id, speaker_id, start_time, end_time, text, order_index) VALUES (?, ?, ?, 0, 1, 'hi', 0)", (seg, cid, sid))
    await db.execute("INSERT INTO chat_messages (conversation_id, role, content, created_at) VALUES (?, 'user', 'q', 'now')", (cid,))
    await db.commit()
    await db.execute("DELETE FROM conversations WHERE id = ?", (cid,))
    await db.commit()
    for table in ("speakers", "segments", "chat_messages"):
        assert (await db.execute_fetchall(f"SELECT COUNT(*) FROM {table}"))[0][0] == 0, table


async def test_constraints_are_enforced(db):
    cid = await _conversation(db)
    with pytest.raises(Exception):      # end_time must be after start_time
        await db.execute("INSERT INTO speakers (id, conversation_id, system_label, display_name, color_index, order_index) VALUES ('s', ?, 'S0', 'A', 0, 0)", (cid,))
        await db.execute("INSERT INTO segments (id, conversation_id, speaker_id, start_time, end_time, text, order_index) VALUES ('g', ?, 's', 5, 5, 'x', 0)", (cid,))
    await db.rollback()
    with pytest.raises(Exception):      # unknown conversation
        await db.execute("INSERT INTO audio_files (id, conversation_id, file_path, original_filename, format, size_bytes) VALUES ('a', 'nope', 'p', 'f', 'wav', 1)")


async def test_update_rowcount_counts_matched_rows_even_if_value_is_unchanged(db):
    cid = await _conversation(db, title="same")
    same = await db.execute("UPDATE conversations SET title = ? WHERE id = ?", ("same", cid))
    missing = await db.execute("UPDATE conversations SET title = ? WHERE id = ?", ("x", "nope"))
    assert same.rowcount == 1 and missing.rowcount == 0     # "not found" is only for really missing rows


async def test_lastrowid_and_replace(db):
    cid = await _conversation(db)
    first = await db.execute("INSERT INTO chat_messages (conversation_id, role, content, created_at) VALUES (?, 'user', 'a', 'n')", (cid,))
    second = await db.execute("INSERT INTO chat_messages (conversation_id, role, content, created_at) VALUES (?, 'assistant', 'b', 'n')", (cid,))
    assert second.lastrowid == first.lastrowid + 1

    sql = "INSERT OR REPLACE INTO meeting_emails (id, conversation_id, subject, body, tone, length, language, generated_at, model_used) VALUES (?, ?, ?, 'b', 't', 'l', NULL, 'n', 'm')"
    await db.execute(sql, (str(uuid.uuid4()), cid, "first"))
    await db.execute(sql, (str(uuid.uuid4()), cid, "second"))
    await db.commit()
    rows = await db.execute_fetchall("SELECT subject FROM meeting_emails WHERE conversation_id = ?", (cid,))
    assert rows == [("second",)]


async def test_executemany_inserts_all_rows(db):
    cid = await _conversation(db)
    await db.executemany(
        "INSERT INTO chat_messages (conversation_id, role, content, created_at) VALUES (?, ?, ?, ?)",
        [(cid, "user", f"m{i}", "n") for i in range(5)],
    )
    await db.commit()
    assert (await db.execute_fetchall("SELECT COUNT(*) FROM chat_messages"))[0][0] == 5


async def test_other_connections_see_committed_changes_immediately(db):
    """READ COMMITTED: a long-lived connection (the pipeline's) must not read stale data."""
    cid = await _conversation(db, title="before")
    reader = await get_db()
    try:
        assert (await reader.execute_fetchall("SELECT title FROM conversations WHERE id = ?", (cid,)))[0][0] == "before"
        await db.execute("UPDATE conversations SET title = 'after' WHERE id = ?", (cid,))
        await db.commit()
        assert (await reader.execute_fetchall("SELECT title FROM conversations WHERE id = ?", (cid,)))[0][0] == "after"
    finally:
        await reader.close()
