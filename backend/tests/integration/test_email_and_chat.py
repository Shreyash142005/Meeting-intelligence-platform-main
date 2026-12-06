"""API tests: Meeting-to-Email generator and Chat with your meeting."""

from __future__ import annotations

import pytest

from tests.fixtures.mock_services import MockSummarizationService
from tests.integration.test_languages_and_speakers import api, upload_and_process
from tests.integration.test_create_conversation import _make_wav_bytes


async def made_conversation(c, **form):
    return await upload_and_process(c, **form)


# --------------------------------------------------------------------- email
async def test_generate_email_uses_the_summary_and_is_saved(tmp_path, monkeypatch):
    ss = MockSummarizationService()
    async with api(tmp_path, monkeypatch, ss=ss) as c:
        cid = await made_conversation(c, language="mr", title="Launch sync")
        assert (await c.get(f"/conversations/{cid}/email")).json()["email"] is None

        r = await c.post(f"/conversations/{cid}/email", json={})
        assert r.status_code == 200
        email = r.json()["email"]
        assert email["subject"] == "Follow-up: Launch sync" and email["language"] == "mr"

        saved = (await c.get(f"/conversations/{cid}/email")).json()
        assert saved["email"]["subject"] == email["subject"] and "professional" in saved["tones"]

    call = ss.email_calls[0]
    assert call["summary"] is not None and call["transcript_text"] is None
    assert call["language_name"] == "Marathi" and call["title"] == "Launch sync"
    assert call["participants"] == ["SPEAKER_00", "SPEAKER_01"]


async def test_email_options_are_passed_through_and_regenerate_replaces(tmp_path, monkeypatch):
    ss = MockSummarizationService()
    async with api(tmp_path, monkeypatch, ss=ss) as c:
        cid = await made_conversation(c)
        await c.post(f"/conversations/{cid}/email", json={})
        r = await c.post(f"/conversations/{cid}/email", json={
            "tone": "friendly", "length": "short", "language": "hi", "recipients": "Priya, Rahul",
            "sender_name": "Amit", "extra_instructions": "Mention budget",
            "include_key_points": False, "include_decisions": False, "include_action_items": True})
        assert r.status_code == 200
        latest = (await c.get(f"/conversations/{cid}/email")).json()["email"]
    call = ss.email_calls[-1]
    assert call["tone"] == "friendly" and call["length"] == "short" and call["language_name"] == "Hindi"
    assert call["recipients"] == "Priya, Rahul" and call["sender_name"] == "Amit"
    assert call["extra_instructions"] == "Mention budget"
    assert (call["include_key_points"], call["include_decisions"], call["include_action_items"]) == (False, False, True)
    assert latest["tone"] == "friendly" and "Hi Priya, Rahul" in latest["body"]


async def test_email_validation(tmp_path, monkeypatch):
    async with api(tmp_path, monkeypatch) as c:
        cid = await made_conversation(c)
        bad_tone = await c.post(f"/conversations/{cid}/email", json={"tone": "angry"})
        bad_len = await c.post(f"/conversations/{cid}/email", json={"length": "epic"})
        bad_lang = await c.post(f"/conversations/{cid}/email", json={"language": "xx"})
        too_long = await c.post(f"/conversations/{cid}/email", json={"recipients": "x" * 400})
        missing = await c.post("/conversations/nope/email", json={})
        empty = await c.post("/conversations", files={"audio_file": ("m.wav", _make_wav_bytes(), "audio/wav")})
        no_transcript = await c.post(f"/conversations/{empty.json()['id']}/email", json={})
    assert bad_tone.json()["detail"]["error"] == "INVALID_TONE"
    assert bad_len.json()["detail"]["error"] == "INVALID_LENGTH"
    assert bad_lang.json()["detail"]["error"] == "INVALID_LANGUAGE"
    assert too_long.status_code == 422
    assert missing.status_code == 404
    assert no_transcript.status_code == 409 and no_transcript.json()["detail"]["error"] == "NO_TRANSCRIPT"


async def test_email_still_works_when_the_summary_failed(tmp_path, monkeypatch):
    ss = MockSummarizationService(should_fail="unavailable")      # summary could not be generated
    async with api(tmp_path, monkeypatch, ss=ss) as c:
        cid = await made_conversation(c)
        r = await c.post(f"/conversations/{cid}/email", json={})
    assert r.status_code == 200
    call = ss.email_calls[0]
    assert call["summary"] is None and "Hello, welcome to the meeting." in call["transcript_text"]


async def test_email_ai_errors(tmp_path, monkeypatch):
    ss = MockSummarizationService()
    async with api(tmp_path, monkeypatch, ss=ss) as c:
        cid = await made_conversation(c)
        ss._should_fail = "rate_limit"
        limited = await c.post(f"/conversations/{cid}/email", json={})
        ss._should_fail = "email_unavailable"
        down = await c.post(f"/conversations/{cid}/email", json={})
        saved = (await c.get(f"/conversations/{cid}/email")).json()["email"]
    assert limited.status_code == 429 and limited.json()["retry_after_seconds"] == 30
    assert down.status_code == 503 and "Mock AI down" in down.json()["detail"]["message"]
    assert saved is None                                     # failures are not saved


# --------------------------------------------------------------------- chat
async def test_chat_answers_with_real_sources_and_keeps_history(tmp_path, monkeypatch):
    ss = MockSummarizationService()
    async with api(tmp_path, monkeypatch, ss=ss) as c:
        cid = await made_conversation(c)
        r = await c.post(f"/conversations/{cid}/chat", json={"message": "  What was agreed?  "})
        assert r.status_code == 200
        body = r.json()
        assert body["user"]["content"] == "What was agreed?"
        assert body["assistant"]["content"] == "Answer to: What was agreed?"
        cites = body["assistant"]["citations"]
        assert len(cites) == 1                                # bogus line 99 dropped
        assert cites[0]["index"] == 2 and cites[0]["text"] == "Thanks for having me."
        assert cites[0]["speaker"] == "SPEAKER_01" and cites[0]["start_time"] == 3.5

        hist = (await c.get(f"/conversations/{cid}/chat")).json()
        assert [m["role"] for m in hist["messages"]] == ["user", "assistant"]
        assert hist["messages"][1]["citations"][0]["segment_id"] == cites[0]["segment_id"]
        assert len(hist["suggestions"]) >= 3

    call = ss.chat_calls[0]
    assert call["line_count"] == 4 and call["history"] == []
    assert "[1] 0:00 SPEAKER_00: Hello, welcome to the meeting." in call["numbered_transcript"]
    assert "[2] 0:03 SPEAKER_01: Thanks for having me." in call["numbered_transcript"]


async def test_follow_up_questions_get_the_earlier_conversation(tmp_path, monkeypatch):
    ss = MockSummarizationService()
    async with api(tmp_path, monkeypatch, ss=ss) as c:
        cid = await made_conversation(c)
        await c.post(f"/conversations/{cid}/chat", json={"message": "First?"})
        await c.post(f"/conversations/{cid}/chat", json={"message": "And then?", "answer_language": "mr"})
    second = ss.chat_calls[1]
    assert second["history"] == [("user", "First?"), ("assistant", "Answer to: First?")]
    assert second["answer_language_name"] == "Marathi" and ss.chat_calls[0]["answer_language_name"] is None


async def test_only_the_last_12_messages_are_sent_to_the_ai(tmp_path, monkeypatch):
    ss = MockSummarizationService()
    async with api(tmp_path, monkeypatch, ss=ss) as c:
        cid = await made_conversation(c)
        for i in range(8):
            await c.post(f"/conversations/{cid}/chat", json={"message": f"Q{i}"})
        all_messages = (await c.get(f"/conversations/{cid}/chat")).json()["messages"]
    assert len(all_messages) == 16                            # everything is still saved
    assert len(ss.chat_calls[-1]["history"]) == 12
    assert ss.chat_calls[-1]["history"][-1] == ("assistant", "Answer to: Q6")


async def test_chat_validation_and_missing_data(tmp_path, monkeypatch):
    async with api(tmp_path, monkeypatch) as c:
        cid = await made_conversation(c)
        empty = await c.post(f"/conversations/{cid}/chat", json={"message": "   "})
        long = await c.post(f"/conversations/{cid}/chat", json={"message": "x" * 2001})
        bad_lang = await c.post(f"/conversations/{cid}/chat", json={"message": "hi", "answer_language": "xx"})
        missing = await c.post("/conversations/nope/chat", json={"message": "hi"})
        fresh = await c.post("/conversations", files={"audio_file": ("m.wav", _make_wav_bytes(), "audio/wav")})
        no_transcript = await c.post(f"/conversations/{fresh.json()['id']}/chat", json={"message": "hi"})
    assert empty.json()["detail"]["error"] == "EMPTY_MESSAGE"
    assert long.json()["detail"]["error"] == "MESSAGE_TOO_LONG"
    assert bad_lang.json()["detail"]["error"] == "INVALID_LANGUAGE"
    assert missing.status_code == 404
    assert no_transcript.status_code == 409


async def test_failed_ai_call_saves_nothing_and_can_be_retried(tmp_path, monkeypatch):
    ss = MockSummarizationService()
    async with api(tmp_path, monkeypatch, ss=ss) as c:
        cid = await made_conversation(c)
        ss._should_fail = "rate_limit"
        limited = await c.post(f"/conversations/{cid}/chat", json={"message": "hi"})
        ss._should_fail = "email_unavailable"
        down = await c.post(f"/conversations/{cid}/chat", json={"message": "hi"})
        assert (await c.get(f"/conversations/{cid}/chat")).json()["messages"] == []
        ss._should_fail = None
        ok = await c.post(f"/conversations/{cid}/chat", json={"message": "hi"})
    assert limited.status_code == 429 and down.status_code == 503 and ok.status_code == 200


async def test_clear_chat_and_cascade_delete(tmp_path, monkeypatch):
    async with api(tmp_path, monkeypatch) as c:
        cid = await made_conversation(c)
        await c.post(f"/conversations/{cid}/chat", json={"message": "hi"})
        assert (await c.delete(f"/conversations/{cid}/chat")).status_code == 204
        assert (await c.get(f"/conversations/{cid}/chat")).json()["messages"] == []
        await c.post(f"/conversations/{cid}/chat", json={"message": "again"})
        await c.post(f"/conversations/{cid}/email", json={})
        assert (await c.delete(f"/conversations/{cid}")).status_code == 204
        assert (await c.get(f"/conversations/{cid}/chat")).status_code == 404
        assert (await c.delete("/conversations/nope/chat")).status_code == 404
