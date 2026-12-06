"""API + pipeline tests: language choice, unclear speech, re-detect speakers, summary translation."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import Settings
from app.lib import job_control
from app.main import app
from app.models import SpeakerInterval, TranscriptSegment
from app.pipeline import run_pipeline
from tests.fixtures.mock_services import (
    MockDiarizationService,
    MockSummarizationService,
    MockTranscriptionService,
)
from tests.integration.test_create_conversation import _make_wav_bytes


@asynccontextmanager
async def api(tmp_path, monkeypatch, ts=None, ds=None, ss=None, **settings_kw):
    from app.routers.conversations import configure
    from tests.conftest import prepare_test_database

    audio = tmp_path / "audio_files"
    audio.mkdir(exist_ok=True)
    await prepare_test_database()
    settings = Settings(
        huggingface_token="", google_api_key="", audio_storage_path=audio,
        max_upload_bytes=104857600, low_confidence_threshold=0.5, whisper_model_size="small",
        allowed_origins=["http://localhost:3000"], **settings_kw,
    )
    configure(settings, ts or MockTranscriptionService(), ds or MockDiarizationService(),
              ss or MockSummarizationService())
    from tests.conftest import create_test_user
    user = await create_test_user()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test", headers=user["headers"]) as c:
        c.test_user = user
        yield c


async def upload_and_process(c, **form):
    r = await c.post("/conversations", data=form,
                     files={"audio_file": ("m.wav", _make_wav_bytes(), "audio/wav")})
    assert r.status_code == 201, r.text
    cid = r.json()["id"]
    assert (await c.post(f"/conversations/{cid}/process")).status_code == 202
    return cid


class RecordingTranscriber:
    def __init__(self, segments=None):
        self.calls = []
        self.segments = segments

    def transcribe(self, audio_path, language=None, multilingual=False):
        self.calls.append((language, multilingual))
        if self.segments is not None:
            return self.segments
        return MockTranscriptionService().transcribe(audio_path, language)


# --------------------------------------------------------------- languages
async def test_languages_endpoint_lists_indian_languages_first(tmp_path, monkeypatch):
    async with api(tmp_path, monkeypatch) as c:
        langs = (await c.get("/languages")).json()["languages"]
    assert [x["code"] for x in langs[:4]] == ["en", "hi", "mr", "gu"]
    assert len(langs) == 100


async def test_marathi_mixed_meeting_settings_are_stored_and_used(tmp_path, monkeypatch):
    ts = RecordingTranscriber()
    async with api(tmp_path, monkeypatch, ts=ts) as c:
        cid = await upload_and_process(c, language="mr", multilingual="true")
        data = (await c.get(f"/conversations/{cid}")).json()
    assert ts.calls == [("mr", True)]
    assert data["language"] == "mr" and data["multilingual"] is True
    assert data["detected_language"] == "mr" and data["detected_language_name"] == "Marathi"


async def test_auto_language_and_invalid_language(tmp_path, monkeypatch):
    ts = RecordingTranscriber()
    async with api(tmp_path, monkeypatch, ts=ts) as c:
        await upload_and_process(c, language="auto")
        bad = await c.post("/conversations", data={"language": "klingon"},
                           files={"audio_file": ("m.wav", _make_wav_bytes(), "audio/wav")})
    assert ts.calls == [(None, False)]
    assert bad.status_code == 400 and bad.json()["detail"]["error"] == "INVALID_LANGUAGE"


async def test_summary_is_written_in_the_meeting_language(tmp_path, monkeypatch):
    ss = MockSummarizationService()
    async with api(tmp_path, monkeypatch, ss=ss) as c:
        await upload_and_process(c, language="gu")
        assert ss.last_language_name == "Gujarati"
    ss2 = MockSummarizationService()
    async with api(tmp_path, monkeypatch, ss=ss2, summary_language="en") as c:   # forced by setting
        await upload_and_process(c, language="gu")
        assert ss2.last_language_name == "English"


# ------------------------------------------------------------ unclear speech
async def test_unclear_speech_is_flagged_with_reasons(tmp_path, monkeypatch):
    segs = [
        TranscriptSegment(0, 5, "clear words here", confidence=-0.2, no_speech_prob=0.01, language="en"),
        TranscriptSegment(5, 10, "mumbled stuff", confidence=-1.6, no_speech_prob=0.8, language="en"),
        TranscriptSegment(10, 15, "also fine", confidence=-0.3, language="en"),
    ]
    ds = type("D", (), {"diarize": lambda self, p, num_speakers=None: [
        SpeakerInterval("SPEAKER_00", 0, 15), SpeakerInterval("SPEAKER_01", 10, 15)]})()
    async with api(tmp_path, monkeypatch, ts=RecordingTranscriber(segs), ds=ds) as c:
        cid = await upload_and_process(c)
        data = (await c.get(f"/conversations/{cid}")).json()
    by_text = {s["text"]: s for s in data["segments"]}
    assert by_text["clear words here"]["is_unclear"] is False
    bad = by_text["mumbled stuff"]
    assert bad["is_unclear"] and {"low_confidence", "background_noise"} <= set(bad["unclear_reasons"])
    assert bad["clarity_percent"] == 20
    assert "overlapping_speech" in by_text["also fine"]["unclear_reasons"]   # 2nd speaker talking over it
    q = data["quality"]
    assert q["unclear_segment_count"] == 2 and q["segment_count"] == 3
    assert {r["code"] for r in q["reasons"]} >= {"low_confidence", "overlapping_speech"}


# -------------------------------------------------- one person instead of two
class CountingTranscriber:
    calls = 0

    def transcribe(self, audio_path, language=None):
        CountingTranscriber.calls += 1
        return [TranscriptSegment(0, 50, "first person talking for a while", confidence=-0.2, language="en"),
                TranscriptSegment(50, 100, "second person answering back", confidence=-0.2, language="en")]


class HintAwareDiarizer:
    """Finds one speaker unless told there are two (like pyannote with num_speakers=2)."""

    def diarize(self, audio_path, num_speakers=None):
        if num_speakers == 2:
            return [SpeakerInterval("SPEAKER_00", 0, 50), SpeakerInterval("SPEAKER_01", 50, 100)]
        return [SpeakerInterval("SPEAKER_00", 0, 100)]


async def test_redetect_speakers_fixes_single_speaker_without_retranscribing(tmp_path, monkeypatch):
    CountingTranscriber.calls = 0
    async with api(tmp_path, monkeypatch, ts=CountingTranscriber(), ds=HintAwareDiarizer()) as c:
        cid = await upload_and_process(c)
        before = (await c.get(f"/conversations/{cid}")).json()
        assert len(before["speakers"]) == 1
        assert before["quality"]["single_speaker_warning"] is True       # UI shows the hint

        r = await c.post(f"/conversations/{cid}/redetect-speakers", params={"speaker_count": 2})
        assert r.status_code == 202
        after = (await c.get(f"/conversations/{cid}")).json()

    assert after["processing_status"] == "complete"
    assert len(after["speakers"]) == 2
    assert after["speaker_count_hint"] == 2
    assert [s["text"] for s in after["segments"]] == [s["text"] for s in before["segments"]]
    assert {s["speaker_system_label"] for s in after["segments"]} == {"SPEAKER_00", "SPEAKER_01"}
    assert after["quality"]["single_speaker_warning"] is False
    assert CountingTranscriber.calls == 1                      # transcript was reused


async def test_redetect_validation(tmp_path, monkeypatch):
    async with api(tmp_path, monkeypatch) as c:
        r = await c.post("/conversations", files={"audio_file": ("m.wav", _make_wav_bytes(), "audio/wav")})
        cid = r.json()["id"]
        no_transcript = await c.post(f"/conversations/{cid}/redetect-speakers", params={"speaker_count": 2})
        bad_count = await c.post(f"/conversations/{cid}/redetect-speakers", params={"speaker_count": 99})
        missing = await c.post("/conversations/nope/redetect-speakers")
    assert no_transcript.status_code == 409 and no_transcript.json()["detail"]["error"] == "NO_TRANSCRIPT"
    assert bad_count.status_code == 400
    assert missing.status_code == 404


async def _make_conv(db, path):
    cid = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    await db.execute("INSERT INTO conversations (id,title,created_at,processing_status,consent_granted_at) VALUES (?,?,?,?,?)",
                     (cid, "t", now, "uploading", now))
    await db.execute("INSERT INTO audio_files (id,conversation_id,file_path,original_filename,format,size_bytes) VALUES (?,?,?,?,?,?)",
                     (str(uuid.uuid4()), cid, path, "a.wav", "wav", 1))
    await db.commit()
    return cid


class OnePassThenSensitive:
    def __init__(self, relaxed_result):
        self.calls, self.relaxed_result = [], relaxed_result

    def diarize(self, audio_path, num_speakers=None, relaxed=False):
        self.calls.append((num_speakers, relaxed))
        return self.relaxed_result if relaxed else [SpeakerInterval("SPEAKER_00", 0, 100)]


async def test_sensitive_second_pass_finds_the_quiet_second_person(db, sample_audio_path, mock_summarization):
    two = [SpeakerInterval("SPEAKER_00", 0, 50), SpeakerInterval("SPEAKER_01", 50, 100)]
    ds = OnePassThenSensitive(two)
    cid = await _make_conv(db, sample_audio_path)
    job = job_control.start_job(cid)          # the real API always creates one (it carries the notes)
    events = [e async for e in run_pipeline(
        db=db, conversation_id=cid, audio_path=sample_audio_path,
        transcription_service=CountingTranscriber(), diarization_service=ds,
        summarization_service=mock_summarization, job=job,
        audio_preparer=lambda p: (p, 120.0))]        # 2-minute recording
    job_control.finish_job(cid)
    assert events[-1]["step"] == "complete"
    assert ds.calls == [(None, False), (None, True)]
    rows = await db.execute_fetchall("SELECT COUNT(*) FROM speakers WHERE conversation_id=?", (cid,))
    assert rows[0][0] == 2
    note = (await db.execute_fetchall("SELECT notes FROM conversations WHERE id=?", (cid,)))[0][0]
    assert "more sensitive" in note


async def test_sensitive_pass_skipped_when_user_gave_speaker_count_or_audio_short(db, sample_audio_path, mock_summarization):
    ds = OnePassThenSensitive([SpeakerInterval("SPEAKER_00", 0, 50), SpeakerInterval("SPEAKER_01", 50, 100)])
    cid = await _make_conv(db, sample_audio_path)
    _ = [e async for e in run_pipeline(
        db=db, conversation_id=cid, audio_path=sample_audio_path,
        transcription_service=CountingTranscriber(), diarization_service=ds,
        summarization_service=mock_summarization, speaker_count_hint=1,
        audio_preparer=lambda p: (p, 120.0))]
    assert ds.calls == [(1, False)]                  # user said 1 speaker: respected

    ds2 = OnePassThenSensitive([SpeakerInterval("SPEAKER_00", 0, 50), SpeakerInterval("SPEAKER_01", 50, 100)])
    cid2 = await _make_conv(db, sample_audio_path)
    _ = [e async for e in run_pipeline(
        db=db, conversation_id=cid2, audio_path=sample_audio_path,
        transcription_service=CountingTranscriber(), diarization_service=ds2,
        summarization_service=mock_summarization, audio_preparer=lambda p: (p, 40.0))]
    assert ds2.calls == [(None, False)]              # too short to retry


async def test_sensitive_pass_ignores_tiny_noise_speaker(db, sample_audio_path, mock_summarization):
    noisy = [SpeakerInterval("SPEAKER_00", 0, 99), SpeakerInterval("SPEAKER_01", 99, 100)]   # 1 s blip
    ds = OnePassThenSensitive(noisy)
    cid = await _make_conv(db, sample_audio_path)
    _ = [e async for e in run_pipeline(
        db=db, conversation_id=cid, audio_path=sample_audio_path,
        transcription_service=CountingTranscriber(), diarization_service=ds,
        summarization_service=mock_summarization, audio_preparer=lambda p: (p, 120.0))]
    rows = await db.execute_fetchall("SELECT COUNT(*) FROM speakers WHERE conversation_id=?", (cid,))
    assert rows[0][0] == 1                           # not treated as a real second person


async def test_failed_speaker_detection_leaves_a_visible_note(tmp_path, monkeypatch):
    class Broken:
        def diarize(self, p, num_speakers=None):
            raise RuntimeError("gated model")

    async with api(tmp_path, monkeypatch, ds=Broken(), diarization_fallback=True) as c:
        cid = await upload_and_process(c)
        data = (await c.get(f"/conversations/{cid}")).json()
    assert data["processing_status"] == "complete"
    assert "Speaker detection was unavailable" in data["notes"]
    assert len(data["speakers"]) == 1


# ------------------------------------------------------- summary translation
async def test_translate_summary_is_cached_and_cleared_on_regenerate(tmp_path, monkeypatch):
    ss = MockSummarizationService()
    async with api(tmp_path, monkeypatch, ss=ss) as c:
        cid = await upload_and_process(c, language="mr")

        r = await c.post(f"/conversations/{cid}/summary/translate", json={"language": "hi"})
        assert r.status_code == 200
        body = r.json()
        assert body["language_name"] == "Hindi" and body["overview"].startswith("[Hindi]")
        assert body["action_items"][0]["text"].startswith("[Hindi]")

        again = await c.post(f"/conversations/{cid}/summary/translate", json={"language": "hi"})
        assert again.json()["overview"] == body["overview"] and ss.translate_calls == 1   # from cache
        await c.post(f"/conversations/{cid}/summary/translate", json={"language": "hi", "force": True})
        assert ss.translate_calls == 2

        await c.post(f"/conversations/{cid}/summary/translate", json={"language": "gu"})
        data = (await c.get(f"/conversations/{cid}")).json()
        assert {t["language"] for t in data["summary_translations"]} == {"hi", "gu"}
        assert data["summary_language"] == "mr"

        assert (await c.post(f"/conversations/{cid}/summary/regenerate")).status_code == 200
        data = (await c.get(f"/conversations/{cid}")).json()
        assert data["summary_translations"] == []          # stale translations removed


async def test_translate_errors(tmp_path, monkeypatch):
    async with api(tmp_path, monkeypatch, ss=MockSummarizationService(should_fail="unavailable")) as c:
        cid = await upload_and_process(c)                  # summary fails -> none stored
        none_yet = await c.post(f"/conversations/{cid}/summary/translate", json={"language": "hi"})
    assert none_yet.status_code == 409 and none_yet.json()["detail"]["error"] == "NO_SUMMARY"

    async with api(tmp_path, monkeypatch) as c:
        cid = await upload_and_process(c)
        bad = await c.post(f"/conversations/{cid}/summary/translate", json={"language": "xx"})
    assert bad.status_code == 400


async def test_small_gpu_mode_frees_whisper_before_diarization(db, sample_audio_path, mock_summarization):
    order = []

    class T(CountingTranscriber):
        def release_gpu(self):
            order.append("released")

    class D:
        def diarize(self, audio_path, num_speakers=None):
            order.append("diarize")
            return [SpeakerInterval("SPEAKER_00", 0, 100)]

    cid = await _make_conv(db, sample_audio_path)
    _ = [e async for e in run_pipeline(
        db=db, conversation_id=cid, audio_path=sample_audio_path, transcription_service=T(),
        diarization_service=D(), summarization_service=mock_summarization, parallel=False)]
    assert order == ["released", "diarize"]
