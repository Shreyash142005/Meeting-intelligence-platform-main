"""Stop button + time estimates."""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, timezone

import pytest

from app.lib import job_control
from app.lib.timing import TimingStats, snapshot
from app.models import SpeakerInterval, TranscriptSegment
from app.pipeline import run_pipeline
from tests.integration.test_create_conversation import client  # noqa: F401  (shared API fixture)


class SlowIgnoringCancel:
    """Worst case: a worker that never checks the cancel flag."""
    def transcribe(self, audio_path, language=None):
        time.sleep(1.5)
        return [TranscriptSegment(start=0.0, end=1.0, text="hi", language="en")]


class QuickDiarizer:
    def diarize(self, audio_path, num_speakers=None):
        return [SpeakerInterval(speaker_label="SPEAKER_00", start=0.0, end=1.0)]


async def _make_conversation(db, audio_path):
    cid = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    await db.execute(
        "INSERT INTO conversations (id,title,created_at,processing_status,consent_granted_at) VALUES (?,?,?,?,?)",
        (cid, "t", now, "uploading", now),
    )
    await db.execute(
        "INSERT INTO audio_files (id,conversation_id,file_path,original_filename,format,size_bytes) VALUES (?,?,?,?,?,?)",
        (str(uuid.uuid4()), cid, audio_path, "a.wav", "wav", 1),
    )
    await db.commit()
    return cid


async def test_stop_returns_quickly_and_marks_cancelled(db, sample_audio_path, mock_summarization):
    cid = await _make_conversation(db, sample_audio_path)
    job = job_control.start_job(cid)

    async def press_stop():
        await asyncio.sleep(0.3)
        assert job_control.request_cancel(cid)

    stopper = asyncio.create_task(press_stop())
    t0 = time.perf_counter()
    events = [e async for e in run_pipeline(
        db=db, conversation_id=cid, audio_path=sample_audio_path,
        transcription_service=SlowIgnoringCancel(), diarization_service=QuickDiarizer(),
        summarization_service=mock_summarization, job=job,
    )]
    elapsed = time.perf_counter() - t0
    await stopper
    job_control.finish_job(cid)

    assert elapsed < 1.0, f"Stop took {elapsed:.2f}s"
    assert events[-1]["status"] == "cancelled"
    row = await db.execute_fetchall(
        "SELECT processing_status, error_message FROM conversations WHERE id = ?", (cid,))
    assert row[0][0] == "cancelled"


async def test_cancelled_conversation_can_be_resumed(db, sample_audio_path, mock_summarization):
    cid = await _make_conversation(db, sample_audio_path)
    job = job_control.start_job(cid)
    job.cancel_event.set()
    _ = [e async for e in run_pipeline(
        db=db, conversation_id=cid, audio_path=sample_audio_path,
        transcription_service=SlowIgnoringCancel(), diarization_service=QuickDiarizer(),
        summarization_service=mock_summarization, job=job)]
    job_control.finish_job(cid)

    events = [e async for e in run_pipeline(
        db=db, conversation_id=cid, audio_path=sample_audio_path,
        transcription_service=SlowIgnoringCancel(), diarization_service=QuickDiarizer(),
        summarization_service=mock_summarization)]
    assert events[-1]["step"] == "complete"


async def test_diarization_failure_falls_back_to_single_speaker(db, sample_audio_path, mock_summarization):
    class Broken:
        def diarize(self, audio_path, num_speakers=None):
            raise RuntimeError("gated model")

    class Fast:
        def transcribe(self, audio_path, language=None):
            return [TranscriptSegment(start=0.0, end=1.0, text="hello", language="en")]

    cid = await _make_conversation(db, sample_audio_path)
    events = [e async for e in run_pipeline(
        db=db, conversation_id=cid, audio_path=sample_audio_path,
        transcription_service=Fast(), diarization_service=Broken(),
        summarization_service=mock_summarization, diarization_fallback=True)]
    assert events[-1]["step"] == "complete"
    rows = await db.execute_fetchall("SELECT system_label FROM speakers WHERE conversation_id=?", (cid,))
    assert [r[0] for r in rows] == ["SPEAKER_00"]


def test_estimate_unknown_until_audio_length_is_known():
    job = job_control.JobState(conversation_id="x")
    snap = snapshot(job, TimingStats())
    assert snap["remaining_seconds"] is None


def test_estimate_scales_with_audio_and_learns(tmp_path):
    stats = TimingStats(tmp_path / "t.json")
    job = job_control.JobState(conversation_id="x", audio_seconds=1200.0)
    base = snapshot(job, stats)["remaining_seconds"]
    assert base > 0
    stats.record("asr_rtf:cpu", 0.02)   # machine turned out much faster
    stats.record("diar_rtf:cpu", 0.02)
    assert snapshot(job, stats)["remaining_seconds"] < base
    # persisted
    assert TimingStats(tmp_path / "t.json").has_history("asr_rtf:cpu")


def test_live_progress_refines_estimate():
    job = job_control.JobState(conversation_id="x", audio_seconds=600.0)
    job.asr_t0 = time.time() - 20
    job.asr_pct = 0.5          # half done after 20 s -> ~20 s left
    job.diar_enabled = False
    snap = snapshot(job, TimingStats())
    assert snap["confident"] is True
    assert 35 < snap["remaining_seconds"] < 60   # ~20 s ASR + ~24 s post/summary


class TestCancelEndpoint:
    @pytest.mark.asyncio
    async def test_unknown_conversation_404(self, client):
        r = await client.post("/conversations/nope/cancel")
        assert r.status_code == 404

    @pytest.mark.asyncio
    async def test_running_job_is_cancelled(self, client):
        created = await client.post(
            "/conversations", files={"audio_file": ("a.wav", b"\x00" * 100, "audio/wav")})
        cid = created.json()["id"]
        job = job_control.start_job(cid)
        r = await client.post(f"/conversations/{cid}/cancel")
        assert r.status_code == 202
        assert job.cancel_event.is_set()
        detail = (await client.get(f"/conversations/{cid}")).json()
        assert detail["progress"]["cancel_requested"] is True
        job_control.finish_job(cid)

    @pytest.mark.asyncio
    async def test_not_running_marks_cancelled_then_409(self, client):
        created = await client.post(
            "/conversations", files={"audio_file": ("a.wav", b"\x00" * 100, "audio/wav")})
        cid = created.json()["id"]
        assert (await client.post(f"/conversations/{cid}/cancel")).json()["status"] == "cancelled"
        assert (await client.post(f"/conversations/{cid}/cancel")).status_code == 409
        assert (await client.get(f"/conversations/{cid}")).json()["progress"] is None


def test_overrun_keeps_estimate_growing_instead_of_freezing():
    """Regression: ETA froze at '~3 s' when the job ran far longer than predicted."""
    job = job_control.JobState(conversation_id="x", audio_seconds=2091.0, asr_device="cuda")  # ~90 s predicted
    job.diar_enabled = False
    job.asr_t0 = time.time() - 400          # way past the ~90 s prediction, no live progress
    first = snapshot(job, TimingStats())
    job.asr_t0 = time.time() - 800
    later = snapshot(job, TimingStats())
    assert first["overrun"] and later["overrun"]
    assert later["remaining_seconds"] > first["remaining_seconds"] > 60


def test_sequential_mode_adds_steps_parallel_takes_max():
    job = job_control.JobState(conversation_id="x", audio_seconds=1200.0)
    par = snapshot(job, TimingStats())["remaining_seconds"]
    job.parallel = False
    seq = snapshot(job, TimingStats())["remaining_seconds"]
    assert seq > par


async def test_sequential_pipeline_runs_diarization_after_transcription(db, sample_audio_path, mock_summarization):
    order: list[str] = []

    class T:
        def transcribe(self, audio_path, language=None):
            order.append("asr_start"); time.sleep(0.3); order.append("asr_end")
            return [TranscriptSegment(start=0.0, end=1.0, text="hi", language="en")]

    class D:
        def diarize(self, audio_path, num_speakers=None):
            order.append("diar_start")
            return [SpeakerInterval(speaker_label="SPEAKER_00", start=0.0, end=1.0)]

    cid = await _make_conversation(db, sample_audio_path)
    events = [e async for e in run_pipeline(
        db=db, conversation_id=cid, audio_path=sample_audio_path,
        transcription_service=T(), diarization_service=D(),
        summarization_service=mock_summarization, parallel=False)]
    assert events[-1]["step"] == "complete"
    assert order == ["asr_start", "asr_end", "diar_start"]


class TestInstantStop:
    @pytest.mark.asyncio
    async def test_cancel_marks_cancelled_immediately(self, client):
        created = await client.post(
            "/conversations", files={"audio_file": ("a.wav", b"\x00" * 100, "audio/wav")})
        cid = created.json()["id"]
        job_control.start_job(cid)
        r = await client.post(f"/conversations/{cid}/cancel")
        assert r.json()["status"] == "cancelled"
        detail = (await client.get(f"/conversations/{cid}")).json()
        assert detail["processing_status"] == "cancelled"
        job_control.finish_job(cid)

    @pytest.mark.asyncio
    async def test_history_lists_cancelled_conversations(self, client):
        created = await client.post(
            "/conversations", files={"audio_file": ("a.wav", b"\x00" * 100, "audio/wav")})
        cid = created.json()["id"]
        await client.post(f"/conversations/{cid}/cancel")
        items = (await client.get("/conversations")).json()["items"]
        assert any(i["id"] == cid and i["processing_status"] == "cancelled" for i in items)


def test_whisper_retries_with_smaller_batch_before_using_cpu():
    from app.services.whisper_service import WhisperService

    svc = WhisperService(device="cuda", batch_size=16)
    svc._batch_size = 16
    calls = []

    def fake(audio_path, language, duration, progress_cb, cancel_event, multilingual=False):
        calls.append(svc._batch_size)
        if len(calls) < 3:
            raise RuntimeError("CUDA failed with error out of memory")
        return ["ok"]

    svc._transcribe_once = fake
    assert svc.transcribe("x.wav") == ["ok"]
    assert calls == [16, 8, 4]
    assert svc.device == "cuda"      # still on the GPU
