"""The pipeline must not block the event loop and must overlap ASR with diarization."""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, timezone

from app.models import SpeakerInterval, TranscriptSegment
from app.pipeline import run_pipeline


class SlowTranscriber:
    def transcribe(self, audio_path, language=None):
        time.sleep(1.0)  # blocking, like real Whisper
        return [TranscriptSegment(start=0.0, end=1.0, text="hi", language="en")]


class SlowDiarizer:
    def diarize(self, audio_path, num_speakers=None):
        time.sleep(1.0)
        return [SpeakerInterval(speaker_label="SPEAKER_00", start=0.0, end=1.0)]


async def test_no_event_loop_block_and_parallel(db, sample_audio_path, mock_summarization):
    cid = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    await db.execute(
        "INSERT INTO conversations (id,title,created_at,processing_status,consent_granted_at) VALUES (?,?,?,?,?)",
        (cid, "t", now, "uploading", now),
    )
    await db.execute(
        "INSERT INTO audio_files (id,conversation_id,file_path,original_filename,format,size_bytes) VALUES (?,?,?,?,?,?)",
        (str(uuid.uuid4()), cid, sample_audio_path, "a.wav", "wav", 1),
    )
    await db.commit()

    ticks = 0

    async def heartbeat():  # would stall if the loop were blocked
        nonlocal ticks
        while True:
            await asyncio.sleep(0.05)
            ticks += 1

    hb = asyncio.create_task(heartbeat())
    start = time.perf_counter()
    events = [e async for e in run_pipeline(
        db=db, conversation_id=cid, audio_path=sample_audio_path,
        transcription_service=SlowTranscriber(), diarization_service=SlowDiarizer(),
        summarization_service=mock_summarization,
    )]
    elapsed = time.perf_counter() - start
    hb.cancel()

    assert events[-1]["step"] == "complete"
    assert ticks >= 10, "event loop was blocked"
    assert elapsed < 1.8, f"ASR and diarization did not run in parallel ({elapsed:.2f}s)"
