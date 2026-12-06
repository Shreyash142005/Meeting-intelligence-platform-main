"""Processing pipeline orchestrator.

Orchestrates: Uploading → Transcribing → Diarizing → Analyzing → Summarizing → Complete.
Updates conversation status in DB after each step.
On failure: sets status='failed', stores error_message, keeps last_completed_step.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import time
import uuid
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Literal

import aiosqlite

from app.lib.analytics import compute_analytics
from app.lib.clarity import assess, overlap_with_other_speakers
from app.lib.languages import LANGUAGES, language_name
from app.lib.audio_prep import AudioPrepError, prepare_audio
from app.lib.diarization import DiarizationService
from app.lib.job_control import CANCEL_MESSAGE, CancelledByUser, JobState
from app.lib.summarization import (
    RateLimitError,
    ServiceUnavailableError,
    SummarizationService,
)
from app.lib.transcription import TranscriptionService
from app.lib.transcript_merger import merge
from app.models import LabelledSegment, SpeakerInterval

logger = logging.getLogger(__name__)

PIPELINE_STEPS = [
    "uploading",
    "transcribing",
    "diarizing",
    "analyzing",
    "summarizing",
    "complete",
]


async def _update_status(
    db: aiosqlite.Connection,
    conversation_id: str,
    status: str,
    last_completed: str | None = None,
    error_msg: str | None = None,
) -> None:
    """Update conversation processing status in the database."""
    await db.execute(
        """UPDATE conversations
           SET processing_status = ?,
               last_completed_step = COALESCE(?, last_completed_step),
               error_message = ?
           WHERE id = ?""",
        (status, last_completed, error_msg, conversation_id),
    )
    await db.commit()


def _compute_transcript_hash(segments: list[LabelledSegment]) -> str:
    """SHA-256 hash of concatenated segment texts for change detection."""
    text = "".join(s.segment.text for s in segments)
    return hashlib.sha256(text.encode()).hexdigest()


def _consume_task_error(task: "asyncio.Future") -> None:
    """Silence 'exception was never retrieved' for abandoned background tasks."""
    if not task.cancelled():
        task.exception()


def _speaker_talk_seconds(intervals) -> dict[str, float]:
    talk: dict[str, float] = {}
    for iv in intervals:
        talk[iv.speaker_label] = talk.get(iv.speaker_label, 0.0) + max(0.0, iv.end - iv.start)
    return talk


def _meaningful_speakers(intervals) -> list[str]:
    """Speakers who really talked (>= 8 s and >= 3 % of all speech); ignores tiny noise clusters."""
    talk = _speaker_talk_seconds(intervals)
    total = sum(talk.values())
    return [k for k, v in talk.items() if v >= max(8.0, 0.03 * total)]


def _flag_unclear(labelled, intervals, logprob_threshold: float):
    """Attach 'why this may be unclear' reasons to every segment."""
    out = []
    for ls in labelled:
        seg = ls.segment
        overlap = overlap_with_other_speakers(seg.start, seg.end, ls.speaker_label, intervals)
        out.append(replace(ls, unclear_reasons=assess(seg, overlap, logprob_threshold)))
    return out


def _dominant_language(labelled) -> str | None:
    weight: Counter = Counter()
    for ls in labelled:
        if ls.segment.language:
            weight[ls.segment.language] += max(0.1, ls.segment.end - ls.segment.start)
    return weight.most_common(1)[0][0] if weight else None


def _resolve_summary_language(setting: str, selected: str | None, detected: str | None) -> str | None:
    setting = (setting or "auto").strip().lower()
    if setting != "auto" and setting in LANGUAGES:
        return setting
    return selected or detected


def _supported_kwargs(func, **candidates):
    """Keep only the keyword arguments that `func` actually accepts (mocks stay simple)."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return {}
    return {k: v for k, v in candidates.items() if k in params and v is not None}


def _transcribe_sync(service, audio_path: str, language: str | None, duration: float | None,
                     job: JobState | None = None, timing=None, multilingual: bool = False):
    t0 = time.perf_counter()
    kwargs = _supported_kwargs(
        service.transcribe,
        duration_seconds=duration,
        progress_cb=job.set_asr_progress if job else None,
        cancel_event=job.cancel_event if job else None,
        multilingual=True if multilingual else None,
    )
    result = service.transcribe(audio_path, language=language, **kwargs)
    if job:
        job.asr_done = True
    if timing is not None and duration and duration > 30:
        timing.record(f"asr_rtf:{getattr(service, 'device', 'cpu')}", (time.perf_counter() - t0) / duration)
    return result


def _diarize_sync(service, audio_path: str, hint: int | None, job: JobState | None = None,
                  timing=None, duration: float | None = None):
    t0 = time.perf_counter()
    if job:
        job.diar_t0 = time.time()
    kwargs = _supported_kwargs(service.diarize, cancel_event=job.cancel_event if job else None)
    result = service.diarize(audio_path, num_speakers=hint, **kwargs)

    # Only ONE speaker found in a longer recording (typical for a laptop mic where one voice is
    # quieter): try again with more sensitive settings and keep that result only if it clearly
    # finds a second real speaker.
    if hint is None and (duration or 0) >= 90 and len(_meaningful_speakers(result)) < 2:
        relaxed = _supported_kwargs(service.diarize, cancel_event=job.cancel_event if job else None, relaxed=True)
        if "relaxed" in relaxed:
            retry = service.diarize(audio_path, num_speakers=None, **relaxed)
            if len(_meaningful_speakers(retry)) >= 2:
                logger.info("Sensitive speaker detection found %d speakers (first pass: 1)", len(_meaningful_speakers(retry)))
                result = retry
                if job is not None:
                    job.notes.append("Speaker detection was re-run with more sensitive settings and found more than one speaker.")
    if job:
        job.diar_done = True
        job.diar_device = getattr(service, "device", "cpu")
    if timing is not None and duration and duration > 30:
        timing.record(f"diar_rtf:{getattr(service, 'device', 'cpu')}", (time.perf_counter() - t0) / duration)
    return result


async def _sleep_cancellable(seconds: float, job: JobState | None) -> None:
    """Sleep, but wake immediately when the user presses Stop."""
    end = time.monotonic() + seconds
    while (remaining := end - time.monotonic()) > 0:
        if job is not None and job.cancel_event.is_set():
            raise CancelledByUser()
        await asyncio.sleep(min(0.5, remaining))


async def _await_cancellable(task: "asyncio.Future", job: JobState | None):
    """Await a worker-thread future but return control within ~0.25 s of a Stop request.

    Threads cannot be killed; they stop at their next checkpoint (next Whisper
    segment / pyannote batch) because they watch the same cancel flag.
    """
    if job is None:
        return await task
    while True:
        done, _ = await asyncio.wait({task}, timeout=0.25)
        if done:
            return task.result()
        if job.cancel_event.is_set():
            task.add_done_callback(_consume_task_error)
            raise CancelledByUser()


async def _run_pipeline_inner(
    db: aiosqlite.Connection,
    conversation_id: str,
    audio_path: str,
    transcription_service: TranscriptionService,
    diarization_service: DiarizationService,
    summarization_service: SummarizationService,
    speaker_count_hint: int | None = None,
    is_debate: bool = False,
    language: str | None = None,
    low_confidence_threshold: float = 0.5,
    start_from: str | None = None,
    audio_preparer=prepare_audio,
    job: JobState | None = None,
    timing=None,
    diarization_fallback: bool = False,
    parallel: bool = True,
    multilingual: bool = False,
    summary_language: str = "auto",
    unclear_logprob: float = -1.0,
    reuse_transcript: bool = False,
) -> AsyncGenerator[dict[str, Any], None]:
    """Run the full processing pipeline, yielding progress events.

    Yields dicts with shape:
        {"step": str, "status": "running"|"done"|"error", "progress_pct": float|None, "error": str|None}

    Args:
        db: Open aiosqlite connection.
        conversation_id: The conversation to process.
        audio_path: Path to the audio file.
        transcription_service: Whisper adapter.
        diarization_service: Pyannote adapter.
        summarization_service: Gemini adapter.
        speaker_count_hint: Optional speaker count.
        is_debate: Whether to use debate mode for summarization.
        language: Optional language hint for transcription.
        low_confidence_threshold: Threshold for merger confidence.
        start_from: If retrying, the step to start from.
    """
    steps_to_run = PIPELINE_STEPS[:]
    if start_from and start_from in steps_to_run:
        idx = steps_to_run.index(start_from)
        steps_to_run = steps_to_run[idx:]
    # The transcript is only held in memory until diarization has merged and saved it,
    # so a retry that starts at "diarizing" must transcribe again first.
    if reuse_transcript:
        steps_to_run = PIPELINE_STEPS[2:]          # diarizing, analyzing, summarizing, complete
    elif "diarizing" in steps_to_run and "transcribing" not in steps_to_run:
        steps_to_run = PIPELINE_STEPS[1:]

    # Shared state across steps
    transcript_segments = []
    diarization_intervals = []
    labelled_segments: list[LabelledSegment] = []
    diar_task: "asyncio.Future | None" = None
    work_path, duration = audio_path, None
    t0 = time.perf_counter()
    await db.execute("UPDATE conversations SET notes = NULL WHERE id = ?", (conversation_id,))
    await db.commit()

    if reuse_transcript:
        # "Re-detect speakers": keep the existing transcript, only redo who-said-what.
        transcript_segments = await _load_transcript(db, conversation_id)
        try:
            work_path, duration = await asyncio.to_thread(audio_preparer, audio_path)
            if job:
                job.audio_seconds = duration
        except AudioPrepError as exc:
            logger.warning("Audio prep skipped (%s); using original file", exc)
        if job:
            job.asr_done = True
            job.parallel = False
            job.phase = "diarizing"
            job.asr_device = getattr(transcription_service, "device", "cpu")
            job.diar_device = getattr(diarization_service, "device", "cpu")

    # --- Step: Transcribing (+ audio prep, + diarization started in parallel) ---
    if "transcribing" in steps_to_run:
        try:
            await _update_status(db, conversation_id, "transcribing")
            yield {"step": "transcribing", "status": "running", "progress_pct": None, "error": None}

            # 1) Decode once to 16 kHz mono WAV (also extracts audio from MP4)
            work_path, duration = audio_path, None
            if job:
                job.phase = "preparing"
                job.diar_enabled = "diarizing" in steps_to_run
                job.parallel = parallel
                job.asr_device = getattr(transcription_service, "device", "cpu")
                job.diar_device = getattr(diarization_service, "device", "cpu")
            try:
                work_path, duration = await asyncio.to_thread(audio_preparer, audio_path)
                if job:
                    job.audio_seconds = duration
                    job.phase = "transcribing"
                await db.execute(
                    "UPDATE audio_files SET duration_seconds = ? WHERE conversation_id = ?",
                    (duration, conversation_id),
                )
                await db.commit()
                logger.info("Audio prepared in %.1fs (%.0fs of audio)", time.perf_counter() - t0, duration)
            except AudioPrepError as exc:
                if audio_path.lower().endswith(".mp4"):
                    raise  # video cannot be read without ffmpeg
                logger.warning("Audio prep skipped (%s); using original file", exc)

            # 2) Start diarization in a worker thread NOW so it overlaps with Whisper
            #    (parallel mode). On small GPUs it starts after Whisper instead.
            if "diarizing" in steps_to_run and parallel:
                diar_task = asyncio.ensure_future(
                    asyncio.to_thread(
                        _diarize_sync, diarization_service, work_path,
                        speaker_count_hint, job, timing, duration,
                    )
                )
                diar_task.add_done_callback(_consume_task_error)

            # 3) Transcribe in a worker thread (never block the event loop!)
            if job:
                job.asr_t0 = time.time()
            asr_task = asyncio.ensure_future(
                asyncio.to_thread(
                    _transcribe_sync, transcription_service, work_path, language,
                    duration, job, timing, multilingual,
                )
            )
            asr_task.add_done_callback(_consume_task_error)
            transcript_segments = await _await_cancellable(asr_task, job)
            logger.info("Transcription produced %d segments", len(transcript_segments))
            if not parallel:   # small GPU: give the memory back before diarization starts
                release = getattr(transcription_service, "release_gpu", None)
                if release:
                    await asyncio.to_thread(release)

            await _update_status(db, conversation_id, "transcribing", last_completed="transcribing")
            yield {"step": "transcribing", "status": "done", "progress_pct": 100, "error": None}
        except CancelledByUser:
            raise
        except Exception as exc:
            if diar_task is not None:
                diar_task.cancel()
            error_msg = f"Transcription failed: {exc}"
            logger.error(error_msg)
            await _update_status(db, conversation_id, "failed", error_msg=error_msg)
            yield {"step": "transcribing", "status": "error", "progress_pct": None, "error": error_msg}
            return

    # --- Step: Diarizing (already running in the background; collect result) ---
    if "diarizing" in steps_to_run:
        try:
            await _update_status(db, conversation_id, "diarizing")
            yield {"step": "diarizing", "status": "running", "progress_pct": None, "error": None}

            if job:
                job.phase = "diarizing"
            if diar_task is None:  # sequential mode (or transcribing step skipped)
                diar_task = asyncio.ensure_future(
                    asyncio.to_thread(
                        _diarize_sync, diarization_service, work_path,
                        speaker_count_hint, job, timing, duration,
                    )
                )
                diar_task.add_done_callback(_consume_task_error)
            try:
                diarization_intervals = await _await_cancellable(diar_task, job)
            except CancelledByUser:
                raise
            except Exception as diar_exc:
                if not diarization_fallback:
                    raise
                # Keep the transcript usable even if speaker detection is unavailable
                logger.warning(
                    "Diarization unavailable (%s). Continuing with a single speaker. "
                    "Fix the cause (see message above) to get speaker labels.", diar_exc,
                )
                end = max((s.end for s in transcript_segments), default=1.0)
                diarization_intervals = [SpeakerInterval(speaker_label="SPEAKER_00", start=0.0, end=end)]
                if job is not None:
                    job.notes.append(
                        f"Speaker detection was unavailable ({str(diar_exc)[:140]}), so all speech is shown as one speaker. "
                        "Fix the cause, then use 'Re-detect speakers'."
                    )
                if job:
                    job.diar_done = True
            logger.info("Diarization produced %d intervals", len(diarization_intervals))

            labelled_segments = merge(
                transcript_segments, diarization_intervals, low_confidence_threshold
            )
            labelled_segments = _flag_unclear(labelled_segments, diarization_intervals, unclear_logprob)
            detected = _dominant_language(labelled_segments)
            await db.execute(
                "UPDATE conversations SET detected_language = ?, notes = ? WHERE id = ?",
                (detected, "\n".join(job.notes) if job and job.notes else None, conversation_id),
            )
            await _save_speakers_and_segments(db, conversation_id, labelled_segments)

            await _update_status(db, conversation_id, "diarizing", last_completed="diarizing")
            logger.info("Transcribe+diarize finished %.1fs after start", time.perf_counter() - t0)
            yield {"step": "diarizing", "status": "done", "progress_pct": 100, "error": None}
        except CancelledByUser:
            raise
        except Exception as exc:
            error_msg = f"Diarization failed: {exc}"
            logger.error(error_msg)
            await _update_status(db, conversation_id, "failed", error_msg=error_msg)
            yield {"step": "diarizing", "status": "error", "progress_pct": None, "error": error_msg}
            return

    # --- Step: Analyzing ---
    if "analyzing" in steps_to_run:
        try:
            if job:
                job.phase = "analyzing"
            await _update_status(db, conversation_id, "analyzing")
            yield {"step": "analyzing", "status": "running", "progress_pct": None, "error": None}

            # Get total duration from audio file record
            row = await db.execute_fetchall(
                "SELECT duration_seconds FROM audio_files WHERE conversation_id = ?",
                (conversation_id,),
            )
            total_duration = row[0][0] if row and row[0][0] else 0.0

            # If we need to reload segments from DB (retry scenario)
            if not labelled_segments:
                labelled_segments = await _load_labelled_segments(db, conversation_id)

            analytics = compute_analytics(labelled_segments, total_duration)

            # Save analytics to DB
            await _save_analytics(db, conversation_id, analytics)

            await _update_status(db, conversation_id, "analyzing", last_completed="analyzing")
            yield {"step": "analyzing", "status": "done", "progress_pct": 100, "error": None}
        except CancelledByUser:
            raise
        except Exception as exc:
            error_msg = f"Analytics failed: {exc}"
            logger.error(error_msg)
            await _update_status(db, conversation_id, "failed", error_msg=error_msg)
            yield {"step": "analyzing", "status": "error", "progress_pct": None, "error": error_msg}
            return

    # --- Step: Summarizing ---
    if "summarizing" in steps_to_run:
        max_summarize_attempts = 3
        for s_attempt in range(max_summarize_attempts):
            try:
                if job:
                    job.phase = "summarizing"
                    job.summary_t0 = time.time()
                await _update_status(db, conversation_id, "summarizing")
                yield {"step": "summarizing", "status": "running", "progress_pct": None, "error": None}

                if not labelled_segments:
                    labelled_segments = await _load_labelled_segments(db, conversation_id)

                # Build speaker name map
                speaker_rows = await db.execute_fetchall(
                    "SELECT system_label, display_name FROM speakers WHERE conversation_id = ?",
                    (conversation_id,),
                )
                speaker_names = {r[0]: r[1] for r in speaker_rows}

                mode: Literal["meeting", "debate"] = "debate" if is_debate else "meeting"
                summary_code = _resolve_summary_language(
                    summary_language, language, _dominant_language(labelled_segments)
                )
                sum_kwargs = _supported_kwargs(
                    summarization_service.summarize, language_name=language_name(summary_code)
                )
                t_sum = time.perf_counter()
                sum_task = asyncio.ensure_future(
                    asyncio.to_thread(
                        lambda: summarization_service.summarize(
                            labelled_segments, speaker_names, mode, **sum_kwargs
                        )
                    )
                )
                sum_task.add_done_callback(_consume_task_error)
                summary = await _await_cancellable(sum_task, job)
                if timing is not None:
                    timing.record("summary_s", time.perf_counter() - t_sum)

                # Save summary to DB
                transcript_hash = _compute_transcript_hash(labelled_segments)
                await _save_summary(
                    db, conversation_id, summary, transcript_hash,
                    model_used=getattr(summarization_service, "_model_name", "gemini"),
                )
                await db.execute(
                    "UPDATE conversations SET summary_language = ? WHERE id = ?",
                    (summary_code, conversation_id),
                )
                await db.commit()
                await db.execute("DELETE FROM summary_translations WHERE conversation_id = ?", (conversation_id,))
                await db.commit()

                await _update_status(db, conversation_id, "complete", last_completed="summarizing")
                yield {"step": "summarizing", "status": "done", "progress_pct": 100, "error": None}
                break  # success, exit retry loop
            except RateLimitError as exc:
                if s_attempt < max_summarize_attempts - 1:
                    # Gemini asks us to wait ~20-60 s; a 10 s wait always failed again
                    wait = max(5, min(exc.retry_after_seconds, 45))
                    logger.warning("Summarization rate-limited, retrying in %ds (attempt %d/%d)", wait, s_attempt + 1, max_summarize_attempts)
                    yield {"step": "summarizing", "status": "running", "progress_pct": None, "error": f"Rate limited, retrying in {wait}s..."}
                    await _sleep_cancellable(wait, job)
                    continue
                error_msg = f"Summary delayed: {exc}"
                logger.warning(error_msg)
                # Keep conversation complete and accessible!
                await _update_status(db, conversation_id, "complete", last_completed="analyzing", error_msg=error_msg)
                yield {"step": "summarizing", "status": "error", "progress_pct": None, "error": error_msg}
                break
            except CancelledByUser:
                raise
            except (ServiceUnavailableError, Exception) as exc:
                error_msg = f"Summary pending: {exc}"
                logger.warning(error_msg)
                # Keep conversation complete and accessible!
                await _update_status(db, conversation_id, "complete", last_completed="analyzing", error_msg=error_msg)
                yield {"step": "summarizing", "status": "error", "progress_pct": None, "error": error_msg}
                break

    # Final done event
    yield {"step": "complete", "status": "done", "progress_pct": 100, "error": None}


async def run_pipeline(
    db: aiosqlite.Connection,
    conversation_id: str,
    audio_path: str,
    transcription_service: TranscriptionService,
    diarization_service: DiarizationService,
    summarization_service: SummarizationService,
    speaker_count_hint: int | None = None,
    is_debate: bool = False,
    language: str | None = None,
    low_confidence_threshold: float = 0.5,
    start_from: str | None = None,
    audio_preparer=prepare_audio,
    job: JobState | None = None,
    timing=None,
    diarization_fallback: bool = False,
    parallel: bool = True,
    multilingual: bool = False,
    summary_language: str = "auto",
    unclear_logprob: float = -1.0,
    reuse_transcript: bool = False,
) -> AsyncGenerator[dict[str, Any], None]:
    """Run the pipeline; a Stop request ends it with status 'cancelled'."""
    inner = _run_pipeline_inner(
        db=db, conversation_id=conversation_id, audio_path=audio_path,
        transcription_service=transcription_service,
        diarization_service=diarization_service,
        summarization_service=summarization_service,
        speaker_count_hint=speaker_count_hint, is_debate=is_debate, language=language,
        low_confidence_threshold=low_confidence_threshold, start_from=start_from,
        audio_preparer=audio_preparer, job=job, timing=timing,
        diarization_fallback=diarization_fallback, parallel=parallel,
        multilingual=multilingual, summary_language=summary_language,
        unclear_logprob=unclear_logprob, reuse_transcript=reuse_transcript,
    )
    try:
        async for event in inner:
            yield event
            finished = event["step"] == "complete" or (
                event["step"] == "summarizing" and event["status"] in ("done", "error")
            )
            if job is not None and job.cancel_event.is_set() and not finished:
                raise CancelledByUser()
    except CancelledByUser:
        await _update_status(db, conversation_id, "cancelled", error_msg=CANCEL_MESSAGE)
        yield {
            "step": job.phase if job else "unknown", "status": "cancelled",
            "progress_pct": None, "error": CANCEL_MESSAGE,
        }
    finally:
        await inner.aclose()


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------

async def _save_speakers_and_segments(
    db: aiosqlite.Connection,
    conversation_id: str,
    labelled_segments: list[LabelledSegment],
) -> None:
    """Persist speakers and transcript segments (bulk insert, safe to re-run)."""
    # A retry must not duplicate rows
    await db.execute("DELETE FROM segments WHERE conversation_id = ?", (conversation_id,))
    await db.execute("DELETE FROM speakers WHERE conversation_id = ?", (conversation_id,))

    unique_speakers: dict[str, str] = {}  # system_label → speaker_id
    speaker_rows = []
    for seg in labelled_segments:
        if seg.speaker_label not in unique_speakers:
            order = len(unique_speakers)
            speaker_id = str(uuid.uuid4())
            unique_speakers[seg.speaker_label] = speaker_id
            speaker_rows.append(
                (speaker_id, conversation_id, seg.speaker_label, seg.speaker_label, order % 10, order)
            )
    await db.executemany(
        """INSERT INTO speakers (id, conversation_id, system_label, display_name, color_index, order_index)
           VALUES (?, ?, ?, ?, ?, ?)""",
        speaker_rows,
    )

    await db.executemany(
        """INSERT INTO segments (id, conversation_id, speaker_id, start_time, end_time, text, confidence, is_low_confidence, language_code, order_index,
                                no_speech_prob, compression_ratio, unclear_reasons)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                str(uuid.uuid4()), conversation_id, unique_speakers[seg.speaker_label],
                seg.segment.start, seg.segment.end, seg.segment.text,
                seg.segment.confidence, int(seg.is_low_confidence),
                seg.segment.language, i,
                seg.segment.no_speech_prob, seg.segment.compression_ratio,
                ",".join(seg.unclear_reasons),
            )
            for i, seg in enumerate(labelled_segments)
        ],
    )

    if labelled_segments:
        max_end = max(s.segment.end for s in labelled_segments)
        await db.execute(
            "UPDATE conversations SET duration_seconds = ? WHERE id = ?",
            (max_end, conversation_id),
        )

    await db.commit()


async def _save_analytics(
    db: aiosqlite.Connection,
    conversation_id: str,
    analytics,
) -> None:
    """Persist analytics and speaker metrics to the database."""
    analytics_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    await db.execute(
        """INSERT OR REPLACE INTO analytics (id, conversation_id, computed_at, total_duration_seconds, interruption_count)
           VALUES (?, ?, ?, ?, ?)""",
        (analytics_id, conversation_id, now, analytics.total_duration_seconds, analytics.interruption_count),
    )

    # Get speaker_id map
    speaker_rows = await db.execute_fetchall(
        "SELECT system_label, id FROM speakers WHERE conversation_id = ?",
        (conversation_id,),
    )
    speaker_id_map = {r[0]: r[1] for r in speaker_rows}

    for metric in analytics.speaker_metrics:
        speaker_db_id = speaker_id_map.get(metric.speaker_label, "unknown")
        await db.execute(
            """INSERT INTO speaker_metrics (id, analytics_id, speaker_id, talk_time_seconds, talk_time_pct, turn_count, avg_turn_length_seconds, interruption_count)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                str(uuid.uuid4()), analytics_id, speaker_db_id,
                metric.talk_time_seconds, metric.talk_time_pct,
                metric.turn_count, metric.avg_turn_length_seconds,
                metric.interruption_count,
            ),
        )

    await db.commit()


async def _save_summary(
    db: aiosqlite.Connection,
    conversation_id: str,
    summary,
    transcript_hash: str,
    model_used: str = "gemini",
) -> None:
    """Persist AI-generated summary to the database."""
    now = datetime.now(timezone.utc).isoformat()
    await db.execute(
        """INSERT OR REPLACE INTO summaries (id, conversation_id, overview, key_points, decisions, action_items, debate_claims, generated_at, transcript_hash, model_used)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            str(uuid.uuid4()), conversation_id,
            summary.overview,
            json.dumps(summary.key_points),
            json.dumps(summary.decisions),
            json.dumps(summary.action_items),
            json.dumps(summary.debate_claims) if summary.debate_claims else None,
            now, transcript_hash, model_used,
        ),
    )
    await db.commit()


async def _load_transcript(db: aiosqlite.Connection, conversation_id: str):
    """The saved transcript (text + timings) without speaker information."""
    from app.models import TranscriptSegment as TS

    rows = await db.execute_fetchall(
        """SELECT start_time, end_time, text, confidence, language_code, no_speech_prob, compression_ratio
           FROM segments WHERE conversation_id = ? ORDER BY order_index""",
        (conversation_id,),
    )
    return [
        TS(start=r[0], end=r[1], text=r[2], confidence=r[3], language=r[4],
           no_speech_prob=r[5], compression_ratio=r[6])
        for r in rows
    ]


async def _load_labelled_segments(
    db: aiosqlite.Connection,
    conversation_id: str,
) -> list[LabelledSegment]:
    """Reload labelled segments from the database (for retry scenarios)."""
    from app.models import TranscriptSegment as TS

    rows = await db.execute_fetchall(
        """SELECT s.start_time, s.end_time, s.text, s.confidence, s.language_code,
                  s.is_low_confidence, sp.system_label
           FROM segments s
           JOIN speakers sp ON s.speaker_id = sp.id
           WHERE s.conversation_id = ?
           ORDER BY s.order_index""",
        (conversation_id,),
    )
    return [
        LabelledSegment(
            segment=TS(
                start=r[0], end=r[1], text=r[2],
                confidence=r[3], language=r[4],
            ),
            speaker_label=r[6],
            is_low_confidence=bool(r[5]),
        )
        for r in rows
    ]
