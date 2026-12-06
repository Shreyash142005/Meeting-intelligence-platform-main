"""Conversations API router — upload, process, get, list, delete."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from functools import partial

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from app.config import Settings
from app.auth_deps import current_user, require_conversation_access
from app.database import get_db
from app.lib import job_control
from app.lib.audio_prep import prepare_audio
from app.lib.clarity import REASON_LABELS, clarity_percent
from app.lib.hardware import use_parallel_steps
from app.lib.languages import LANGUAGES, is_valid_language, language_name, language_options, normalize_language
from app.lib.timing import TimingStats, snapshot
from app.lib.upload_validation import validate_file_extension, validate_file_size, validate_speaker_count

UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB
from app.pipeline import run_pipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/conversations", tags=["conversations"],
                   dependencies=[Depends(require_conversation_access)])

# These will be injected from main.py via app.state
_settings: Settings | None = None
_transcription_service = None
_diarization_service = None
_summarization_service = None
_timing: TimingStats = TimingStats()
_parallel: bool | None = None  # resolved lazily (needs to look at the GPU)


def configure(settings, ts, ds, ss):
    """Inject services — called once from main.py lifespan."""
    global _settings, _transcription_service, _diarization_service, _summarization_service, _timing
    _settings = settings
    _timing = TimingStats(Path(settings.audio_storage_path) / ".timing_stats.json")
    _transcription_service = ts
    _diarization_service = ds
    _summarization_service = ss


def _bad_request(err) -> HTTPException:
    return HTTPException(status_code=400, detail={"error": err.code, "message": err.message})


@router.post("", status_code=201)
async def create_conversation(
    request: Request,
    user: dict = Depends(current_user),
    audio_file: UploadFile = File(...),
    speaker_count_hint: int | None = Form(None),
    is_debate: bool = Form(False),
    title: str | None = Form(None),
    language: str | None = Form(None),
    multilingual: bool = Form(False),
):
    """Upload audio/video (WAV, MP3, M4A, WEBM, OGG, MP4) and create a conversation."""
    assert _settings is not None
    max_bytes = _settings.max_upload_bytes

    ext_err = validate_file_extension(audio_file.filename or "")
    if ext_err:
        raise _bad_request(ext_err)

    sc_err = validate_speaker_count(speaker_count_hint)
    if sc_err:
        raise _bad_request(sc_err)

    if not is_valid_language(language):
        raise HTTPException(status_code=400, detail={
            "error": "INVALID_LANGUAGE",
            "message": f"Unsupported language '{language}'. Use 'auto' or one of the codes from GET /languages.",
        })
    language = normalize_language(language)

    # Reject oversized uploads immediately from the header (multipart overhead < 1 MiB)
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes + 1024 * 1024:
        raise _bad_request(validate_file_size(max_bytes + 1, max_bytes))

    conversation_id = str(uuid.uuid4())
    audio_file_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    # Never trust the client's path; keep only the base name
    original_filename = Path(audio_file.filename or "recording.webm").name
    ext = original_filename.rsplit(".", 1)[-1].lower()

    audio_dir = _settings.audio_storage_path / conversation_id
    audio_dir.mkdir(parents=True, exist_ok=True)
    audio_path = audio_dir / original_filename

    # Stream to disk in 1 MiB chunks: constant memory even for 100 MB files
    total = 0
    try:
        with open(audio_path, "wb") as out:
            while True:
                chunk = await audio_file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    break
                await run_in_threadpool(out.write, chunk)
        size_err = validate_file_size(total, max_bytes)
        if size_err:
            raise _bad_request(size_err)
    except Exception:
        audio_path.unlink(missing_ok=True)
        try:
            audio_dir.rmdir()
        except OSError:
            pass
        raise

    if not title:
        title = f"Conversation {now[:10]}"

    db = await get_db()
    try:
        await db.execute(
            """INSERT INTO conversations (id, title, created_at, speaker_count_hint, processing_status, is_debate, consent_granted_at,
                                          language, multilingual, user_id)
               VALUES (?, ?, ?, ?, 'uploading', ?, ?, ?, ?, ?)""",
            (conversation_id, title, now, speaker_count_hint, int(is_debate), now, language, int(multilingual), user["id"]),
        )
        await db.execute(
            """INSERT INTO audio_files (id, conversation_id, file_path, original_filename, format, size_bytes)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (audio_file_id, conversation_id, str(audio_path), original_filename, ext, total),
        )
        await db.commit()
    finally:
        await db.close()

    return {
        "id": conversation_id,
        "title": title,
        "created_at": now,
        "processing_status": "uploading",
        "speaker_count_hint": speaker_count_hint,
        "is_debate": is_debate,
        "language": language,
        "multilingual": multilingual,
    }


@router.post("/{conversation_id}/process", status_code=202)
async def start_processing(conversation_id: str, background_tasks: BackgroundTasks):
    """Start background pipeline processing for a conversation."""
    db = await get_db()
    try:
        row = await db.execute_fetchall(
            "SELECT processing_status FROM conversations WHERE id = ?",
            (conversation_id,),
        )
        if not row:
            raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Conversation not found"})
    finally:
        await db.close()

    if job_control.get_job(conversation_id) is not None:
        raise HTTPException(status_code=409, detail={"error": "ALREADY_RUNNING", "message": "This conversation is already being processed."})

    # Register the job NOW so Stop/ETA work from the first second
    job_control.start_job(conversation_id)
    background_tasks.add_task(_run_pipeline_bg, conversation_id)

    return {
        "conversation_id": conversation_id,
        "stream_url": f"/conversations/{conversation_id}/progress",
    }


def _resolve_parallel() -> bool:
    global _parallel
    if _parallel is None:
        _parallel = use_parallel_steps(_settings.parallel_steps if _settings else "auto")
        logger.info("Pipeline mode: %s", "parallel" if _parallel else "sequential (small GPU)")
    return _parallel


async def _run_pipeline_bg(conversation_id: str, reuse_transcript: bool = False):
    """Background task that runs the full pipeline."""
    assert _settings is not None

    job = job_control.get_job(conversation_id) or job_control.start_job(conversation_id)
    db = await get_db()
    try:
        # Get audio path and conversation details
        rows = await db.execute_fetchall(
            """SELECT af.file_path, c.speaker_count_hint, c.is_debate, c.last_completed_step,
                      c.language, c.multilingual
               FROM audio_files af
               JOIN conversations c ON c.id = af.conversation_id
               WHERE af.conversation_id = ?""",
            (conversation_id,),
        )
        if not rows:
            return  # (finally below clears the job)

        audio_path = rows[0][0]
        speaker_hint = rows[0][1]
        is_debate = bool(rows[0][2])
        last_step = rows[0][3]
        language = rows[0][4]
        multilingual = bool(rows[0][5])

        start_from = None
        from app.pipeline import PIPELINE_STEPS
        if not reuse_transcript and last_step and last_step in PIPELINE_STEPS:
            idx = PIPELINE_STEPS.index(last_step)
            if idx + 1 < len(PIPELINE_STEPS) and PIPELINE_STEPS[idx + 1] != "complete":
                start_from = PIPELINE_STEPS[idx + 1]

        async for event in run_pipeline(
            db=db,
            conversation_id=conversation_id,
            audio_path=audio_path,
            transcription_service=_transcription_service,
            diarization_service=_diarization_service,
            summarization_service=_summarization_service,
            speaker_count_hint=speaker_hint,
            is_debate=is_debate,
            low_confidence_threshold=_settings.low_confidence_threshold,
            start_from=start_from,
            job=job,
            timing=_timing,
            diarization_fallback=_settings.diarization_fallback,
            parallel=_resolve_parallel(),
            language=language,
            multilingual=multilingual,
            summary_language=_settings.summary_language,
            unclear_logprob=_settings.unclear_logprob,
            reuse_transcript=reuse_transcript,
            audio_preparer=partial(prepare_audio, normalize=_settings.audio_normalize),
        ):
            logger.info("Pipeline event: %s", event)
    except Exception:
        logger.exception("Pipeline crashed for %s", conversation_id)
        try:
            await db.execute(
                "UPDATE conversations SET processing_status='failed', error_message=? WHERE id=?",
                ("Unexpected server error while processing. See backend logs.", conversation_id),
            )
            await db.commit()
        except Exception:
            pass
    finally:
        job_control.finish_job(conversation_id)
        await db.close()


@router.post("/{conversation_id}/cancel", status_code=202)
async def cancel_processing(conversation_id: str):
    """Stop a running conversion. The conversation can be resumed later with Retry."""
    if job_control.request_cancel(conversation_id):
        # Mark it stopped RIGHT NOW so the UI never waits on a busy worker thread;
        # the pipeline writes the same final state a moment later.
        db = await get_db()
        try:
            await db.execute(
                "UPDATE conversations SET processing_status='cancelled', error_message=? "
                "WHERE id=? AND processing_status != 'complete'",
                (job_control.CANCEL_MESSAGE, conversation_id),
            )
            await db.commit()
        finally:
            await db.close()
        return {"conversation_id": conversation_id, "status": "cancelled"}

    # No live job (e.g. the server was restarted mid-run): just mark it stopped.
    db = await get_db()
    try:
        row = await db.execute_fetchall(
            "SELECT processing_status FROM conversations WHERE id = ?", (conversation_id,)
        )
        if not row:
            raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Conversation not found"})
        if row[0][0] in ("complete", "failed", "cancelled"):
            raise HTTPException(status_code=409, detail={"error": "NOT_RUNNING", "message": "This conversation is not being processed."})
        await db.execute(
            "UPDATE conversations SET processing_status='cancelled', error_message=? WHERE id=?",
            (job_control.CANCEL_MESSAGE, conversation_id),
        )
        await db.commit()
        return {"conversation_id": conversation_id, "status": "cancelled"}
    finally:
        await db.close()


@router.get("/{conversation_id}/progress")
async def get_progress(conversation_id: str):
    """SSE endpoint for pipeline progress (simplified polling version)."""
    db = await get_db()
    try:
        row = await db.execute_fetchall(
            "SELECT processing_status, last_completed_step, error_message FROM conversations WHERE id = ?",
            (conversation_id,),
        )
        if not row:
            raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Conversation not found"})

        status = row[0][0]
        last_step = row[0][1]
        error = row[0][2]

        return {
            "conversation_id": conversation_id,
            "processing_status": status,
            "last_completed_step": last_step,
            "error_message": error,
        }
    finally:
        await db.close()


@router.get("/{conversation_id}")
async def get_conversation(conversation_id: str):
    """Get full conversation with speakers, segments, analytics, summary."""
    db = await get_db()
    try:
        # Conversation
        conv_rows = await db.execute_fetchall(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        )
        if not conv_rows:
            raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Conversation not found"})

        conv = conv_rows[0]

        # Speakers
        speaker_rows = await db.execute_fetchall(
            "SELECT * FROM speakers WHERE conversation_id = ? ORDER BY order_index",
            (conversation_id,),
        )

        # Segments
        segment_rows = await db.execute_fetchall(
            """SELECT s.id, s.conversation_id, s.speaker_id, s.start_time, s.end_time, s.text,
                      s.confidence, s.is_low_confidence, s.language_code, s.order_index,
                      sp.system_label, sp.display_name, sp.color_index,
                      s.no_speech_prob, s.compression_ratio, s.unclear_reasons
               FROM segments s
               JOIN speakers sp ON s.speaker_id = sp.id
               WHERE s.conversation_id = ?
               ORDER BY s.order_index""",
            (conversation_id,),
        )

        # Analytics
        analytics_rows = await db.execute_fetchall(
            "SELECT * FROM analytics WHERE conversation_id = ?",
            (conversation_id,),
        )
        metrics_rows = []
        if analytics_rows:
            metrics_rows = await db.execute_fetchall(
                """SELECT sm.*, sp.display_name, sp.color_index
                   FROM speaker_metrics sm
                   JOIN speakers sp ON sm.speaker_id = sp.id
                   WHERE sm.analytics_id = ?""",
                (analytics_rows[0][0],),
            )

        # Summary
        summary_rows = await db.execute_fetchall(
            "SELECT * FROM summaries WHERE conversation_id = ?",
            (conversation_id,),
        )

        response = _build_conversation_response(
            conv, speaker_rows, segment_rows, analytics_rows, metrics_rows, summary_rows
        )
        response["progress"] = snapshot(job_control.get_job(conversation_id), _timing)
        trows = await db.execute_fetchall(
            """SELECT language, overview, key_points, decisions, action_items, debate_claims, generated_at
               FROM summary_translations WHERE conversation_id = ? ORDER BY generated_at""",
            (conversation_id,),
        )
        response["summary_translations"] = [_translation_dict(r) for r in trows]
        return response
    finally:
        await db.close()


@router.get("")
async def list_conversations(limit: int = 50, offset: int = 0, user: dict = Depends(current_user)):
    """List conversations, sorted by created_at descending."""
    db = await get_db()
    try:
        rows = await db.execute_fetchall(
            """SELECT c.id, c.title, c.created_at, c.duration_seconds, c.processing_status
               FROM conversations c
               WHERE c.user_id = ?
               ORDER BY c.created_at DESC
               LIMIT ? OFFSET ?""",
            (user["id"], limit, offset),
        )
        items = []
        for r in rows:
            speaker_rows = await db.execute_fetchall(
                "SELECT display_name FROM speakers WHERE conversation_id = ? ORDER BY order_index",
                (r[0],),
            )
            items.append({
                "id": r[0],
                "title": r[1],
                "created_at": r[2],
                "duration_seconds": r[3],
                "processing_status": r[4],
                "speaker_display_names": [s[0] for s in speaker_rows],
            })
        return {"items": items, "total": len(items)}
    finally:
        await db.close()


@router.delete("/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: str):
    """Delete conversation and all associated data."""
    job_control.request_cancel(conversation_id)  # don't keep processing a deleted conversation
    assert _settings is not None

    db = await get_db()
    try:
        # Get audio path before deleting
        audio_rows = await db.execute_fetchall(
            "SELECT file_path FROM audio_files WHERE conversation_id = ?",
            (conversation_id,),
        )

        # Delete from DB (CASCADE handles children)
        result = await db.execute(
            "DELETE FROM conversations WHERE id = ?", (conversation_id,)
        )
        await db.commit()

        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Conversation not found"})

        # Delete audio files from disk
        for row in audio_rows:
            try:
                audio_path = Path(row[0])
                if audio_path.exists():
                    audio_path.unlink()
                # Remove parent directory if empty
                parent = audio_path.parent
                if parent.exists() and not any(parent.iterdir()):
                    parent.rmdir()
            except OSError as exc:
                logger.warning("Failed to delete audio file %s: %s", row[0], exc)
    finally:
        await db.close()


@router.patch("/{conversation_id}/speakers/{speaker_id}")
async def rename_speaker(conversation_id: str, speaker_id: str, body: dict):
    """Rename a speaker's display name."""
    display_name = body.get("display_name", "").strip()
    if not display_name or len(display_name) > 80:
        raise HTTPException(
            status_code=400,
            detail={"error": "VALIDATION_ERROR", "message": "display_name is required (max 80 chars)"},
        )

    db = await get_db()
    try:
        result = await db.execute(
            "UPDATE speakers SET display_name = ? WHERE id = ? AND conversation_id = ?",
            (display_name, speaker_id, conversation_id),
        )
        await db.commit()

        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Speaker not found"})

        row = await db.execute_fetchall(
            "SELECT * FROM speakers WHERE id = ?", (speaker_id,)
        )
        return {
            "id": row[0][0],
            "conversation_id": row[0][1],
            "system_label": row[0][2],
            "display_name": row[0][3],
            "color_index": row[0][4],
        }
    finally:
        await db.close()


@router.patch("/{conversation_id}/segments/{segment_id}")
async def update_segment(conversation_id: str, segment_id: str, body: dict):
    """Update segment text and/or reassign to a different speaker."""
    text = body.get("text")
    speaker_id = body.get("speaker_id")

    if text is not None and len(text) > 4000:
        raise HTTPException(
            status_code=400,
            detail={"error": "VALIDATION_ERROR", "message": "Segment text cannot exceed 4000 characters"},
        )

    db = await get_db()
    try:
        updates = []
        params: list[Any] = []
        if text is not None:
            updates.append("text = ?")
            params.append(text)
        if speaker_id is not None:
            speaker_rows = await db.execute_fetchall(
                "SELECT id FROM speakers WHERE id = ? AND conversation_id = ?",
                (speaker_id, conversation_id),
            )
            if not speaker_rows:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "VALIDATION_ERROR",
                        "message": "speaker_id must belong to this conversation",
                    },
                )
            updates.append("speaker_id = ?")
            params.append(speaker_id)

        if not updates:
            raise HTTPException(status_code=400, detail={"error": "VALIDATION_ERROR", "message": "Nothing to update"})

        params.extend([segment_id, conversation_id])
        await db.execute(
            f"UPDATE segments SET {', '.join(updates)} WHERE id = ? AND conversation_id = ?",
            tuple(params),
        )
        await db.commit()

        row = await db.execute_fetchall(
            "SELECT * FROM segments WHERE id = ?", (segment_id,)
        )
        if not row:
            raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Segment not found"})

        return {
            "id": row[0][0],
            "conversation_id": row[0][1],
            "speaker_id": row[0][2],
            "start_time": row[0][3],
            "end_time": row[0][4],
            "text": row[0][5],
        }
    finally:
        await db.close()


def _translation_dict(r) -> dict:
    return {
        "language": r[0],
        "language_name": LANGUAGES.get(r[0], r[0]),
        "overview": r[1],
        "key_points": json.loads(r[2]),
        "decisions": json.loads(r[3]),
        "action_items": json.loads(r[4]),
        "debate_claims": json.loads(r[5]) if r[5] else None,
        "generated_at": r[6],
    }


@router.post("/{conversation_id}/redetect-speakers", status_code=202)
async def redetect_speakers(
    conversation_id: str,
    background_tasks: BackgroundTasks,
    speaker_count: int | None = None,
):
    """Redo ONLY the "who said what" step on the saved transcript (no re-transcription).

    Use when the wrong number of speakers was found, e.g. a two-person laptop recording
    shown as one person: pass speaker_count=2.
    """
    sc_err = validate_speaker_count(speaker_count)
    if sc_err:
        raise _bad_request(sc_err)

    db = await get_db()
    try:
        row = await db.execute_fetchall(
            """SELECT processing_status,
                      (SELECT COUNT(*) FROM segments WHERE conversation_id = c.id)
               FROM conversations c WHERE id = ?""",
            (conversation_id,),
        )
        if not row:
            raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Conversation not found"})
        if job_control.get_job(conversation_id) is not None:
            raise HTTPException(status_code=409, detail={"error": "ALREADY_RUNNING", "message": "This conversation is already being processed."})
        if row[0][1] == 0:
            raise HTTPException(status_code=409, detail={"error": "NO_TRANSCRIPT", "message": "There is no transcript yet. Process the recording first."})
        await db.execute(
            "UPDATE conversations SET speaker_count_hint = ?, processing_status = 'diarizing', error_message = NULL WHERE id = ?",
            (speaker_count, conversation_id),
        )
        await db.commit()
    finally:
        await db.close()

    job_control.start_job(conversation_id)
    background_tasks.add_task(_run_pipeline_bg, conversation_id, True)
    return {"conversation_id": conversation_id, "speaker_count": speaker_count}


class TranslateRequest(BaseModel):
    language: str
    force: bool = False


@router.post("/{conversation_id}/summary/translate")
async def translate_summary(conversation_id: str, req: TranslateRequest):
    """Translate the saved summary into another language (cached per language)."""
    from app.lib.summarization import RateLimitError
    from app.models import ConversationSummary

    lang = req.language.strip().lower()
    if lang not in LANGUAGES:
        raise HTTPException(status_code=400, detail={"error": "INVALID_LANGUAGE", "message": f"Unsupported language '{req.language}'"})

    translator = getattr(_summarization_service, "translate_summary", None)
    if translator is None:
        raise HTTPException(status_code=501, detail={"error": "NOT_SUPPORTED", "message": "The summary service cannot translate."})

    db = await get_db()
    try:
        srow = await db.execute_fetchall(
            """SELECT s.overview, s.key_points, s.decisions, s.action_items, s.debate_claims, s.transcript_hash, c.summary_language
               FROM summaries s JOIN conversations c ON c.id = s.conversation_id WHERE s.conversation_id = ?""",
            (conversation_id,),
        )
        if not srow:
            raise HTTPException(status_code=409, detail={"error": "NO_SUMMARY", "message": "Generate the summary first."})
        s = srow[0]

        if not req.force:
            cached = await db.execute_fetchall(
                """SELECT language, overview, key_points, decisions, action_items, debate_claims, generated_at
                   FROM summary_translations WHERE conversation_id = ? AND language = ?""",
                (conversation_id, lang),
            )
            if cached:
                return _translation_dict(cached[0])

        source = ConversationSummary(
            overview=s[0], key_points=json.loads(s[1]), decisions=json.loads(s[2]),
            action_items=json.loads(s[3]), debate_claims=json.loads(s[4]) if s[4] else None,
        )
        try:
            result = await asyncio.to_thread(translator, source, LANGUAGES[lang])
        except RateLimitError as exc:
            return JSONResponse(status_code=429, content={
                "error": "RATE_LIMITED", "message": str(exc), "retry_after_seconds": exc.retry_after_seconds,
            })
        except Exception as exc:
            raise HTTPException(status_code=503, detail={"error": "SERVICE_UNAVAILABLE", "message": str(exc)})

        now = datetime.now(timezone.utc).isoformat()
        await db.execute(
            """INSERT OR REPLACE INTO summary_translations
               (id, conversation_id, language, overview, key_points, decisions, action_items, debate_claims, generated_at, source_hash, model_used)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                str(uuid.uuid4()), conversation_id, lang, result.overview,
                json.dumps(result.key_points, ensure_ascii=False), json.dumps(result.decisions, ensure_ascii=False),
                json.dumps(result.action_items, ensure_ascii=False),
                json.dumps(result.debate_claims, ensure_ascii=False) if result.debate_claims else None,
                now, s[5], getattr(_summarization_service, "_model_name", "gemini"),
            ),
        )
        await db.commit()
        return {
            "language": lang, "language_name": LANGUAGES[lang],
            "overview": result.overview, "key_points": result.key_points,
            "decisions": result.decisions, "action_items": result.action_items,
            "debate_claims": result.debate_claims, "generated_at": now,
        }
    finally:
        await db.close()


@router.post("/{conversation_id}/summary/regenerate")
async def regenerate_summary(conversation_id: str):
    """Regenerate summary using current transcript."""
    from app.pipeline import _load_labelled_segments, _compute_transcript_hash, _save_summary

    db = await get_db()
    try:
        conv_rows = await db.execute_fetchall(
            "SELECT is_debate FROM conversations WHERE id = ?", (conversation_id,)
        )
        if not conv_rows:
            raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Conversation not found"})

        is_debate = bool(conv_rows[0][0])
        labelled = await _load_labelled_segments(db, conversation_id)

        speaker_rows = await db.execute_fetchall(
            "SELECT system_label, display_name FROM speakers WHERE conversation_id = ?",
            (conversation_id,),
        )
        speaker_names = {r[0]: r[1] for r in speaker_rows}

        mode = "debate" if is_debate else "meeting"

        lang_row = await db.execute_fetchall(
            "SELECT language, detected_language FROM conversations WHERE id = ?", (conversation_id,)
        )
        from app.pipeline import _resolve_summary_language, _supported_kwargs

        summary_code = _resolve_summary_language(
            _settings.summary_language if _settings else "auto", lang_row[0][0], lang_row[0][1]
        )
        extra = _supported_kwargs(_summarization_service.summarize, language_name=language_name(summary_code))

        try:
            summary = await asyncio.to_thread(
                lambda: _summarization_service.summarize(labelled, speaker_names, mode, **extra)
            )
        except Exception as exc:
            from app.lib.summarization import RateLimitError, ServiceUnavailableError
            if isinstance(exc, RateLimitError):
                return JSONResponse(status_code=429, content={
                    "error": "RATE_LIMITED",
                    "message": str(exc),
                    "retry_after_seconds": exc.retry_after_seconds,
                })
            raise HTTPException(status_code=503, detail={
                "error": "SERVICE_UNAVAILABLE",
                "message": str(exc),
            })

        transcript_hash = _compute_transcript_hash(labelled)
        await _save_summary(db, conversation_id, summary, transcript_hash)
        await db.execute(
            "UPDATE conversations SET error_message = NULL, summary_language = ? WHERE id = ?",
            (summary_code, conversation_id),
        )
        await db.execute("DELETE FROM summary_translations WHERE conversation_id = ?", (conversation_id,))
        await db.commit()

        return {
            "overview": summary.overview,
            "key_points": summary.key_points,
            "decisions": summary.decisions,
            "action_items": summary.action_items,
            "debate_claims": summary.debate_claims,
            "transcript_hash": transcript_hash,
        }
    finally:
        await db.close()


@router.get("/{conversation_id}/export")
async def export_conversation(conversation_id: str, format: str = "text"):
    """Export conversation as text or JSON."""
    db = await get_db()
    try:
        conv_data = await get_conversation(conversation_id)

        if format == "json":
            return conv_data

        # Build plain text export
        lines = [
            f"# {conv_data['title']}",
            f"Date: {conv_data['created_at']}",
            f"Speakers: {', '.join(s['display_name'] for s in conv_data.get('speakers', []))}",
            "",
            "## Transcript",
            "",
        ]
        for seg in conv_data.get("segments", []):
            lines.append(f"[{seg['start_time']:.1f}s - {seg['end_time']:.1f}s] {seg['speaker_display_name']}: {seg['text']}")

        if conv_data.get("summary"):
            s = conv_data["summary"]
            lines.extend(["", "## Summary", "", s.get("overview", "")])
            if s.get("key_points"):
                lines.extend(["", "### Key Points"])
                for kp in s["key_points"]:
                    lines.append(f"- {kp}")
            if s.get("action_items"):
                lines.extend(["", "### Action Items"])
                for ai in s["action_items"]:
                    owner = ai.get("owner", "Unassigned")
                    lines.append(f"- [{owner}] {ai.get('text', '')}")

        text = "\n".join(lines)
        return StreamingResponse(
            iter([text]),
            media_type="text/plain",
            headers={"Content-Disposition": f'attachment; filename="{conv_data["title"]}.txt"'},
        )
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# Response builder
# ---------------------------------------------------------------------------

def _build_conversation_response(conv, speakers, segments, analytics, metrics, summaries) -> dict:
    """Build the full conversation JSON response."""
    result: dict[str, Any] = {
        "id": conv[0],
        "title": conv[1],
        "created_at": conv[2],
        "duration_seconds": conv[3],
        "speaker_count_hint": conv[4],
        "processing_status": conv[5],
        "is_debate": bool(conv[6]),
        "last_completed_step": conv[8],
        "error_message": conv[9],
        "language": conv[10],
        "multilingual": bool(conv[11]),
        "detected_language": conv[12],
        "detected_language_name": language_name(conv[12]),
        "notes": conv[13],
        "summary_language": conv[14],
        "summary_language_name": language_name(conv[14]),
    }

    result["speakers"] = [
        {
            "id": s[0],
            "system_label": s[2],
            "display_name": s[3],
            "color_index": s[4],
        }
        for s in speakers
    ]

    result["segments"] = [
        {
            "id": s[0],
            "speaker_id": s[2],
            "start_time": s[3],
            "end_time": s[4],
            "text": s[5],
            "confidence": s[6],
            "is_low_confidence": bool(s[7]),
            "language_code": s[8],
            "speaker_system_label": s[10],
            "speaker_display_name": s[11],
            "speaker_color_index": s[12],
            "clarity_percent": clarity_percent(s[6]),
            "unclear_reasons": [r for r in (s[15] or "").split(",") if r],
            "is_unclear": bool(s[15]),
        }
        for s in segments
    ]

    # --- quality overview: unclear speech + "only one speaker" hint ---
    total_seconds = sum(max(0.0, s[4] - s[3]) for s in segments)
    unclear = [s for s in segments if s[15]]
    unclear_seconds = sum(max(0.0, s[4] - s[3]) for s in unclear)
    reason_counts: dict[str, int] = {}
    for s in unclear:
        for r in s[15].split(","):
            reason_counts[r] = reason_counts.get(r, 0) + 1
    result["quality"] = {
        "segment_count": len(segments),
        "unclear_segment_count": len(unclear),
        "unclear_seconds": round(unclear_seconds, 1),
        "unclear_percent": round(100 * unclear_seconds / total_seconds) if total_seconds else 0,
        "reasons": [{"code": c, "label": REASON_LABELS.get(c, c), "count": n} for c, n in reason_counts.items()],
        "single_speaker_warning": len(speakers) == 1 and total_seconds >= 60 and conv[4] != 1,
    }

    if analytics:
        a = analytics[0]
        result["analytics"] = {
            "total_duration_seconds": a[3],
            "interruption_count": a[4],
            "speaker_metrics": [
                {
                    "speaker_display_name": m[-2],
                    "speaker_color_index": m[-1],
                    "talk_time_seconds": m[3],
                    "talk_time_pct": m[4],
                    "turn_count": m[5],
                    "avg_turn_length_seconds": m[6],
                    "interruption_count": m[7],
                }
                for m in metrics
            ],
        }
    else:
        result["analytics"] = None

    if summaries:
        s = summaries[0]
        result["summary"] = {
            "overview": s[2],
            "key_points": json.loads(s[3]),
            "decisions": json.loads(s[4]),
            "action_items": json.loads(s[5]),
            "debate_claims": json.loads(s[6]) if s[6] else None,
            "generated_at": s[7],
            "transcript_hash": s[8],
            "model_used": s[9],
        }
    else:
        result["summary"] = None

    return result
