"""Meeting-to-Email generator and Chat-with-your-meeting endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.auth_deps import require_conversation_access
from app.database import get_db
from app.lib.assistant import (
    EMAIL_LENGTHS,
    EMAIL_TONES,
    MAX_HISTORY_MESSAGES,
    MAX_MESSAGE_CHARS,
    MAX_TRANSCRIPT_CHARS,
    SUGGESTED_QUESTIONS,
    meeting_date,
    numbered_transcript,
    plain_transcript,
)
from app.lib.languages import LANGUAGES, language_name, normalize_language
from app.lib.summarization import RateLimitError
from app.models import ConversationSummary

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/conversations", dependencies=[Depends(require_conversation_access)])


# ------------------------------------------------------------------ helpers
def _service(method: str):
    """The summarization service, if it supports `method` (the real Gemini service does)."""
    from app.routers import conversations as conv

    svc = getattr(conv, "_summarization_service", None)
    fn = getattr(svc, method, None)
    if fn is None:
        raise HTTPException(status_code=501, detail={"error": "NOT_SUPPORTED", "message": "The AI service does not support this feature."})
    return svc, fn


def _not_found() -> HTTPException:
    return HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Conversation not found"})


def _ai_error(exc: Exception):
    """Same error contract as summary generation: 429 with retry time, or 503."""
    if isinstance(exc, RateLimitError):
        return JSONResponse(status_code=429, content={
            "error": "RATE_LIMITED", "message": str(exc), "retry_after_seconds": exc.retry_after_seconds,
        })
    logger.warning("AI request failed: %s", exc)
    raise HTTPException(status_code=503, detail={"error": "SERVICE_UNAVAILABLE", "message": str(exc)})


async def _load_meeting(db, conversation_id: str) -> dict:
    conv = await db.execute_fetchall(
        "SELECT title, created_at, language, detected_language, summary_language FROM conversations WHERE id = ?",
        (conversation_id,),
    )
    if not conv:
        raise _not_found()
    segs = await db.execute_fetchall(
        """SELECT s.id, s.start_time, s.end_time, s.text, sp.display_name
           FROM segments s JOIN speakers sp ON s.speaker_id = sp.id
           WHERE s.conversation_id = ? ORDER BY s.order_index""",
        (conversation_id,),
    )
    if not segs:
        raise HTTPException(status_code=409, detail={"error": "NO_TRANSCRIPT", "message": "There is no transcript yet. Process the recording first."})
    names = await db.execute_fetchall(
        "SELECT display_name FROM speakers WHERE conversation_id = ? ORDER BY order_index", (conversation_id,)
    )
    c = conv[0]
    return {
        "title": c[0], "date_text": meeting_date(c[1]),
        "language": c[2], "detected": c[3], "summary_language": c[4],
        "segments": segs,                       # (id, start, end, text, speaker)
        "participants": [n[0] for n in names],
    }


# -------------------------------------------------------------------- email
class EmailRequest(BaseModel):
    tone: str = "professional"
    length: str = "standard"
    language: str | None = None                    # None = same language as the summary / meeting
    recipients: str | None = Field(None, max_length=300)
    sender_name: str | None = Field(None, max_length=100)
    extra_instructions: str | None = Field(None, max_length=500)
    include_key_points: bool = True
    include_decisions: bool = True
    include_action_items: bool = True


def _email_dict(r) -> dict:
    return {
        "subject": r[0], "body": r[1], "tone": r[2], "length": r[3],
        "language": r[4], "language_name": language_name(r[4]), "generated_at": r[5],
    }


@router.get("/{conversation_id}/email")
async def get_email(conversation_id: str):
    """The most recently generated follow-up email (or null)."""
    db = await get_db()
    try:
        if not await db.execute_fetchall("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)):
            raise _not_found()
        rows = await db.execute_fetchall(
            "SELECT subject, body, tone, length, language, generated_at FROM meeting_emails WHERE conversation_id = ?",
            (conversation_id,),
        )
        return {"email": _email_dict(rows[0]) if rows else None,
                "tones": list(EMAIL_TONES), "lengths": list(EMAIL_LENGTHS)}
    finally:
        await db.close()


@router.post("/{conversation_id}/email")
async def generate_email(conversation_id: str, req: EmailRequest):
    """Write a follow-up email from the meeting's summary (or transcript if there is no summary)."""
    if req.tone not in EMAIL_TONES:
        raise HTTPException(status_code=400, detail={"error": "INVALID_TONE", "message": f"Tone must be one of: {', '.join(EMAIL_TONES)}"})
    if req.length not in EMAIL_LENGTHS:
        raise HTTPException(status_code=400, detail={"error": "INVALID_LENGTH", "message": f"Length must be one of: {', '.join(EMAIL_LENGTHS)}"})
    lang = normalize_language(req.language)
    if lang is not None and lang not in LANGUAGES:
        raise HTTPException(status_code=400, detail={"error": "INVALID_LANGUAGE", "message": f"Unsupported language '{req.language}'"})
    svc, generate = _service("generate_email")

    db = await get_db()
    try:
        meeting = await _load_meeting(db, conversation_id)
        srow = await db.execute_fetchall(
            "SELECT overview, key_points, decisions, action_items, debate_claims FROM summaries WHERE conversation_id = ?",
            (conversation_id,),
        )
        summary = None
        transcript_text = None
        if srow:
            s = srow[0]
            summary = ConversationSummary(
                overview=s[0], key_points=json.loads(s[1]), decisions=json.loads(s[2]),
                action_items=json.loads(s[3]), debate_claims=json.loads(s[4]) if s[4] else None,
            )
        else:   # summary missing (e.g. AI was busy): write from the transcript instead
            transcript_text = plain_transcript([(g[4], g[1], g[3]) for g in meeting["segments"]])[:MAX_TRANSCRIPT_CHARS]

        code = lang or meeting["summary_language"] or meeting["language"] or meeting["detected"]
        try:
            subject, body = await asyncio.to_thread(
                lambda: generate(
                    title=meeting["title"], date_text=meeting["date_text"],
                    participants=meeting["participants"], summary=summary, transcript_text=transcript_text,
                    language_name=language_name(code), tone=req.tone, length=req.length,
                    recipients=(req.recipients or "").strip() or None,
                    sender_name=(req.sender_name or "").strip() or None,
                    extra_instructions=(req.extra_instructions or "").strip() or None,
                    include_key_points=req.include_key_points, include_decisions=req.include_decisions,
                    include_action_items=req.include_action_items,
                )
            )
        except Exception as exc:
            return _ai_error(exc)

        now = datetime.now(timezone.utc).isoformat()
        await db.execute(
            """INSERT OR REPLACE INTO meeting_emails
               (id, conversation_id, subject, body, tone, length, language, generated_at, model_used)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (str(uuid.uuid4()), conversation_id, subject, body, req.tone, req.length, code, now,
             getattr(svc, "_model_name", "gemini")),
        )
        await db.commit()
        return {"email": {"subject": subject, "body": body, "tone": req.tone, "length": req.length,
                          "language": code, "language_name": language_name(code), "generated_at": now}}
    finally:
        await db.close()


# --------------------------------------------------------------------- chat
class ChatRequest(BaseModel):
    message: str
    answer_language: str | None = None             # None = same language as the question


def _citation_dicts(numbers: list[int], segments) -> list[dict]:
    out = []
    for n in numbers:
        sid, start, end, text, speaker = segments[n - 1]
        snippet = text if len(text) <= 160 else text[:157] + "..."
        out.append({"index": n, "segment_id": sid, "start_time": start, "end_time": end,
                    "speaker": speaker, "text": snippet})
    return out


def _message_dict(row, segments=None) -> dict:
    stored = json.loads(row[3]) if row[3] else []
    return {"id": row[0], "role": row[1], "content": row[2], "citations": stored, "created_at": row[4]}


@router.get("/{conversation_id}/chat")
async def get_chat(conversation_id: str):
    """Saved chat history plus suggested starter questions."""
    db = await get_db()
    try:
        if not await db.execute_fetchall("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)):
            raise _not_found()
        rows = await db.execute_fetchall(
            "SELECT id, role, content, citations, created_at FROM chat_messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        )
        return {"messages": [_message_dict(r) for r in rows], "suggestions": SUGGESTED_QUESTIONS}
    finally:
        await db.close()


@router.post("/{conversation_id}/chat")
async def chat(conversation_id: str, req: ChatRequest):
    """Ask a question about the meeting. Answers come only from the transcript, with sources."""
    question = req.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail={"error": "EMPTY_MESSAGE", "message": "Please type a question."})
    if len(question) > MAX_MESSAGE_CHARS:
        raise HTTPException(status_code=400, detail={"error": "MESSAGE_TOO_LONG", "message": f"Please keep the question under {MAX_MESSAGE_CHARS} characters."})
    ans_lang = normalize_language(req.answer_language)
    if ans_lang is not None and ans_lang not in LANGUAGES:
        raise HTTPException(status_code=400, detail={"error": "INVALID_LANGUAGE", "message": f"Unsupported language '{req.answer_language}'"})
    _svc, answer_fn = _service("answer_question")

    db = await get_db()
    try:
        meeting = await _load_meeting(db, conversation_id)
        segments = meeting["segments"]
        transcript = numbered_transcript([(g[4], g[1], g[3]) for g in segments])
        if len(transcript) > MAX_TRANSCRIPT_CHARS:
            raise HTTPException(status_code=413, detail={"error": "TRANSCRIPT_TOO_LONG", "message": "This meeting is too long to chat with."})

        hist_rows = await db.execute_fetchall(
            "SELECT role, content FROM chat_messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
            (conversation_id, MAX_HISTORY_MESSAGES),
        )
        history = [(r[0], r[1]) for r in reversed(hist_rows)]

        try:
            answer, numbers = await asyncio.to_thread(
                lambda: answer_fn(
                    title=meeting["title"], date_text=meeting["date_text"],
                    participants=meeting["participants"], numbered_transcript=transcript,
                    line_count=len(segments), history=history, question=question,
                    answer_language_name=language_name(ans_lang),
                )
            )
        except Exception as exc:
            return _ai_error(exc)       # nothing saved: the question can simply be asked again

        citations = _citation_dicts([n for n in numbers if 1 <= n <= len(segments)], segments)
        now = datetime.now(timezone.utc).isoformat()
        cur = await db.execute(
            "INSERT INTO chat_messages (conversation_id, role, content, citations, created_at) VALUES (?, 'user', ?, NULL, ?)",
            (conversation_id, question, now),
        )
        user_id = cur.lastrowid
        cur = await db.execute(
            "INSERT INTO chat_messages (conversation_id, role, content, citations, created_at) VALUES (?, 'assistant', ?, ?, ?)",
            (conversation_id, answer, json.dumps(citations, ensure_ascii=False), now),
        )
        assistant_id = cur.lastrowid
        await db.commit()
        return {
            "user": {"id": user_id, "role": "user", "content": question, "citations": [], "created_at": now},
            "assistant": {"id": assistant_id, "role": "assistant", "content": answer, "citations": citations, "created_at": now},
        }
    finally:
        await db.close()


@router.delete("/{conversation_id}/chat", status_code=204)
async def clear_chat(conversation_id: str):
    db = await get_db()
    try:
        if not await db.execute_fetchall("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)):
            raise _not_found()
        await db.execute("DELETE FROM chat_messages WHERE conversation_id = ?", (conversation_id,))
        await db.commit()
    finally:
        await db.close()
