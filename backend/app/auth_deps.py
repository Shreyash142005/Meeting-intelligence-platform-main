"""FastAPI dependencies: who is logged in, and does this meeting belong to them."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import Depends, HTTPException, Request

from app.database import get_db
from app.lib.security import hash_token


def utcnow() -> datetime:
    """Naive UTC time (what MySQL DATETIME columns hold)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _unauthorized(message: str = "Please log in to continue.") -> HTTPException:
    return HTTPException(status_code=401, detail={"error": "UNAUTHORIZED", "message": message},
                         headers={"WWW-Authenticate": "Bearer"})


def _extract_token(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        return header[7:].strip() or None
    # <audio src="..."> cannot send headers, so GET requests may pass ?access_token=
    if request.method == "GET":
        return request.query_params.get("access_token") or None
    return None


async def current_user(request: Request) -> dict:
    """The logged-in user, or 401."""
    token = _extract_token(request)
    if not token:
        raise _unauthorized()
    token_hash = hash_token(token)
    db = await get_db()
    try:
        rows = await db.execute_fetchall(
            """SELECT u.id, u.username, u.email, s.last_seen_at
               FROM auth_sessions s JOIN users u ON u.id = s.user_id
               WHERE s.token_hash = ? AND s.expires_at > ? AND u.email_verified = 1""",
            (token_hash, utcnow()),
        )
        if not rows:
            raise _unauthorized("Your session has expired. Please log in again.")
        user_id, username, email, last_seen = rows[0]
        now = utcnow()
        if (now - last_seen).total_seconds() > 300:       # touch at most every 5 minutes
            await db.execute("UPDATE auth_sessions SET last_seen_at = ? WHERE token_hash = ?", (now, token_hash))
            await db.commit()
        return {"id": user_id, "username": username, "email": email, "token_hash": token_hash}
    finally:
        await db.close()


async def require_conversation_access(conversation_id: str | None = None, user: dict = Depends(current_user)) -> dict:
    """Logged-in AND owns the conversation in the URL (routes without one only need a login).

    A meeting that belongs to someone else answers 404, exactly like one that does not exist.
    """
    if conversation_id is not None:
        db = await get_db()
        try:
            rows = await db.execute_fetchall(
                "SELECT 1 FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user["id"])
            )
        finally:
            await db.close()
        if not rows:
            raise HTTPException(status_code=404, detail={"error": "NOT_FOUND", "message": "Conversation not found"})
    return user
