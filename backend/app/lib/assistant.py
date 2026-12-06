"""Shared helpers for the two assistant features: meeting-to-email and chat with the meeting."""

from __future__ import annotations

import re
from datetime import datetime

EMAIL_TONES: dict[str, str] = {
    "professional": "polished and professional",
    "friendly": "warm, friendly and conversational, but still professional",
    "concise": "very concise and direct, no filler",
    "formal": "formal and respectful, suitable for executives or external clients",
}
EMAIL_LENGTHS: dict[str, str] = {
    "short": "at most about 120 words",
    "standard": "about 150 to 250 words",
    "detailed": "up to about 400 words, with a little more context for each point",
}

SUGGESTED_QUESTIONS = [
    "Summarize the main points in 5 bullets.",
    "What decisions were made?",
    "What are the action items and who owns each one?",
    "Were there any disagreements or open questions?",
]

MAX_MESSAGE_CHARS = 2000
MAX_HISTORY_MESSAGES = 12          # last 6 question/answer pairs are sent to the model
MAX_TRANSCRIPT_CHARS = 350_000     # far beyond a normal meeting; protects the AI request size
MAX_CITATIONS = 6


def clock(seconds: float) -> str:
    """72.4 -> '1:12', 3725 -> '1:02:05'."""
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def meeting_date(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).strftime("%d %B %Y")
    except ValueError:
        return iso[:10]


def numbered_transcript(rows: list[tuple[str, float, str]]) -> str:
    """Lines like '[12] 3:41 Priya: text'. rows = (speaker_name, start_seconds, text).

    The line numbers let the AI point at the exact lines that support an answer.
    """
    return "\n".join(f"[{i}] {clock(start)} {speaker}: {text}" for i, (speaker, start, text) in enumerate(rows, 1))


def plain_transcript(rows: list[tuple[str, float, str]]) -> str:
    return "\n".join(f"{speaker}: {text}" for speaker, _start, text in rows)


def parse_citation_numbers(raw, line_count: int, limit: int = MAX_CITATIONS) -> list[int]:
    """Valid, unique 1-based transcript line numbers from whatever the AI returned."""
    if not isinstance(raw, (list, tuple)):
        raw = [raw] if raw is not None else []
    found: list[int] = []
    for item in raw:
        m = re.search(r"\d+", str(item))
        if not m:
            continue
        n = int(m.group())
        if 1 <= n <= line_count and n not in found:
            found.append(n)
        if len(found) >= limit:
            break
    return found
