"""Mock services for testing — implements all service protocols without real AI calls."""

from __future__ import annotations

from typing import Literal

from app.models import (
    ConversationSummary,
    LabelledSegment,
    SpeakerInterval,
    TranscriptSegment,
)


class MockTranscriptionService:
    """Returns fixture transcript segments without calling Whisper."""

    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
    ) -> list[TranscriptSegment]:
        return [
            TranscriptSegment(start=0.0, end=3.5, text="Hello, welcome to the meeting.", confidence=0.95, language=language or "en"),
            TranscriptSegment(start=3.5, end=7.0, text="Thanks for having me.", confidence=0.92, language=language or "en"),
            TranscriptSegment(start=7.0, end=12.0, text="Let's discuss the project timeline.", confidence=0.88, language=language or "en"),
            TranscriptSegment(start=12.0, end=16.0, text="I think we need two more weeks.", confidence=0.90, language=language or "en"),
        ]


class MockDiarizationService:
    """Returns fixture speaker intervals without calling pyannote."""

    def diarize(
        self,
        audio_path: str,
        num_speakers: int | None = None,
    ) -> list[SpeakerInterval]:
        return [
            SpeakerInterval(speaker_label="SPEAKER_00", start=0.0, end=3.5),
            SpeakerInterval(speaker_label="SPEAKER_01", start=3.5, end=7.0),
            SpeakerInterval(speaker_label="SPEAKER_00", start=7.0, end=12.0),
            SpeakerInterval(speaker_label="SPEAKER_01", start=12.0, end=16.0),
        ]


class MockSummarizationService:
    """Returns fixture summary without calling Gemini."""

    def __init__(self, should_fail: str | None = None):
        """Args: should_fail — 'rate_limit' or 'unavailable' to simulate errors."""
        self._should_fail = should_fail

    def summarize(
        self,
        segments: list[LabelledSegment],
        speaker_names: dict[str, str],
        mode: Literal["meeting", "debate"],
        language_name: str | None = None,
    ) -> ConversationSummary:
        self.last_language_name = language_name
        if self._should_fail == "rate_limit":
            from app.lib.summarization import RateLimitError
            raise RateLimitError(retry_after_seconds=30)
        if self._should_fail == "unavailable":
            from app.lib.summarization import ServiceUnavailableError
            raise ServiceUnavailableError("Mock service unavailable")

        debate_claims = None
        if mode == "debate":
            debate_claims = [
                {"speaker": list(speaker_names.values())[0] if speaker_names else "Speaker 1", "claim": "We need more time for testing."},
                {"speaker": list(speaker_names.values())[1] if len(speaker_names) > 1 else "Speaker 2", "claim": "The current timeline is sufficient."},
            ]

        return ConversationSummary(
            overview="This was a productive meeting discussing project timeline and deliverables.",
            key_points=[
                "Project timeline was reviewed",
                "Two additional weeks were proposed",
                "Team agreed to reassess next week",
            ],
            decisions=[
                "Extend timeline by one week as a compromise",
            ],
            action_items=[
                {"text": "Update project plan with new dates", "owner": list(speaker_names.values())[0] if speaker_names else None},
                {"text": "Send status report to stakeholders", "owner": list(speaker_names.values())[1] if len(speaker_names) > 1 else None},
            ],
            debate_claims=debate_claims,
        )

    def translate_summary(self, summary: ConversationSummary, language_name: str) -> ConversationSummary:
        self.translate_calls = getattr(self, "translate_calls", 0) + 1
        return ConversationSummary(
            overview=f"[{language_name}] {summary.overview}",
            key_points=[f"[{language_name}] {p}" for p in summary.key_points],
            decisions=[f"[{language_name}] {d}" for d in summary.decisions],
            action_items=[{**a, "text": f"[{language_name}] {a['text']}"} for a in summary.action_items],
            debate_claims=summary.debate_claims,
        )

    # ---- email + chat (the real Gemini service implements the same methods) ----
    def generate_email(self, **kwargs):
        self.email_calls = getattr(self, "email_calls", [])
        self.email_calls.append(kwargs)
        if self._should_fail == "rate_limit":
            from app.lib.summarization import RateLimitError
            raise RateLimitError(retry_after_seconds=30)
        if self._should_fail == "email_unavailable":
            from app.lib.summarization import ServiceUnavailableError
            raise ServiceUnavailableError("Mock AI down")
        who = kwargs.get("recipients") or "team"
        return (f"Follow-up: {kwargs['title']}", f"Hi {who},\n\nThanks for meeting. ({kwargs['tone']}, {kwargs['length']})\n\n{kwargs.get('sender_name') or '[Your name]'}")

    def answer_question(self, **kwargs):
        self.chat_calls = getattr(self, "chat_calls", [])
        self.chat_calls.append(kwargs)
        if self._should_fail == "rate_limit":
            from app.lib.summarization import RateLimitError
            raise RateLimitError(retry_after_seconds=30)
        if self._should_fail == "email_unavailable":
            from app.lib.summarization import ServiceUnavailableError
            raise ServiceUnavailableError("Mock AI down")
        # cites line 2 and a bogus line 99 (must be dropped by the API)
        return f"Answer to: {kwargs['question']}", [2, 99]
