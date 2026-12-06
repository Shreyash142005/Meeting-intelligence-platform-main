"""Live state of running processing jobs: cancellation flag + progress for ETA.

One JobState exists per conversation while its pipeline is running. It lives in
memory only (a server restart also kills the pipeline, so nothing is lost).
The cancel flag is a threading.Event so worker threads (Whisper, pyannote) can
check it between chunks and stop quickly.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

CANCEL_MESSAGE = "Processing was stopped by the user."


class CancelledByUser(Exception):
    """Raised inside the pipeline/workers when the user pressed Stop."""


@dataclass
class JobState:
    conversation_id: str
    started_at: float = field(default_factory=time.time)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    phase: str = "preparing"            # preparing | transcribing | diarizing | analyzing | summarizing
    audio_seconds: float | None = None  # known once ffmpeg has decoded the file
    asr_device: str = "cpu"
    diar_device: str = "cpu"
    diar_enabled: bool = True
    parallel: bool = True               # False = diarization starts after transcription
    asr_t0: float | None = None
    asr_pct: float = 0.0                # 0..1, from Whisper segment timestamps
    asr_done: bool = False
    diar_t0: float | None = None
    diar_done: bool = False
    summary_t0: float | None = None
    notes: list = field(default_factory=list)   # warnings to show the user

    def set_asr_progress(self, fraction: float) -> None:
        self.asr_pct = max(self.asr_pct, min(1.0, fraction))

    def check_cancel(self) -> None:
        if self.cancel_event.is_set():
            raise CancelledByUser()


_jobs: dict[str, JobState] = {}


def start_job(conversation_id: str) -> JobState:
    job = JobState(conversation_id=conversation_id)
    _jobs[conversation_id] = job
    return job


def get_job(conversation_id: str) -> JobState | None:
    return _jobs.get(conversation_id)


def finish_job(conversation_id: str) -> None:
    _jobs.pop(conversation_id, None)


def request_cancel(conversation_id: str) -> bool:
    """Ask a running job to stop. Returns False if no job is running."""
    job = _jobs.get(conversation_id)
    if job is None:
        return False
    job.cancel_event.set()
    return True
