"""Time estimates: expected total time and time remaining.

The estimate is built from "real-time factors" (processing seconds per second
of audio). Defaults are conservative guesses per device; after every finished
run the REAL speed of this machine is stored (exponential moving average) in a
small JSON file, so estimates get accurate after the first conversation.
During transcription the live progress (Whisper segment timestamps) refines the
estimate further.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

from app.lib.job_control import JobState

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, float] = {
    "asr_rtf:cuda": 0.04, "asr_rtf:cpu": 0.35,
    "diar_rtf:cuda": 0.06, "diar_rtf:cpu": 0.30,
    "summary_s": 20.0,   # Gemini call
    "post_s": 4.0,       # merge + analytics + DB writes
}
FIXED_OVERHEAD_S = 3.0   # VAD / model warm-up per heavy step


class TimingStats:
    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._data: dict[str, float] = {}
        if path and path.exists():
            try:
                self._data = {k: float(v) for k, v in json.loads(path.read_text()).items()}
            except Exception:
                logger.warning("Ignoring unreadable timing stats file %s", path)

    def get(self, key: str) -> float:
        return self._data.get(key, DEFAULTS[key])

    def has_history(self, key: str) -> bool:
        return key in self._data

    def record(self, key: str, value: float, alpha: float = 0.5) -> None:
        """Blend a newly measured value into the stored average."""
        if value <= 0:
            return
        with self._lock:
            old = self._data.get(key)
            self._data[key] = value if old is None else old * (1 - alpha) + value * alpha
            if self._path:
                try:
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                    self._path.write_text(json.dumps(self._data))
                except OSError:
                    pass


def snapshot(job: JobState | None, stats: TimingStats) -> dict | None:
    """Progress info for the UI. None when nothing is running."""
    if job is None:
        return None

    now = time.time()
    elapsed = now - job.started_at
    snap: dict = {
        "phase": job.phase,
        "elapsed_seconds": round(elapsed, 1),
        "cancel_requested": job.cancel_event.is_set(),
        "audio_seconds": job.audio_seconds,
        "remaining_seconds": None,      # None = "still estimating"
        "estimated_total_seconds": None,
        "percent": None,
        "confident": False,
        "overrun": False,
    }
    dur = job.audio_seconds
    if not dur:
        return snap

    asr_key = f"asr_rtf:{job.asr_device}"
    diar_key = f"diar_rtf:{job.diar_device}"
    asr_est = stats.get(asr_key) * dur + FIXED_OVERHEAD_S
    diar_est = stats.get(diar_key) * dur + FIXED_OVERHEAD_S
    confident = stats.has_history(asr_key)

    overrun = False

    # --- speech-to-text ---
    if job.asr_done:
        asr_rem = 0.0
    elif job.asr_t0 is None:
        asr_rem = asr_est
    else:
        el = now - job.asr_t0
        if job.asr_pct >= 0.08 and el >= 3:   # live extrapolation beats the guess
            asr_rem = el * (1 - job.asr_pct) / job.asr_pct
            confident = True
        elif el < asr_est:
            asr_rem = max(2.0, asr_est - el)
        else:
            # Slower than predicted and no live progress yet (e.g. GPU ran out of memory
            # and the job restarted on CPU). Do NOT freeze the clock: assume we are at most
            # about halfway, so the estimate grows honestly instead of sticking at "3 s".
            overrun = True
            asr_rem = max(30.0, el * 0.5)

    # --- speaker diarization ---
    if not job.diar_enabled or job.diar_done:
        diar_rem = 0.0
    elif job.diar_t0 is None:
        diar_rem = diar_est
    else:
        el = now - job.diar_t0
        if el < diar_est:
            diar_rem = max(2.0, diar_est - el)
        else:
            overrun = True
            diar_rem = max(30.0, el * 0.5)

    # parallel: the slower one decides; sequential: they add up
    remaining = max(asr_rem, diar_rem) if job.parallel else asr_rem + diar_rem

    # --- merge/analytics + summary ---
    summary_est = stats.get("summary_s")
    if job.phase == "summarizing" and job.summary_t0:
        remaining += max(2.0, summary_est - (now - job.summary_t0))
    else:
        remaining += stats.get("post_s") + summary_est

    snap["remaining_seconds"] = round(remaining)
    snap["estimated_total_seconds"] = round(elapsed + remaining)
    snap["percent"] = round(100 * elapsed / (elapsed + remaining)) if remaining >= 0 else 100
    snap["confident"] = confident
    snap["overrun"] = overrun
    return snap
