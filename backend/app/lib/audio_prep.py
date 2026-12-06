"""Audio preparation: decode ANY supported input (audio or MP4 video) ONCE
into a 16 kHz mono PCM WAV that both Whisper and pyannote can read quickly.

Why this matters for speed:
  * Whisper and pyannote each used to decode the original file separately
    (and torchaudio cannot reliably decode MP4/M4A/WEBM at all).
  * ffmpeg decoding is ~50-100x real-time, so this step takes a few seconds.
  * `-vn` drops the video stream, so a 100 MB MP4 costs nothing extra.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

# Evens out loud/quiet speakers (e.g. one person close to a laptop mic, one far away),
# so the quiet one is not lost by speaker detection or the transcription.
NORMALIZE_FILTER = "dynaudnorm=f=150:g=15"

WAV_HEADER_BYTES = 44
BYTES_PER_SECOND = 16000 * 2  # 16 kHz * 16-bit mono


class AudioPrepError(RuntimeError):
    """Raised when ffmpeg is missing or cannot decode the file."""


def find_ffmpeg() -> str:
    """Return a usable ffmpeg executable (system first, bundled fallback)."""
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg  # bundled static binary, no system install needed

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - depends on environment
        raise AudioPrepError(
            "ffmpeg not found. Install it (https://ffmpeg.org) or run "
            "`pip install imageio-ffmpeg`."
        ) from exc


def prepare_audio(
    src_path: str, out_dir: str | Path | None = None, normalize: bool = False
) -> tuple[str, float]:
    """Convert `src_path` to 16 kHz mono WAV. Returns (wav_path, duration_seconds).

    The result is cached as `processed_16k.wav` next to the source, so
    retries and re-processing skip the conversion.
    """
    src = Path(src_path)
    dst_dir = Path(out_dir) if out_dir else src.parent
    dst_dir.mkdir(parents=True, exist_ok=True)
    # Normalised copies get their own name so old cached files are never reused by mistake.
    dst = dst_dir / ("processed_16k_norm.wav" if normalize else "processed_16k.wav")

    if dst.exists() and dst.stat().st_size > WAV_HEADER_BYTES:
        return str(dst), wav_duration_seconds(dst)

    cmd = [
        find_ffmpeg(),
        "-y", "-nostdin", "-loglevel", "error",
        "-threads", str(os.cpu_count() or 1),
        "-i", str(src),
        "-vn",                 # ignore video track (MP4 support)
        *(["-af", NORMALIZE_FILTER] if normalize else []),
        "-ac", "1",            # mono
        "-ar", "16000",        # 16 kHz (what Whisper/pyannote use internally)
        "-c:a", "pcm_s16le",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dst.exists() or dst.stat().st_size <= WAV_HEADER_BYTES:
        dst.unlink(missing_ok=True)
        detail = (proc.stderr or "").strip().splitlines()[-1:] or ["unknown error"]
        raise AudioPrepError(
            f"Could not read audio from '{src.name}' (no audio track or corrupt file): {detail[0]}"
        )

    return str(dst), wav_duration_seconds(dst)


def wav_duration_seconds(wav_path: str | Path) -> float:
    """Duration of a 16 kHz mono 16-bit WAV, computed from its size."""
    size = Path(wav_path).stat().st_size
    return max(0.0, (size - WAV_HEADER_BYTES) / BYTES_PER_SECOND)
