"""WhisperService — faster-whisper adapter implementing TranscriptionService.

Speed-ups: GPU (float16) when usable, batched decoding, greedy search, VAD,
no word timestamps, separate smaller model for long recordings.

Robustness (Windows!):
  * makes the CUDA DLLs shipped with torch / nvidia-* pip packages discoverable
    (fixes "Library cublas64_12.dll is not found or cannot be loaded")
  * probes the GPU at load time and automatically falls back to CPU instead of
    failing the whole transcription when CUDA libraries are missing
  * reports live progress and honours the user's Stop request
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Callable

from app.lib.job_control import CancelledByUser
from app.lib.languages import detect_script_language
from app.models import TranscriptSegment

logger = logging.getLogger(__name__)

_dlls_prepared = False


def _prepare_cuda_dlls() -> None:
    """Windows: expose cuBLAS/cuDNN DLLs from torch or `nvidia-*` wheels to ctranslate2."""
    global _dlls_prepared
    if _dlls_prepared or os.name != "nt":
        return
    _dlls_prepared = True
    dirs: list[Path] = []
    try:
        import torch  # importing torch loads its bundled CUDA DLLs into this process

        dirs.append(Path(torch.__file__).parent / "lib")
    except Exception:
        pass
    try:
        import site
        import sysconfig

        bases = {sysconfig.get_paths()["purelib"], *site.getsitepackages()}
        for base in bases:
            nv = Path(base) / "nvidia"
            if nv.is_dir():
                dirs.extend(nv.glob("*/bin"))
    except Exception:
        pass
    for d in dirs:
        if d.is_dir():
            try:
                os.add_dll_directory(str(d))
            except (OSError, AttributeError):
                pass
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")


def _cuda_available() -> bool:
    try:
        _prepare_cuda_dlls()
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _is_oom(exc: Exception) -> bool:
    return "out of memory" in str(exc).lower()


def _is_cuda_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(k in msg for k in ("cublas", "cudnn", "cuda", "cudart", "libcu", ".dll", ".so"))


class WhisperService:
    """Transcription using faster-whisper (CTranslate2)."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
        batch_size: int = 16,
        beam_size: int = 1,
        long_audio_minutes: int = 20,
        long_audio_model_size: str = "",
        cpu_threads: int = 0,
        default_language: str = "",
        non_english_model_size: str = "",
    ) -> None:
        self._non_english_size = non_english_model_size or ""
        self._default_language = default_language or None
        self._model_size = model_size
        self._long_model_size = long_audio_model_size or model_size
        self._long_audio_seconds = long_audio_minutes * 60
        self._batch_size = batch_size
        self._beam_size = beam_size
        self._cpu_threads = cpu_threads or (os.cpu_count() or 4)
        self._requested_compute = compute_type

        use_cuda = device == "cuda" or (device == "auto" and _cuda_available())
        self._device = "cuda" if use_cuda else "cpu"
        self._compute_type = (
            compute_type if compute_type != "auto" else ("float16" if use_cuda else "int8")
        )
        if self._device == "cuda":
            from app.lib.hardware import gpu_vram_gb

            vram = gpu_vram_gb()
            self._low_vram = vram is not None and vram < 6
            if vram is not None and vram < 6 and self._batch_size > 8:
                logger.info("GPU has %.1f GB: using Whisper batch size 8 (was %d)", vram, self._batch_size)
                self._batch_size = 8
        if not hasattr(self, "_low_vram"):
            self._low_vram = False
        self._models: dict[str, tuple] = {}  # size -> (model, batched_pipeline|None)
        self._lock = threading.Lock()

    @property
    def device(self) -> str:
        return self._device

    # ------------------------------------------------------------------ load
    def _build(self, size: str):
        from faster_whisper import WhisperModel

        logger.info(
            "Loading faster-whisper '%s' on %s (%s, %d threads)...",
            size, self._device, self._compute_type, self._cpu_threads,
        )
        model = WhisperModel(
            size,
            device=self._device,
            compute_type=self._compute_type,
            cpu_threads=self._cpu_threads,
            num_workers=2,
        )
        if self._device == "cuda":
            # Missing cuBLAS/cuDNN only shows up when the first matrix multiply
            # runs, so run one tiny inference NOW rather than mid-upload.
            import numpy as np

            segs, _ = model.transcribe(
                np.zeros(16000, dtype="float32"), language="en", beam_size=1,
                without_timestamps=True,
            )
            list(segs)
        batched = None
        try:
            from faster_whisper import BatchedInferencePipeline  # >= 1.1.0

            batched = BatchedInferencePipeline(model=model)
        except ImportError:
            logger.warning("faster-whisper < 1.1.0: batched mode unavailable")
        return model, batched

    def _switch_to_cpu(self, reason: Exception) -> None:
        logger.warning(
            "GPU/CUDA unusable (%s). Falling back to CPU. For GPU speed install a CUDA "
            "build of torch (see README) and restart the server.", reason,
        )
        with self._lock:
            self._device = "cpu"
            self._compute_type = "int8" if self._requested_compute in ("auto", "float16") else self._requested_compute
            self._models.clear()

    def _load_model(self, size: str | None = None):
        size = size or self._model_size
        for _ in range(2):
            with self._lock:
                if size in self._models:
                    return self._models[size]
                _prepare_cuda_dlls()
                if self._low_vram and self._device == "cuda" and self._models:
                    # 4 GB cards cannot hold two Whisper models: free the old one first
                    self._models.clear()
                    import gc

                    gc.collect()
                try:
                    self._models[size] = self._build(size)
                    logger.info("Whisper model '%s' ready on %s.", size, self._device)
                    return self._models[size]
                except Exception as exc:
                    if not (self._device == "cuda" and _is_cuda_error(exc)):
                        raise
                    err = exc
            self._switch_to_cpu(err)
        raise RuntimeError("Could not load Whisper model")

    def release_gpu(self) -> None:
        """Free GPU memory (small cards): called before speaker detection needs the space."""
        if self._low_vram and self._device == "cuda":
            with self._lock:
                self._models.clear()
            import gc

            gc.collect()
            logger.info("Whisper model released from the GPU for speaker detection")

    def warmup(self) -> None:
        """Load the default model at startup so the first request is fast."""
        self._load_model(self._model_size)

    # ------------------------------------------------------------ transcribe
    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        duration_seconds: float | None = None,
        progress_cb: Callable[[float], None] | None = None,
        cancel_event: threading.Event | None = None,
        multilingual: bool = False,
    ) -> list[TranscriptSegment]:
        """Transcribe audio file and return timestamped segments.

        language      Whisper language code ("mr", "hi", "gu", "en" ...) or None to auto-detect.
        multilingual  the meeting switches between languages: detect the language per chunk.
        """
        language = language or self._default_language
        for _ in range(8):
            try:
                return self._transcribe_once(audio_path, language, duration_seconds, progress_cb, cancel_event, multilingual)
            except CancelledByUser:
                raise
            except Exception as exc:
                if self._device != "cuda":
                    raise
                if _is_oom(exc) and self._batch_size > 1:
                    # Another model is probably sharing the GPU: retry on the GPU with
                    # smaller batches before giving up (CPU is 5-10x slower).
                    self._batch_size = max(1, self._batch_size // 2)
                    logger.warning("GPU out of memory; retrying Whisper with batch size %d", self._batch_size)
                    continue
                if _is_cuda_error(exc):
                    self._switch_to_cpu(exc)
                    continue
                raise
        raise RuntimeError("Transcription failed after repeated GPU errors")

    # ---------------------------------------------------------- model choice
    def _detect_language(self, audio_path: str) -> tuple[str | None, float]:
        """Cheap language check on the first minutes (uses the already-loaded default model)."""
        try:
            from faster_whisper.audio import decode_audio

            model, _ = self._load_model(self._model_size)
            audio = decode_audio(audio_path, sampling_rate=16000)[: 16000 * 240]
            lang, prob, _ = model.detect_language(
                audio, vad_filter=True, language_detection_segments=4
            )
            logger.info("Language check: %s (%.0f%% sure)", lang, prob * 100)
            return lang, float(prob)
        except Exception as exc:
            logger.warning("Language check failed (%s); letting Whisper decide", str(exc)[:120])
            return None, 0.0

    def _pick_model_size(self, audio_path, language, multilingual, duration_seconds):
        """Returns (model_size, language_to_use)."""
        non_english = False
        if language:
            non_english = language != "en"
        elif multilingual:
            non_english = True
        elif self._non_english_size and self._non_english_size != self._model_size:
            lang, prob = self._detect_language(audio_path)
            if lang and prob >= 0.7:
                language = lang                 # saves Whisper repeating the detection
            non_english = not (lang == "en" and prob >= 0.6)

        if non_english and self._non_english_size:
            return self._non_english_size, language    # accuracy matters more than speed here
        if duration_seconds and duration_seconds > self._long_audio_seconds:
            return self._long_model_size, language
        return self._model_size, language

    def _transcribe_once(self, audio_path, language, duration_seconds, progress_cb, cancel_event, multilingual=False):
        size, language = self._pick_model_size(audio_path, language, multilingual, duration_seconds)
        model, batched = self._load_model(size)

        common: dict = {
            "beam_size": self._beam_size,
            "word_timestamps": False,
            "vad_filter": True,
            "vad_parameters": {"min_silence_duration_ms": 500},
            "condition_on_previous_text": False,
        }
        if multilingual:
            common["multilingual"] = True      # per-chunk language detection (mixed meetings)
        elif language:
            common["language"] = language

        if batched is not None:
            try:
                segments_gen, info = batched.transcribe(
                    audio_path, batch_size=self._batch_size,
                    without_timestamps=False, **common,
                )
            except TypeError:
                kwargs = {k: v for k, v in common.items() if k in ("beam_size", "language", "multilingual")}
                segments_gen, info = batched.transcribe(audio_path, batch_size=self._batch_size, **kwargs)
        else:
            segments_gen, info = model.transcribe(audio_path, **common)

        logger.info(
            "Transcribing in: %s (prob %.2f), model=%s on %s%s",
            info.language, info.language_probability, size, self._device,
            ", mixed-language mode" if multilingual else "",
        )
        total = duration_seconds or getattr(info, "duration", None) or 0

        result: list[TranscriptSegment] = []
        for seg in segments_gen:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledByUser()
            if progress_cb and total:
                progress_cb(seg.end / total)
            text = seg.text.strip()
            if not text or seg.end <= seg.start:
                continue
            seg_lang = detect_script_language(text, info.language) if multilingual else info.language
            result.append(
                TranscriptSegment(
                    start=round(seg.start, 3),
                    end=round(seg.end, 3),
                    text=text,
                    confidence=round(seg.avg_logprob, 4) if seg.avg_logprob else None,
                    language=seg_lang,
                    no_speech_prob=round(seg.no_speech_prob, 3) if seg.no_speech_prob is not None else None,
                    compression_ratio=round(seg.compression_ratio, 2) if seg.compression_ratio is not None else None,
                )
            )
        if progress_cb:
            progress_cb(1.0)
        return result
