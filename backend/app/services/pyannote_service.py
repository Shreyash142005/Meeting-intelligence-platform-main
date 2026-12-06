"""PyannoteService — pyannote.audio adapter implementing DiarizationService.

Speed-ups: GPU when torch has CUDA, larger batches, pre-converted 16 kHz WAV,
pipeline loaded once at startup. A per-batch hook makes the Stop button work.
"""

from __future__ import annotations

import copy
import logging
import threading

from app.lib.job_control import CancelledByUser
from app.models import SpeakerInterval

logger = logging.getLogger(__name__)

GATED_HELP = (
    "Could not load the speaker-diarization model. Fix: (1) create a Hugging Face "
    "token (Read) and put it in backend/.env as HUGGINGFACE_TOKEN=hf_..., "
    "(2) open https://hf.co/pyannote/speaker-diarization-3.1 and "
    "https://hf.co/pyannote/segmentation-3.0 while logged in and accept the terms, "
    "(3) restart the backend."
)


class PyannoteService:
    """Speaker diarization using pyannote.audio (needs a Hugging Face token)."""

    def __init__(self, hf_token: str, cpu_threads: int = 0) -> None:
        self._hf_token = hf_token
        self._cpu_threads = cpu_threads
        self._pipeline = None  # lazy-loaded
        self._device = "cpu"
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()   # one diarization at a time (relaxed mode edits shared settings)

    @property
    def device(self) -> str:
        return self._device

    def _load_pipeline(self):
        with self._lock:
            if self._pipeline is not None:
                return
            if not self._hf_token:
                raise RuntimeError("HUGGINGFACE_TOKEN is empty. " + GATED_HELP)

            import torch
            from pyannote.audio import Pipeline

            if self._cpu_threads:
                torch.set_num_threads(self._cpu_threads)

            logger.info("Loading pyannote speaker-diarization pipeline...")
            pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self._hf_token,
            )
            # from_pretrained returns None (instead of raising) for gated/unauthorised models
            if pipeline is None:
                raise RuntimeError(GATED_HELP)

            batch = 16
            if torch.cuda.is_available():
                pipeline.to(torch.device("cuda"))
                self._device = "cuda"
                batch = 32  # safe for 4 GB cards; Whisper shares the GPU
            else:
                logger.warning(
                    "torch has no CUDA support, diarization will run on CPU. "
                    "Install a CUDA build of torch for much faster diarization."
                )
            for attr in ("segmentation_batch_size", "embedding_batch_size"):
                if hasattr(pipeline, attr):
                    setattr(pipeline, attr, batch)
            self._pipeline = pipeline
            logger.info("Diarization pipeline loaded on %s.", self._device)

    def warmup(self) -> None:
        self._load_pipeline()

    def diarize(
        self,
        audio_path: str,
        num_speakers: int | None = None,
        cancel_event: threading.Event | None = None,
        relaxed: bool = False,
    ) -> list[SpeakerInterval]:
        """Run speaker diarization and return speaker intervals.

        relaxed=True makes speaker clustering more sensitive: it keeps small speaker groups
        (default drops groups under 12 voice samples, which removes a quiet/short-talking
        second person) and separates similar voices more easily.
        """
        self._load_pipeline()
        assert self._pipeline is not None

        kwargs: dict = {}
        if num_speakers is not None:
            kwargs["num_speakers"] = num_speakers
        if cancel_event is not None:
            def hook(step_name, step_artifact, *args, **kw):
                # pyannote calls this after every batch: raising aborts the run
                if cancel_event.is_set():
                    raise CancelledByUser()
            kwargs["hook"] = hook

        import torch
        import torchaudio

        waveform, sr = torchaudio.load(audio_path)
        if sr != 16000:
            waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
            sr = 16000
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        with self._infer_lock:
            saved = self._set_relaxed() if relaxed else None
            try:
                diarization = self._run(waveform, sr, kwargs)
            finally:
                if saved is not None:
                    self._restore(saved)

        return [
            SpeakerInterval(
                speaker_label=speaker,
                start=round(turn.start, 3),
                end=round(turn.end, 3),
            )
            for turn, _, speaker in diarization.itertracks(yield_label=True)
        ]

    # ------------------------------------------------------------ helpers
    def _set_relaxed(self):
        """Make clustering more sensitive. Returns the previous settings (to restore) or None."""
        import torch  # noqa: F401  (pipeline needs torch loaded)

        try:
            saved = copy.deepcopy(self._pipeline.parameters(instantiated=True))
            new = copy.deepcopy(saved)
            clustering = new.get("clustering", {})
            if "min_cluster_size" in clustering:
                clustering["min_cluster_size"] = 4
            if "threshold" in clustering:
                clustering["threshold"] = round(clustering["threshold"] * 0.8, 4)
            self._pipeline.instantiate(new)
            logger.info("Using sensitive speaker settings: %s", clustering)
            return saved
        except Exception as exc:
            logger.warning("Could not apply sensitive speaker settings (%s)", str(exc)[:120])
            return None

    def _restore(self, saved) -> None:
        try:
            self._pipeline.instantiate(saved)
        except Exception as exc:
            logger.warning("Could not restore speaker settings (%s)", str(exc)[:120])

    def _run(self, waveform, sr, kwargs):
        import torch

        try:
            return self._pipeline({"waveform": waveform, "sample_rate": sr}, **kwargs)
        except RuntimeError as exc:
            if self._device != "cuda" or "out of memory" not in str(exc).lower():
                raise
            # Small GPU shared with Whisper: finish on CPU instead of failing
            logger.warning("GPU out of memory during diarization; retrying on CPU.")
            torch.cuda.empty_cache()
            self._pipeline.to(torch.device("cpu"))
            self._device = "cpu"
            return self._pipeline({"waveform": waveform, "sample_rate": sr}, **kwargs)
