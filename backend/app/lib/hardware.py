"""Small helpers to adapt to the GPU that is actually present."""

from __future__ import annotations


def gpu_vram_gb() -> float | None:
    """Total VRAM of GPU 0 in GB, or None when there is no usable CUDA GPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 1e9
    except Exception:
        pass
    return None


def use_parallel_steps(setting: str = "auto") -> bool:
    """Should transcription and diarization run at the same time?

    On a small GPU (< 8 GB) both models fight for memory, the first CUDA
    out-of-memory forces Whisper back to CPU and everything gets SLOWER, so
    "auto" runs them one after the other there. CPU-only or big GPUs: parallel.
    """
    s = (setting or "auto").strip().lower()
    if s in ("1", "true", "yes", "parallel"):
        return True
    if s in ("0", "false", "no", "sequential"):
        return False
    vram = gpu_vram_gb()
    return vram is None or vram >= 8
