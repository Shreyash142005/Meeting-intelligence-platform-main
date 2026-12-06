"""Audio preparation: MP4 and audio inputs become 16 kHz mono WAV."""

import subprocess
import wave

import pytest

from app.lib.audio_prep import AudioPrepError, find_ffmpeg, prepare_audio


@pytest.fixture
def sample_mp4(tmp_path):
    out = tmp_path / "meeting.mp4"
    subprocess.run(
        [find_ffmpeg(), "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
         "-f", "lavfi", "-i", "color=c=black:s=64x64:d=3",
         "-shortest", "-c:v", "libx264", "-c:a", "aac", str(out)],
        check=True,
    )
    return out


def test_mp4_audio_is_extracted_to_16k_mono_wav(sample_mp4):
    wav_path, duration = prepare_audio(str(sample_mp4))
    with wave.open(wav_path) as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
    assert 2.5 < duration < 3.5


def test_result_is_cached(sample_mp4):
    first, _ = prepare_audio(str(sample_mp4))
    mtime = __import__("os").path.getmtime(first)
    second, _ = prepare_audio(str(sample_mp4))
    assert first == second
    assert __import__("os").path.getmtime(second) == mtime


def test_corrupt_file_raises(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a real video")
    with pytest.raises(AudioPrepError):
        prepare_audio(str(bad))
