"""Language list, script detection, unclear-speech rules, audio normalisation, DB migration."""

import math
import subprocess
import wave

import pytest

from app.lib import languages as L
from app.lib.audio_prep import find_ffmpeg, prepare_audio
from app.lib.clarity import assess, clarity_percent, overlap_with_other_speakers
from app.models import SpeakerInterval, TranscriptSegment


# ---------------------------------------------------------------- languages
def test_all_whisper_languages_are_listed():
    tokenizer = pytest.importorskip("faster_whisper.tokenizer")
    assert set(L.LANGUAGES) == set(tokenizer._LANGUAGE_CODES)


def test_indian_languages_present_and_first():
    for code in ("mr", "hi", "gu", "en"):
        assert code in L.LANGUAGES
    first = [o["code"] for o in L.language_options()[:4]]
    assert first == ["en", "hi", "mr", "gu"]
    assert {o["code"]: o["native"] for o in L.language_options()}["mr"] == "मराठी"


def test_language_validation():
    assert L.is_valid_language(None) and L.is_valid_language("auto") and L.is_valid_language("mr")
    assert not L.is_valid_language("xx")
    assert L.normalize_language("AUTO") is None and L.normalize_language(" Mr ") == "mr"


@pytest.mark.parametrize("text,fallback,expected", [
    ("આપણે કાલે મળીશું", "hi", "gu"),
    ("हम कल मिलेंगे", "mr", "mr"),          # Devanagari: the meeting language decides
    ("हम कल मिलेंगे", None, "hi"),
    ("Let's meet tomorrow", "hi", "en"),
    ("ठीक आहे let's go ahead with the plan", "mr", "en"),   # mostly English words
])
def test_script_language_detection(text, fallback, expected):
    assert L.detect_script_language(text, fallback) == expected


# ------------------------------------------------------------------ clarity
def seg(**kw):
    base = dict(start=0.0, end=4.0, text="hello")
    base.update(kw)
    return TranscriptSegment(**base)


def test_clear_segment_has_no_reasons():
    assert assess(seg(confidence=-0.3, no_speech_prob=0.02, compression_ratio=1.2)) == ()


def test_each_unclear_reason():
    assert assess(seg(confidence=-1.4)) == ("low_confidence",)
    assert assess(seg(no_speech_prob=0.8)) == ("background_noise",)
    assert assess(seg(compression_ratio=3.1)) == ("repetitive",)
    assert assess(seg(), other_speaker_overlap=0.6) == ("overlapping_speech",)
    assert len(assess(seg(confidence=-2, no_speech_prob=0.9), 0.5)) == 3


def test_threshold_is_configurable():
    assert assess(seg(confidence=-0.8), logprob_threshold=-0.7) == ("low_confidence",)
    assert assess(seg(confidence=-0.8), logprob_threshold=-1.0) == ()


def test_clarity_percent():
    assert clarity_percent(None) is None
    assert clarity_percent(0.0) == 100
    assert clarity_percent(math.log(0.5)) == 50


def test_overlap_counts_other_speakers_once():
    ivs = [
        SpeakerInterval("A", 0, 10),
        SpeakerInterval("B", 2, 6),
        SpeakerInterval("C", 4, 8),     # overlaps B: union is 2..8 = 6 s
    ]
    assert overlap_with_other_speakers(0, 10, "A", ivs) == pytest.approx(0.6)
    assert overlap_with_other_speakers(0, 1, "A", ivs) == 0.0


# --------------------------------------------------------- audio normalisation
def test_normalised_copy_is_separate_and_valid(tmp_path):
    src = tmp_path / "quiet.wav"
    subprocess.run([find_ffmpeg(), "-y", "-loglevel", "error", "-f", "lavfi",
                    "-i", "sine=frequency=300:duration=2", "-af", "volume=0.02", str(src)], check=True)
    plain, _ = prepare_audio(str(src))
    norm, dur = prepare_audio(str(src), normalize=True)
    assert plain != norm and norm.endswith("processed_16k_norm.wav")
    with wave.open(norm) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
    assert 1.5 < dur < 2.5
