"""Which Whisper model/language is used for English, Marathi, Hindi, Gujarati, mixed meetings."""

from app.services.whisper_service import WhisperService


def svc(detect=None):
    s = WhisperService(device="cpu", model_size="small", long_audio_model_size="base",
                       long_audio_minutes=20, non_english_model_size="medium")
    s._detect_language = lambda path: detect or (None, 0.0)
    return s


def pick(s, language=None, multilingual=False, duration=300):
    return s._pick_model_size("x.wav", language, multilingual, duration)


def test_english_uses_fast_model():
    assert pick(svc(), "en") == ("small", "en")


def test_marathi_hindi_gujarati_use_bigger_model_even_for_long_audio():
    for code in ("mr", "hi", "gu"):
        assert pick(svc(), code) == ("medium", code)
        assert pick(svc(), code, duration=3000) == ("medium", code)   # no downgrade to 'base'


def test_long_english_still_uses_long_audio_model():
    assert pick(svc(), "en", duration=3000) == ("base", "en")


def test_auto_detects_hindi_then_uses_bigger_model():
    assert pick(svc(("hi", 0.93))) == ("medium", "hi")


def test_auto_detects_english_with_confidence_keeps_fast_model():
    assert pick(svc(("en", 0.96))) == ("small", "en")


def test_auto_unsure_or_failed_detection_is_treated_as_non_english():
    assert pick(svc(("en", 0.4)))[0] == "medium"
    assert pick(svc())[0] == "medium"


def test_mixed_language_meeting_uses_bigger_model_and_per_chunk_detection():
    assert pick(svc(("en", 0.99)), multilingual=True)[0] == "medium"


def test_no_extra_model_configured_means_old_behaviour():
    s = WhisperService(device="cpu", model_size="small", non_english_model_size="")
    assert s._pick_model_size("x.wav", "mr", False, 300) == ("small", "mr")
