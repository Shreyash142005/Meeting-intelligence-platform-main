"""Gemini error handling: real rate limits vs everything else."""

import json

import pytest

from app.lib.summarization import RateLimitError, ServiceUnavailableError
from app.models import LabelledSegment, TranscriptSegment
from app.services.gemini_service import GeminiService

SEGS = [LabelledSegment(segment=TranscriptSegment(start=0, end=1, text="hi", language="en"),
                        speaker_label="SPEAKER_00", is_low_confidence=False)]
OK = json.dumps({"overview": "ok", "key_points": [], "decisions": [], "action_items": []})


class FakeModel:
    def __init__(self, outcome):
        self.outcome = outcome

    def generate_content(self, prompt, request_options=None):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return type("R", (), {"text": self.outcome})()


def service(outcomes: dict):
    svc = GeminiService(api_key="x", model_name="m1")
    svc.FALLBACK_MODELS = list(outcomes)
    svc._get_model = lambda name=None: FakeModel(outcomes[name])
    svc._discover_models = lambda: None   # no network in tests
    return svc


def test_generate_content_text_is_not_mistaken_for_rate_limit():
    err = Exception("400 API key not valid. models/m1:generateContent failed")
    with pytest.raises(ServiceUnavailableError) as e:
        service({"m1": err}).summarize(SEGS, {}, "meeting")
    assert "GOOGLE_API_KEY" in str(e.value)


def test_unknown_error_is_not_reported_as_rate_limit():
    with pytest.raises(ServiceUnavailableError):
        service({"m1": Exception("something odd in generate_content")}).summarize(SEGS, {}, "meeting")


def test_real_429_reads_retry_delay():
    err = Exception("429 You exceeded your current quota. Please retry in 23.5s.")
    with pytest.raises(RateLimitError) as e:
        service({"m1": err}).summarize(SEGS, {}, "meeting")
    assert e.value.retry_after_seconds == 24


def test_rate_limited_model_falls_over_to_next_model():
    svc = service({"m1": Exception("429 quota exceeded"), "m2": OK})
    assert svc.summarize(SEGS, {}, "meeting").overview == "ok"


def test_daily_quota_message():
    err = Exception("429 Quota exceeded for metric ... GenerateRequestsPerDayPerProjectPerModel")
    with pytest.raises(RateLimitError) as e:
        service({"m1": err}).summarize(SEGS, {}, "meeting")
    assert "daily" in str(e.value)


def test_timeout_plus_unrelated_429_is_not_called_a_rate_limit():
    """Real case from the logs: flash timed out, pro had no free quota (429)."""
    outcomes = {
        "m1": Exception("404 models/m1 is not found"),
        "m2": Exception("504 Deadline expired before operation could complete."),
        "m3": Exception("429 quota exceeded ... GenerateRequestsPerDayPerProjectPerModel-FreeTier"),
    }
    with pytest.raises(ServiceUnavailableError) as e:
        service(outcomes).summarize(SEGS, {}, "meeting")
    assert "m2: timeout" in str(e.value)


def test_all_models_missing_gives_actionable_hint():
    outcomes = {"m1": Exception("404 not found"), "m2": Exception("404 not found")}
    with pytest.raises(ServiceUnavailableError) as e:
        service(outcomes).summarize(SEGS, {}, "meeting")
    assert "available for this API key" in str(e.value)


def test_discovery_prefers_models_the_key_really_has():
    svc = GeminiService(api_key="x", model_name="gemini-2.5-flash")
    svc._discover_models = lambda: ["gemini-flash-latest", "gemini-2.0-flash-exp-image"]
    assert svc._candidate_models()[0] == "gemini-flash-latest"
