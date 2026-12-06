"""Unclear-speech detection.

Whisper reports, for every segment, how sure it is about what it heard. We turn
those signals (plus overlapping speakers) into plain reasons shown in the UI:

  low_confidence      the model was unsure of the words (mumbling, accent, far from mic)
  background_noise    the model thinks the segment is mostly non-speech
  repetitive          repeated words/phrases: typical of a hallucinated transcript
  overlapping_speech  another speaker was talking at the same time
"""

from __future__ import annotations

import math

from app.models import SpeakerInterval, TranscriptSegment

REASON_LABELS = {
    "low_confidence": "Low confidence",
    "background_noise": "Background noise",
    "repetitive": "Repetitive text",
    "overlapping_speech": "Overlapping speakers",
}


def clarity_percent(confidence: float | None) -> int | None:
    """Whisper's avg_logprob (<= 0) as an easy 0-100 score."""
    if confidence is None:
        return None
    return max(0, min(100, round(math.exp(min(confidence, 0.0)) * 100)))


def overlap_with_other_speakers(
    start: float, end: float, speaker: str, intervals: list[SpeakerInterval]
) -> float:
    """Fraction (0..1) of [start, end] during which a DIFFERENT speaker was also talking."""
    dur = end - start
    if dur <= 0:
        return 0.0
    covered = 0.0
    spans = sorted(
        (max(start, iv.start), min(end, iv.end))
        for iv in intervals
        if iv.speaker_label != speaker and iv.end > start and iv.start < end
    )
    cur_s = cur_e = None
    for s, e in spans:            # merge spans so overlaps are not counted twice
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                covered += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        covered += cur_e - cur_s
    return min(1.0, covered / dur)


def assess(
    seg: TranscriptSegment,
    other_speaker_overlap: float = 0.0,
    logprob_threshold: float = -1.0,
) -> tuple[str, ...]:
    """Reasons this segment may be unclear (empty tuple = clear)."""
    reasons: list[str] = []
    if seg.confidence is not None and seg.confidence < logprob_threshold:
        reasons.append("low_confidence")
    if seg.no_speech_prob is not None and seg.no_speech_prob > 0.5:
        reasons.append("background_noise")
    if seg.compression_ratio is not None and seg.compression_ratio > 2.4:
        reasons.append("repetitive")
    if other_speaker_overlap > 0.35:
        reasons.append("overlapping_speech")
    return tuple(reasons)
