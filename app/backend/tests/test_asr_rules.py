"""pure rules: VAD regions and chunking (WF-03 section 2), language decisions (section 3),
guards (section 5) and the corrections overlay (section 6, I10). No models."""

from __future__ import annotations

import math

import pytest

from wele.asr import lid
from wele.asr.chunking import FRAME_S, ChunkParams, Span, VadParams, chunk_id, make_chunks, speech_regions
from wele.asr.guards import (
    GuardParams,
    RawSegment,
    apply_guards,
    correction_warnings,
    detect_script,
    has_repetition,
    is_no_speech,
    script_matches,
    segment_script,
    whisper_confidence,
)
from wele.asr.transcript import overlay

# Speech regions ---------------------------------------------------------------------------------------------

def frames(*parts: tuple[float, float]) -> list[float]:
    """(seconds, probability) runs -> per-frame probabilities."""
    out: list[float] = []
    for seconds, p in parts:
        out.extend([p] * round(seconds / FRAME_S))
    return out


def test_regions_follow_threshold_and_padding() -> None:
    probs = frames((1.0, 0.0), (2.0, 0.9), (2.0, 0.0))
    [region] = speech_regions(probs, VadParams())
    assert region.start == pytest.approx(1.0 - 0.2, abs=0.04) and region.end == pytest.approx(3.0 + 0.2, abs=0.04)


def test_too_short_speech_is_dropped() -> None:
    probs = frames((1.0, 0.0), (0.15, 0.9), (1.0, 0.0))  # 150 ms < 250 ms
    assert speech_regions(probs, VadParams()) == []


def test_a_short_pause_does_not_end_speech() -> None:
    probs = frames((0.5, 0.0), (1.0, 0.9), (0.3, 0.0), (1.0, 0.9), (1.0, 0.0))  # 300 ms < 400 ms of silence
    assert len(speech_regions(probs, VadParams())) == 1
    probs = frames((0.5, 0.0), (1.0, 0.9), (0.6, 0.0), (1.0, 0.9), (1.0, 0.0))  # 600 ms: two regions
    assert len(speech_regions(probs, VadParams())) == 2


def test_probabilities_between_the_two_thresholds_keep_speech_going() -> None:
    probs = frames((0.5, 0.0), (1.0, 0.9), (1.0, 0.4), (1.0, 0.0))  # 0.4 > 0.5 - 0.15: still speech
    [region] = speech_regions(probs, VadParams())
    assert region.end == pytest.approx(2.5 + 0.2, abs=0.04)


def test_padding_never_overlaps_a_neighbour() -> None:
    probs = frames((1.0, 0.9), (0.45, 0.0), (1.0, 0.9))  # 450 ms gap < 2 x 200 ms padding? no: 450 > 400
    regions = speech_regions(probs, VadParams())
    assert len(regions) == 2 and regions[0].end <= regions[1].start


def test_padding_stops_at_the_ends_of_the_audio() -> None:
    [region] = speech_regions(frames((2.0, 0.9)), VadParams(), total_s=2.0)
    assert region.start == 0.0 and region.end == 2.0


# Chunks -----------------------------------------------------------------------------------------------------

def test_neighbours_merge_while_short_and_close() -> None:
    chunks = make_chunks([Span(0, 4), Span(4.8, 9), Span(9.9, 14)])
    assert chunks == [Span(0, 14)]


def test_a_gap_over_one_second_is_not_merged() -> None:
    assert make_chunks([Span(0, 4), Span(5.2, 9)]) == [Span(0, 4), Span(5.2, 9)]


def test_merging_stops_at_fifteen_seconds() -> None:
    assert make_chunks([Span(0, 8), Span(8.5, 14), Span(14.5, 20)]) == [Span(0, 14), Span(14.5, 20)]


def test_a_long_region_is_split_at_its_quietest_point_between_8_and_15_s() -> None:
    probs = [0.9] * round(40 / FRAME_S)
    dip = round(11.0 / FRAME_S)
    probs[dip] = 0.52  # the quietest moment in [8, 15)
    probs[round(5.0 / FRAME_S)] = 0.1  # quieter, but before 8 s: ignored
    chunks = make_chunks([Span(0, 40)], ChunkParams(), probs)
    assert chunks[0].end == pytest.approx(dip * FRAME_S, abs=1e-3)
    assert all(c.duration <= 15.0 + 1e-6 for c in chunks)
    assert chunks[0].start == 0 and chunks[-1].end == 40
    assert all(a.end == b.start for a, b in zip(chunks, chunks[1:]))  # no audio lost


def test_without_probabilities_a_long_region_is_cut_every_fifteen_seconds() -> None:
    assert make_chunks([Span(0, 31)]) == [Span(0, 15), Span(15, 30), Span(30, 31)]


def test_chunk_ids() -> None:
    assert [chunk_id(i) for i in (0, 1, 99998)] == ["c_00001", "c_00002", "c_99999"]


# Language decisions ---------------------------------------------------------------------------------------

def P(en: float = 0.0, hi: float = 0.0, ta: float = 0.0, ml: float = 0.0) -> dict[str, float]:
    return {"en": en, "hi": hi, "ta": ta, "ml": ml}


def test_renormalize_keeps_only_the_four_languages() -> None:
    probs = lid.renormalize([("en", 0.2), ("hi", 0.2), ("ur", 0.5), ("ta", 0.1)])
    assert probs == pytest.approx(P(0.4, 0.4, 0.2, 0.0)) and sum(probs.values()) == pytest.approx(1)
    assert lid.renormalize({"fr": 1.0}) == P(0.25, 0.25, 0.25, 0.25)


def test_the_video_prior_is_weighted_by_duration() -> None:
    shares, primary = lid.video_prior([P(en=1), P(ta=1)], [2.0, 8.0])
    assert shares == pytest.approx(P(en=0.2, ta=0.8)) and primary == "ta"


def test_a_confident_chunk_keeps_its_language() -> None:
    d = lid.decide([P(ta=0.9, en=0.1)] * 3, [(0, 5), (5, 10), (10, 15)])
    assert d.languages == ["ta", "ta", "ta"] and d.primary == "ta"


def test_english_plus_an_indian_language_is_mixed() -> None:
    d = lid.decide([P(en=0.45, hi=0.45, ta=0.1)] * 3, [(0, 5), (5, 10), (10, 15)])
    assert d.languages == ["mixed"] * 3
    assert lid.top_indic(P(en=0.45, hi=0.45, ta=0.1)) == "hi"


def test_an_unsure_chunk_falls_back_to_the_primary_language() -> None:
    probs = [P(ml=0.9, en=0.1)] * 4 + [P(ta=0.4, ml=0.35, hi=0.25)] * 3 + [P(ml=0.9, en=0.1)] * 4
    spans = [(i * 5.0, i * 5.0 + 5) for i in range(len(probs))]
    d = lid.decide(probs, spans)
    assert d.primary == "ml" and d.languages[5] == "ml"


def test_smoothing_lets_neighbours_outvote_a_single_odd_chunk() -> None:
    probs = [P(ta=0.95, en=0.05), P(en=0.55, ta=0.45), P(ta=0.95, en=0.05)]
    d = lid.decide(probs, [(0, 5), (5, 10), (10, 15)])
    smoothed = lid.smooth(probs)[1]
    assert smoothed["ta"] == pytest.approx(0.25 * 0.95 + 0.5 * 0.45 + 0.25 * 0.95)
    assert d.languages == ["ta", "ta", "ta"]


def test_smoothing_at_the_ends_uses_the_weights_that_exist() -> None:
    first = lid.smooth([P(en=1), P(hi=1)])[0]
    assert first == pytest.approx(P(en=0.5 / 0.75, hi=0.25 / 0.75))


def test_short_chunks_take_their_nearest_neighbours_language() -> None:
    probs = [P(en=0.95, hi=0.05), P(hi=0.99, en=0.01), P(hi=0.99, en=0.01), P(hi=0.99, en=0.01)]
    spans = [(0.0, 10.0), (10.2, 11.0), (14.0, 24.0), (24.1, 34.0)]  # chunk 2 is 0.8 s, closest to chunk 1
    d = lid.decide(probs, spans)
    assert d.languages[1] == lid.decide_one(lid.smooth(probs)[0], d.primary)
    assert d.languages[1] == "en"


def test_no_speech_means_no_primary_language() -> None:
    d = lid.decide([], [])
    assert d.languages == [] and d.primary is None and d.shares == {}


# Guards ---------------------------------------------------------------------------------------------------

def test_repetitions_of_four_or_more_are_hallucinations() -> None:
    assert has_repetition("thank you thank you thank you thank you")
    assert has_repetition("ok ok ok ok")
    assert not has_repetition("ok ok ok and more")
    assert not has_repetition("the cat sat on the mat and the dog sat too")
    assert has_repetition("नमस्ते नमस्ते नमस्ते नमस्ते")


def test_whisper_no_speech_rule_needs_both_conditions() -> None:
    def seg(nsp: float, lp: float, engine: str = "whisper") -> RawSegment:
        return RawSegment(0, 1, "x", "en", engine, avg_logprob=lp, no_speech_prob=nsp)

    assert is_no_speech(seg(0.7, -1.2))
    assert not is_no_speech(seg(0.7, -0.5))
    assert not is_no_speech(seg(0.5, -1.2))
    assert not is_no_speech(seg(0.9, -2.0, "indicconformer"))


def test_scripts() -> None:
    assert detect_script("hello world") == "Latn"
    assert detect_script("नमस्ते दुनिया") == "Deva"
    assert detect_script("வணக்கம்") == "Taml"
    assert detect_script("നമസ്കാരം") == "Mlym"
    assert detect_script("नमस्ते hello world friends") == "mixed"
    assert detect_script("123 456") is None
    assert script_matches("ta", "வணக்கம் 2024") and not script_matches("ta", "नमस्ते")
    assert script_matches("mixed", "hello") and script_matches("mixed", "வணக்கம்")
    assert segment_script("hi", "नमस्ते") == "Deva" and segment_script("en", "42") == "Latn"
    assert correction_warnings("ml", "hello") == ["script_mismatch"] and correction_warnings("ml", "നമസ്കാരം") == []


def test_guards_assemble_ordered_non_overlapping_segments() -> None:
    raw = [
        RawSegment(5.0, 8.0, "second part", "en", "whisper", avg_logprob=-0.2, no_speech_prob=0.1,
                   words=[{"w": "second", "start": 5.0, "end": 5.5}, {"w": "part", "start": 5.6, "end": 6.0}]),
        RawSegment(1.0, 5.5, "first part", "en", "whisper", avg_logprob=-0.1, no_speech_prob=0.1, words=[]),
        RawSegment(9.0, 10.0, "la la la la", "en", "whisper", avg_logprob=-0.1, no_speech_prob=0.1),
        RawSegment(10.0, 11.0, "um", "en", "whisper", avg_logprob=-1.5, no_speech_prob=0.9),
        RawSegment(12.0, 14.0, "வணக்கம் எல்லோருக்கும்", "ta", "indicconformer"),
        RawSegment(14.0, 16.0, "नमस्ते", "ta", "indicconformer"),
        RawSegment(16.0, 17.0, "   ", "ta", "indicconformer"),
    ]
    segments, report = apply_guards(raw, GuardParams())
    assert [s["segment_id"] for s in segments] == ["s_00001", "s_00002", "s_00003", "s_00004"]
    assert [s["text"] for s in segments] == ["first part", "second part", "வணக்கம் எல்லோருக்கும்", "नमस्ते"]
    assert segments[1]["start"] == 5.5  # moved to where the previous one ends
    assert segments[0]["confidence"] == pytest.approx(math.exp(-0.1), abs=1e-4)
    assert segments[2]["confidence"] is None and segments[2]["script"] == "Taml"
    assert segments[3]["confidence"] == 0.2 and segments[3]["script"] == "Deva"
    assert segments[1]["words"][0] == {"w": "second", "start": 5.0, "end": 5.5}
    assert "words" not in segments[2]
    assert (report.dropped_repetition, report.dropped_no_speech, report.dropped_empty) == (1, 1, 1)
    assert [m["segment_id"] for m in report.script_mismatches] == ["s_00004"]
    assert whisper_confidence(0.5) == 1.0 and whisper_confidence(None) is None


def test_guarded_segments_fit_the_artifact_schema() -> None:
    from wele.contracts.validate import validate

    segments, _ = apply_guards([RawSegment(0, 1, "hello", "en", "whisper", avg_logprob=-0.3, no_speech_prob=0.0,
                                           words=[{"w": "hello", "start": 0, "end": 1}]),
                                RawSegment(1, 2, "hello नमस्ते", "mixed", "indicconformer")])
    validate("stage_artifacts.schema.json", "asr_segments", {"segments": segments})
    assert segments[1]["script"] == "mixed"


# Corrections overlay --------------------------------------------------------------------------------------

def test_the_latest_correction_of_each_segment_wins() -> None:
    segments = [{"segment_id": "s_00001", "text": "a"}, {"segment_id": "s_00002", "text": "b"}]
    corrections = [
        {"segment_id": "s_00002", "original_text": "b", "corrected_text": "B2", "corrected_at": "2026-11-05T10:00:02.000Z"},
        {"segment_id": "s_00002", "original_text": "b", "corrected_text": "B1", "corrected_at": "2026-11-05T10:00:01.000Z"},
        {"segment_id": "s_00009", "original_text": "z", "corrected_text": "Z", "corrected_at": "2026-11-05T10:00:03.000Z"},
    ]
    out = overlay(segments, corrections)
    assert out == [{"segment_id": "s_00001", "text": "a", "corrected": False}, {"segment_id": "s_00002", "text": "B2", "corrected": True}]
    assert segments[1]["text"] == "b"  # the input is not changed
