"""Segment quality guards and assembly (WF-03 section 5). Pure functions.

* Hallucination: drop a segment in which an n-gram repeats 4 or more times in a row; drop a Whisper
  segment whose no-speech probability is above 0.6 and whose average log-probability is below -1.0.
* Script check: ``hi`` -> Devanagari, ``ta`` -> Tamil, ``ml`` -> Malayalam, ``en`` -> Latin,
  ``mixed`` -> Latin or an Indian script. A mismatch sets the confidence to 0.2 and raises a warning.
* Confidence: Whisper exp(average log-probability); IndicConformer null unless the model gives scores.
* IDs ``s_00001`` onwards in time order; a segment that starts before the previous one ends is moved
  to start where the previous one ends.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

EXPECTED_SCRIPT: dict[str, str] = {"en": "Latn", "hi": "Deva", "ta": "Taml", "ml": "Mlym"}
INDIC_SCRIPTS = ("Deva", "Taml", "Mlym")
MIXED_SCRIPT_SHARE = 0.2  # a second script with at least this share of the letters makes the text "mixed"


@dataclass(frozen=True)
class GuardParams:
    repeat_ngram_max: int = 4
    no_speech_prob_max: float = 0.6
    avg_logprob_min: float = -1.0
    mismatch_confidence: float = 0.2

    @classmethod
    def from_settings(cls, settings: object) -> GuardParams:
        return cls(
            repeat_ngram_max=int(getattr(settings, "asr_repeat_ngram_max")),
            no_speech_prob_max=float(getattr(settings, "asr_no_speech_prob_max")),
            avg_logprob_min=float(getattr(settings, "asr_avg_logprob_min")),
            mismatch_confidence=float(getattr(settings, "asr_script_mismatch_confidence")),
        )


@dataclass
class RawSegment:
    """One engine output before the guards, with absolute times (chunk offset already added)."""

    start: float
    end: float
    text: str
    language: str  # the chunk's language: en, hi, ta, ml or mixed
    engine: str  # whisper | indicconformer
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    words: list[dict[str, Any]] | None = None
    chunk_id: str | None = None


@dataclass
class GuardReport:
    dropped_repetition: int = 0
    dropped_no_speech: int = 0
    dropped_empty: int = 0
    script_mismatches: list[dict[str, Any]] = field(default_factory=list)


# Scripts ------------------------------------------------------------------------------------------------

def char_script(ch: str) -> str | None:
    code = ord(ch)
    if 0x0900 <= code <= 0x097F or 0xA8E0 <= code <= 0xA8FF:
        return "Deva"
    if 0x0B80 <= code <= 0x0BFF:
        return "Taml"
    if 0x0D00 <= code <= 0x0D7F:
        return "Mlym"
    if ch.isalpha() and (code < 0x0250 or 0x1E00 <= code <= 0x1EFF):
        return "Latn"
    return None


def script_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ch in unicodedata.normalize("NFC", text):
        script = char_script(ch)
        if script:
            counts[script] = counts.get(script, 0) + 1
    return counts


def detect_script(text: str) -> str | None:
    """``Latn``, ``Deva``, ``Taml``, ``Mlym``, ``mixed`` (a second script with 20% or more of the letters), or None
    when the text has no letters of these scripts."""
    counts = script_counts(text)
    total = sum(counts.values())
    if not total:
        return None
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    if len(ranked) > 1 and ranked[1][1] / total >= MIXED_SCRIPT_SHARE:
        return "mixed"
    return ranked[0][0]


def dominant_script(text: str) -> str | None:
    counts = script_counts(text)
    return max(counts, key=lambda k: counts[k]) if counts else None


def script_matches(language: str, text: str) -> bool:
    """Does the text's script fit the language? Text without letters (numbers only) cannot be checked: True."""
    dominant = dominant_script(text)
    if dominant is None:
        return True
    if language == "mixed":
        return dominant in ("Latn", *INDIC_SCRIPTS)
    return dominant == EXPECTED_SCRIPT.get(language)


def segment_script(language: str, text: str) -> str:
    """The ``script`` field of a segment."""
    if language == "mixed":
        return detect_script(text) or "mixed"
    detected = detect_script(text)
    if detected is None or script_matches(language, text):
        return EXPECTED_SCRIPT[language]
    return detected


# Hallucination ------------------------------------------------------------------------------------------

def has_repetition(text: str, min_repeats: int = 4, max_n: int = 8) -> bool:
    """True if some n-gram of words (n = 1 .. max_n) occurs ``min_repeats`` or more times in a row."""
    words = [w.strip(".,!?;:।॥\"'()[]-").lower() for w in text.split()]
    words = [w for w in words if w]
    for n in range(1, max_n + 1):
        if len(words) < n * min_repeats:
            break
        for i in range(0, len(words) - n * min_repeats + 1):
            gram = words[i:i + n]
            repeats = 1
            j = i + n
            while words[j:j + n] == gram:
                repeats += 1
                j += n
                if repeats >= min_repeats:
                    return True
    return False


def is_no_speech(segment: RawSegment, params: GuardParams = GuardParams()) -> bool:
    if segment.engine != "whisper" or segment.no_speech_prob is None or segment.avg_logprob is None:
        return False
    return segment.no_speech_prob > params.no_speech_prob_max and segment.avg_logprob < params.avg_logprob_min


def whisper_confidence(avg_logprob: float | None) -> float | None:
    if avg_logprob is None:
        return None
    return round(min(1.0, max(0.0, math.exp(avg_logprob))), 4)


# Assembly -----------------------------------------------------------------------------------------------

def segment_id(index: int) -> str:
    return f"s_{index + 1:05d}"


def apply_guards(raw: Iterable[RawSegment], params: GuardParams = GuardParams()) -> tuple[list[dict[str, Any]], GuardReport]:
    """The ``asr_segments`` items (in time order, with IDs, never overlapping) and what the guards did."""
    report = GuardReport()
    kept: list[tuple[RawSegment, str]] = []
    for seg in sorted(raw, key=lambda s: (s.start, s.end)):
        text = " ".join(seg.text.split())
        if not text:
            report.dropped_empty += 1
            continue
        if has_repetition(text, params.repeat_ngram_max):
            report.dropped_repetition += 1
            continue
        if is_no_speech(seg, params):
            report.dropped_no_speech += 1
            continue
        kept.append((seg, text))
    out: list[dict[str, Any]] = []
    previous_end = 0.0
    for seg, text in kept:
        start = round(max(seg.start, previous_end), 3)
        end = round(max(seg.end, start), 3)
        confidence = whisper_confidence(seg.avg_logprob) if seg.engine == "whisper" else None
        if not script_matches(seg.language, text):
            confidence = params.mismatch_confidence
            report.script_mismatches.append({"segment_id": segment_id(len(out)), "language": seg.language,
                                             "script": detect_script(text), "start": start})
        item: dict[str, Any] = {
            "segment_id": segment_id(len(out)), "start": start, "end": end, "language": seg.language,
            "script": segment_script(seg.language, text), "text": text, "engine": seg.engine, "confidence": confidence,
        }
        if seg.words is not None:
            item["words"] = [
                {"w": w["w"], "start": round(max(float(w["start"]), 0.0), 3), "end": round(max(float(w["end"]), 0.0), 3)}
                for w in seg.words if str(w.get("w", "")).strip()
            ]
        out.append(item)
        previous_end = end
    return out, report


def correction_warnings(language: str, text: str) -> list[str]:
    """The warnings of a transcript correction (WF-03 section 6): only ``script_mismatch``."""
    return [] if script_matches(language, text) else ["script_mismatch"]
