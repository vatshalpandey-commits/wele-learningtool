"""Context-aware chunking of the transcript (WF-01 section 6), as pure functions.

A chunk is a run of consecutive segments of the effective transcript. Between two segments there is a candidate
break; its rank says how good a place it is to end a chunk:

1. a slide change: a kept frame's ``span_start`` within +-5 s of the break;
2. a sentence end: Whisper punctuation, or a pause of >= 0.6 s for unpunctuated IndicConformer output;
3. a language switch between two non-mixed segments;
4. anything else.

A pause of more than 20 s always breaks. From each chunk start, the ends whose chunk lasts at least 8 s and stays
within 60 s and 1,200 characters are allowed. Ends between 0.5x and 1.5x the 30 s target are preferred; among
those the best rank wins, then the one nearest the target. A chunk shorter than 8 s at the very end merges into
the one before (unless a pause of more than 20 s separates them). A segment is never split, so one segment longer
than the limits is a chunk on its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from wele.asr.guards import script_counts
from wele.multilingual.translation import LANGUAGE_OF_SCRIPT, LANGUAGES

SENTENCE_END = (".", "?", "!", "।", "॥", "…", "؟")
RANK_SLIDE, RANK_SENTENCE, RANK_LANGUAGE, RANK_NONE = 1, 2, 3, 4


@dataclass(frozen=True)
class ChunkPolicy:
    target_s: float = 30.0
    min_s: float = 8.0
    max_s: float = 60.0
    max_chars: int = 1200
    slide_window_s: float = 5.0
    pause_break_s: float = 0.6
    max_silence_s: float = 20.0
    language_share_min: float = 0.80

    @classmethod
    def from_settings(cls, settings: Any) -> ChunkPolicy:
        return cls(settings.chunk_target_s, settings.chunk_min_s, settings.chunk_max_s, settings.chunk_max_chars,
                   settings.chunk_slide_break_window_s, settings.chunk_pause_break_s, settings.chunk_max_silence_s,
                   settings.chunk_language_share_min)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _sentence_end(segment: dict[str, Any], gap: float, policy: ChunkPolicy) -> bool:
    text = str(segment["text"]).rstrip().rstrip("\"')]}»”’")
    if text.endswith(SENTENCE_END):
        return True
    return segment.get("engine") != "whisper" and gap >= policy.pause_break_s


def break_rank(left: dict[str, Any], right: dict[str, Any], slide_starts: Sequence[float], policy: ChunkPolicy) -> int:
    at = (float(left["end"]) + float(right["start"])) / 2
    if any(abs(s - at) <= policy.slide_window_s for s in slide_starts):
        return RANK_SLIDE
    gap = float(right["start"]) - float(left["end"])
    if _sentence_end(left, gap, policy):
        return RANK_SENTENCE
    if left["language"] != right["language"] and "mixed" not in (left["language"], right["language"]):
        return RANK_LANGUAGE
    return RANK_NONE


def _chars(segments: Sequence[dict[str, Any]], a: int, b: int) -> int:
    return sum(len(str(s["text"])) for s in segments[a:b + 1]) + (b - a)


def chunk_segments(segments: Sequence[dict[str, Any]], slide_starts: Sequence[float], policy: ChunkPolicy) -> list[list[int]]:
    """Segment indexes per chunk, in order. ``segments`` must be sorted by start."""
    n = len(segments)
    if n == 0:
        return []
    slides = sorted(float(s) for s in slide_starts if s > 0)
    ranks = [break_rank(segments[i], segments[i + 1], slides, policy) for i in range(n - 1)]
    # How far each break is from the nearest slide change: among slide breaks, the nearest one wins.
    near = [min((abs(s - (float(segments[i]["end"]) + float(segments[i + 1]["start"])) / 2) for s in slides), default=0.0)
            for i in range(n - 1)]
    hard = [float(segments[i + 1]["start"]) - float(segments[i]["end"]) > policy.max_silence_s for i in range(n - 1)]
    chunks: list[list[int]] = []
    a = 0
    while a < n:
        start = float(segments[a]["start"])
        last = a  # the furthest end within the limits, never across a silence of more than 20 s
        while last + 1 < n and not hard[last]:
            nxt = last + 1
            if float(segments[nxt]["end"]) - start > policy.max_s or _chars(segments, a, nxt) > policy.max_chars:
                break
            last = nxt
        end = _choose(segments, ranks, near, hard, a, last, start, policy)
        chunks.append(list(range(a, end + 1)))
        a = end + 1
    # The tail: a last chunk shorter than the minimum merges into the previous one.
    if len(chunks) >= 2:
        tail, prev = chunks[-1], chunks[-2]
        duration = float(segments[tail[-1]]["end"]) - float(segments[tail[0]]["start"])
        if duration < policy.min_s and not hard[prev[-1]]:
            chunks[-2] = prev + tail
            chunks.pop()
    return chunks


def _choose(segments: Sequence[dict[str, Any]], ranks: Sequence[int], near: Sequence[float], hard: Sequence[bool], a: int,
            last: int, start: float, policy: ChunkPolicy) -> int:
    """The end segment of the chunk that starts at ``a`` (never beyond ``last``). Ending at the end of the video or
    before a long silence ranks like a sentence end; other ends rank by their break."""
    n = len(segments)

    def duration(j: int) -> float:
        return float(segments[j]["end"]) - start

    def rank(j: int) -> int:
        return RANK_SENTENCE if j == n - 1 or hard[j] else ranks[j]

    def slide_distance(j: int) -> float:
        return near[j] if j < n - 1 and rank(j) == RANK_SLIDE else 0.0

    candidates = [j for j in range(a, last + 1) if duration(j) >= policy.min_s]
    if not candidates:
        return last
    preferred = [j for j in candidates if policy.target_s * 0.5 <= duration(j) <= policy.target_s * 1.5]
    return min(preferred or candidates, key=lambda j: (rank(j), slide_distance(j), abs(duration(j) - policy.target_s), j))


# Languages ----------------------------------------------------------------------------------------------------

def text_language_shares(text: str) -> dict[str, float]:
    """Shares of ``en``/``hi``/``ta``/``ml`` by the letters of each script (Latin counts as ``en``)."""
    counts = {LANGUAGE_OF_SCRIPT[s]: c for s, c in script_counts(text).items() if s in LANGUAGE_OF_SCRIPT}
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()} if total else {}


def language_of(shares: dict[str, float], fallback: str, share_min: float) -> tuple[str, list[str]]:
    """``(language, languages)``: the dominant language at or above ``share_min``, else ``mixed`` with every language
    present, dominant first."""
    present = sorted((k for k, v in shares.items() if v > 0 and k in LANGUAGES), key=lambda k: (-shares[k], LANGUAGES.index(k)))
    if not present:
        lang = fallback if fallback in LANGUAGES else "en"
        return lang, [lang]
    if shares[present[0]] >= share_min or len(present) == 1:
        return present[0], [present[0]]
    return "mixed", present[:4]


def chunk_language_shares(segments: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Duration-weighted shares over the member segments; a ``mixed`` segment is split by the scripts of its text."""
    weights: dict[str, float] = {}
    for segment in segments:
        duration = max(0.001, float(segment["end"]) - float(segment["start"]))
        if segment["language"] == "mixed":
            for lang, share in (text_language_shares(str(segment["text"])) or {"en": 1.0}).items():
                weights[lang] = weights.get(lang, 0.0) + duration * share
        else:
            weights[segment["language"]] = weights.get(segment["language"], 0.0) + duration
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items()} if total else {}


def cap_text(text: str, limit: int) -> str:
    """At most ``limit`` characters, cut at a word boundary when one is near."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    return (cut[:space] if space >= limit * 0.8 else cut).rstrip()
