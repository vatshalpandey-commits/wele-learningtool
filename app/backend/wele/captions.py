"""Captions in WebVTT and SubRip from a transcript view (I20, PLAYER_WORKSPACE).

* One cue per transcript segment.
* A segment longer than 7 s or 84 characters is split at word boundaries, into as few cues as it takes; the segment's
  time is shared out in proportion to the characters of each cue, so the cues together cover exactly the segment.
  A "word" with no spaces that is itself over 84 characters (rare) is split at a grapheme-cluster boundary: a
  cluster of an Indian script (a consonant with its vowel signs, a conjunct held together by a virama) is never cut.
* A cue shows at most 2 lines, broken at the space nearest the middle (a cue of 42 characters or fewer is one line).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import regex

MAX_CUE_S = 7.0
MAX_CUE_CHARS = 84
LINE_CHARS = MAX_CUE_CHARS // 2
MIN_CUE_S = 0.001

_GRAPHEME = regex.compile(r"\X")


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str  # lines joined with "\n"
    segment_id: str


VIRAMAS = "्்്"  # Devanagari, Tamil, Malayalam: a consonant after a virama joins the cluster (a conjunct)


def clusters(text: str) -> list[str]:
    """Grapheme clusters, with a conjunct (consonant + virama + consonant) kept in one piece whatever the Unicode version."""
    out: list[str] = []
    for cluster in _GRAPHEME.findall(text):
        if out and out[-1][-1] in VIRAMAS:
            out[-1] += cluster
        else:
            out.append(cluster)
    return out


def _length(text: str) -> int:
    return len(clusters(text))


def split_long_word(word: str, limit: int) -> list[str]:
    """Pieces of at most ``limit`` grapheme clusters, cut only between clusters."""
    units = clusters(word)
    return ["".join(units[i:i + limit]) for i in range(0, len(units), limit)]


def _split_text(text: str, start: float, end: float) -> list[tuple[float, float, str]]:
    """Split until every piece is within the length and time limits; the pieces share ``start``..``end``."""
    if _length(text) <= MAX_CUE_CHARS and end - start <= MAX_CUE_S:
        return [(start, end, text)]
    words = text.split(" ")
    if len(words) == 1:
        if _length(text) <= MAX_CUE_CHARS:
            return [(start, end, text)]  # one short word: it cannot be split (only its time is long)
        pieces = split_long_word(text, math.ceil(_length(text) / math.ceil(_length(text) / MAX_CUE_CHARS)))
        left_text, right_text, glue = pieces[0], "".join(pieces[1:]), ""
    else:
        # the split between words that is closest to the middle, by characters
        total = _length(text)
        best, running = 1, 0
        gap: float = total
        for i in range(1, len(words)):
            running += _length(words[i - 1]) + (1 if i > 1 else 0)
            if abs(running - total / 2) < gap:
                gap, best = abs(running - total / 2), i
        left_text, right_text, glue = " ".join(words[:best]), " ".join(words[best:]), " "
    left_n, right_n = _length(left_text), _length(right_text)
    middle = start + (end - start) * left_n / max(1, left_n + right_n + len(glue))
    return _split_text(left_text, start, middle) + _split_text(right_text, middle, end)


def break_lines(text: str) -> str:
    """At most two lines, broken at the space closest to the middle."""
    if _length(text) <= LINE_CHARS or " " not in text:
        return text
    total = _length(text)
    best, offset = -1, 0
    gap: float = total
    for word in text.split(" ")[:-1]:
        offset += _length(word)
        if abs(offset - total / 2) < gap:
            gap, best = abs(offset - total / 2), offset
        offset += 1
    if best < 0:
        return text
    clusters = _GRAPHEME.findall(text)
    return "".join(clusters[:best]).rstrip() + "\n" + "".join(clusters[best:]).lstrip()


def build_cues(segments: list[dict[str, Any]]) -> list[Cue]:
    cues: list[Cue] = []
    for segment in segments:
        text = re.sub(r"\s+", " ", str(segment["text"])).strip()
        if not text:
            continue
        start = float(segment["start"])
        end = max(float(segment["end"]), start + MIN_CUE_S)
        for a, b, piece in _split_text(text, start, end):
            cues.append(Cue(a, b, break_lines(piece), str(segment["segment_id"])))
    return cues


def _stamp(seconds: float, sep: str) -> str:
    millis = int(round(max(0.0, seconds) * 1000))
    return f"{millis // 3600000:02d}:{millis // 60000 % 60:02d}:{millis // 1000 % 60:02d}{sep}{millis % 1000:03d}"


def webvtt(cues: list[Cue]) -> str:
    out = ["WEBVTT", ""]
    for cue in cues:
        text = cue.text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        out += [f"{_stamp(cue.start, '.')} --> {_stamp(cue.end, '.')}", text, ""]
    return "\n".join(out)


def srt(cues: list[Cue]) -> str:
    out: list[str] = []
    for i, cue in enumerate(cues, 1):
        out += [str(i), f"{_stamp(cue.start, ',')} --> {_stamp(cue.end, ',')}", cue.text, ""]
    return "\n".join(out)
