"""Text normalization for scoring (WF-07 section 3).

Unicode NFC, letters lowercased, punctuation removed, digits unified (Devanagari, Tamil and Malayalam digits become
ASCII digits). Zero-width joiners are kept: in Malayalam they decide which letter is written.

Code-mixed clips also get a **script-insensitive** score, in which an English word counts as correct in either
script. A word in an Indic script is reduced to a coarse consonant skeleton (``skeleton``), as is a Latin word, and
two words of different scripts match when their skeletons are within one third edit distance of each other. This is
a deliberate approximation, because there is no exact transliteration of English into Indic scripts.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence

_ZERO_WIDTH_KEEP = {"‌", "‍"}


def _digits(text: str) -> str:
    return "".join(str(unicodedata.decimal(ch)) if unicodedata.category(ch) == "Nd" else ch for ch in text)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = _digits(text).lower()
    kept = []
    for ch in text:
        category = unicodedata.category(ch)
        if ch in _ZERO_WIDTH_KEEP:
            kept.append(ch)
        elif category.startswith(("P", "S")) or (category.startswith("C") and not ch.isspace()):
            kept.append(" ")
        else:
            kept.append(ch)
    return re.sub(r"\s+", " ", "".join(kept)).strip()


def words(text: str) -> list[str]:
    return normalize(text).split()


def characters(text: str) -> list[str]:
    """Characters for CER. Spaces are ignored: word breaks in Indic text are a matter of style, not of recognition."""
    return [ch for ch in normalize(text) if not ch.isspace()]


# Script-insensitive matching ------------------------------------------------------------------------------

_DEVA = {  # Devanagari consonants -> coarse class
    **dict.fromkeys("कखगघ", "K"), **dict.fromkeys("चछजझ", "C"), **dict.fromkeys("टठडढतथदध", "T"),
    **dict.fromkeys("पफबभव", "P"), **dict.fromkeys("णनम", "N"), **dict.fromkeys("रलळ", "R"),
    **dict.fromkeys("शषस", "S"), "ञ": "N", "ङ": "N", "ं": "N", "ँ": "N",
}
_TAMIL = {**dict.fromkeys("கஃ", "K"), **dict.fromkeys("சஜ", "C"), **dict.fromkeys("டத", "T"), **dict.fromkeys("பவ", "P"),
          **dict.fromkeys("ணநனமஙஞ", "N"), **dict.fromkeys("ரறலளழ", "R"), **dict.fromkeys("ஷஸஶ", "S")}
_DIGRAPHS = (("ch", "C"), ("sh", "S"), ("th", "T"), ("dh", "T"), ("ph", "P"), ("kh", "K"), ("gh", "K"), ("bh", "P"),
             ("ck", "K"))
_LATIN = {**dict.fromkeys("kgqcx", "K"), **dict.fromkeys("jz", "C"), **dict.fromkeys("td", "T"),
          **dict.fromkeys("pbfvw", "P"), **dict.fromkeys("nm", "N"), **dict.fromkeys("rl", "R"), "s": "S"}


def _script(ch: str) -> str:
    code = ord(ch)
    if 0x0900 <= code <= 0x097F:
        return "deva"
    if 0x0B80 <= code <= 0x0BFF:
        return "taml"
    if 0x0D00 <= code <= 0x0D7F:
        return "mlym"
    return "latn" if ch.isalpha() else "other"


def word_script(word: str) -> str:
    counts: dict[str, int] = {}
    for ch in word:
        s = _script(ch)
        if s != "other":
            counts[s] = counts.get(s, 0) + 1
    return max(counts, key=lambda k: counts[k]) if counts else "other"


def skeleton(word: str) -> str:
    """A coarse consonant skeleton of ``word`` (vowels, h and y dropped, repeated classes merged)."""
    out: list[str] = []
    script = word_script(word)
    if script == "latn":
        i = 0
        while i < len(word):
            pair = word[i:i + 2]
            klass = next((c for d, c in _DIGRAPHS if pair == d), None)
            if klass:
                i += 2
            else:
                klass = _LATIN.get(word[i])
                i += 1
            if klass and (not out or out[-1] != klass):
                out.append(klass)
    else:
        for ch in word:
            if script == "mlym" and 0x0D00 <= ord(ch) <= 0x0D7F:
                ch = chr(ord(ch) - 0x0400)  # Malayalam and Devanagari share their layout
            klass = (_TAMIL if script == "taml" else _DEVA).get(ch)
            if klass and (not out or out[-1] != klass):
                out.append(klass)
    return "".join(out)


def edit_distance(a: Sequence[object], b: Sequence[object], same: Callable[[object, object], bool] | None = None) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            equal = (x == y) if same is None else same(x, y)
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (0 if equal else 1)))
        previous = current
    return previous[-1]


def cross_script_equal(a: object, b: object) -> bool:
    """Equal words, or the same English word written in two different scripts."""
    if a == b:
        return True
    x, y = str(a), str(b)
    sx, sy = word_script(x), word_script(y)
    if sx == sy or "latn" not in (sx, sy) or "other" in (sx, sy):
        return False
    kx, ky = skeleton(x), skeleton(y)
    if min(len(kx), len(ky)) < 2:
        return False
    return edit_distance(kx, ky) <= max(len(kx), len(ky)) / 3
