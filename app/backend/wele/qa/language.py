"""Question language (M8, WF-04 section 2, steps 1-5).

1. Native digits (०-९, ௦-௯, ൦-൯) become ASCII for parsing; the original text is kept for display.
2. The script decides: Devanagari -> ``hi``, Tamil -> ``ta``, Malayalam -> ``ml``. Latin script goes to the query
   language identifier (IndicLID), which tells ``en`` from romanized ``hi``/``ta``/``ml``.
3. The UI language pin overrides detection; the answer language is the pin, else the question language.
4. A native-script ``hi``/``ta``/``ml`` question is translated to the English pivot on the CPU (the caller does it,
   with the translation module); English questions are used as typed.

A romanized question (I14, :mod:`wele.qa.romanized`) is rewritten in its native script and in English by qwen3.5:9b;
if that fails, or IndicLID is not downloaded, it is used as typed: the text itself is the pivot and the answer is rendered
in the detected language.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from wele.asr.guards import script_counts

LANGUAGE_OF_SCRIPT = {"Deva": "hi", "Taml": "ta", "Mlym": "ml"}
SCRIPT_OF_LANGUAGE = {"en": "Latn", "hi": "Deva", "ta": "Taml", "ml": "Mlym"}
# A second script with at least this share of the letters makes the question "mixed" (same rule as segments).
MIXED_SHARE = 0.2

_DIGIT_BASES = (0x0966, 0x0BE6, 0x0D66)  # Devanagari, Tamil, Malayalam zero
DIGITS = str.maketrans({chr(base + i): str(i) for base in _DIGIT_BASES for i in range(10)})


def ascii_digits(text: str) -> str:
    """``१५:३०`` -> ``15:30``. Everything else is unchanged."""
    return text.translate(DIGITS)


class QueryLid(Protocol):
    """Language of a Latin-script question: ``en``, or romanized ``hi``/``ta``/``ml``."""

    def detect(self, text: str) -> str: ...


class EnglishOnlyLid:
    """The stand-in while IndicLID is not downloaded: Latin is English."""

    def detect(self, text: str) -> str:
        return "en"


@dataclass(frozen=True)
class QuestionLanguage:
    text: str  # as asked, for display
    parse_text: str  # ASCII digits, for the intent rules
    script: str | None  # Latn, Deva, Taml, Mlym, mixed (None: no letters at all)
    detected: str  # the language the text is written in
    language: str  # question_language: the pin, else detected
    answer_language: str
    romanized: bool  # Latin-script hi/ta/ml (I14)

    @property
    def needs_pivot(self) -> bool:
        """A native-script Indic question is translated to English; English and romanized text are used as typed."""
        return self.detected != "en" and not self.romanized


def detect(text: str, *, pin: str | None = None, lid: QueryLid | None = None) -> QuestionLanguage:
    parse_text = ascii_digits(text)
    counts = script_counts(parse_text)
    total = sum(counts.values())
    script: str | None = None
    detected = "en"
    romanized = False
    if total:
        indic = {s: n for s, n in counts.items() if s in LANGUAGE_OF_SCRIPT}
        ranked = sorted(counts.items(), key=lambda kv: -kv[1])
        script = "mixed" if len(ranked) > 1 and ranked[1][1] / total >= MIXED_SHARE else ranked[0][0]
        if indic:  # any Indic letters decide the language: English terms inside a Hindi question are common
            detected = LANGUAGE_OF_SCRIPT[max(indic, key=lambda s: indic[s])]
        else:
            detected = (lid or EnglishOnlyLid()).detect(parse_text)
            if detected not in SCRIPT_OF_LANGUAGE:
                detected = "en"
            romanized = detected != "en"
    language = pin or detected
    return QuestionLanguage(text, parse_text, script, detected, language, pin or detected, romanized)
