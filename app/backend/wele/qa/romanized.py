"""Questions typed in Latin letters (I14, WF-04 section 2 step 6) and answers written in Latin letters.

IndicLID tells the service that a Latin-script question is romanized Hindi, Tamil or Malayalam. One short structured
``qwen3.5:9b`` call (the caller holds the GPU lease) rewrites it in the native script and in English:

* the native script is stored as ``question_normalized`` and drives the original-language search legs;
* the English is the pivot;
* the answer is rendered in the native script (IndicTrans2). When the ``romanized_answers`` setting is ``latin``, the
  same model transliterates the answer back into Latin letters.

Both calls validate what comes back (right script, same number of sentences, digits and times unchanged) and return
``None`` when it does not hold, so the caller can carry on with the question as typed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from wele.asr.guards import script_counts
from wele.qa.language import LANGUAGE_OF_SCRIPT, SCRIPT_OF_LANGUAGE

LANGUAGE_NAME = {"hi": "Hindi", "ta": "Tamil", "ml": "Malayalam"}
MAX_QUESTION_CHARS = 2000

NORMALIZE_SCHEMA = {
    "title": "WeLe romanized question",
    "type": "object", "required": ["native", "english"], "additionalProperties": False,
    "properties": {"native": {"type": "string", "minLength": 1}, "english": {"type": "string", "minLength": 1}},
}

NORMALIZE_INSTRUCTIONS = (
    "The user typed a question about a video in {language} using Latin letters (romanized {language}, as people type on a "
    "phone). Rewrite the question twice: `native` is the same question written in the {language} script ({script}), and "
    "`english` is the same question in plain English. Keep numbers, times such as 12:30, and technical terms or names "
    "(for example gradient descent) exactly as they are; technical terms may stay in Latin letters inside `native`. "
    "Do not answer the question and do not add anything."
)

TRANSLITERATE_INSTRUCTIONS = (
    "Rewrite each {language} sentence in Latin letters (romanized {language}, the way people type it on a phone). Keep "
    "the number of sentences and their order. Keep numbers, times such as 12:30 and any text that is already in Latin "
    "letters exactly as it is. Do not translate and do not add anything."
)


def transliterate_schema(count: int) -> dict[str, Any]:
    return {"title": "WeLe romanized answer", "type": "object", "required": ["sentences"], "additionalProperties": False,
            "properties": {"sentences": {"type": "array", "minItems": count, "maxItems": count,
                                         "items": {"type": "string", "minLength": 1}}}}


def normalize_body(model: str, text: str, language: str, keep_alive: str | int) -> dict[str, Any]:
    return {"model": model, "think": False, "keep_alive": keep_alive, "format": NORMALIZE_SCHEMA,
            "options": {"temperature": 0.0, "num_ctx": 2048, "num_predict": 512},
            "messages": [{"role": "system", "content": NORMALIZE_INSTRUCTIONS.format(
                language=LANGUAGE_NAME[language], script={"hi": "Devanagari", "ta": "Tamil", "ml": "Malayalam"}[language])},
                         {"role": "user", "content": text[:MAX_QUESTION_CHARS]}]}


def transliterate_body(model: str, sentences: Sequence[str], language: str, keep_alive: str | int) -> dict[str, Any]:
    return {"model": model, "think": False, "keep_alive": keep_alive, "format": transliterate_schema(len(sentences)),
            "options": {"temperature": 0.0, "num_ctx": 4096, "num_predict": 2048},
            "messages": [{"role": "system", "content": TRANSLITERATE_INSTRUCTIONS.format(language=LANGUAGE_NAME[language])},
                         {"role": "user", "content": json.dumps({"sentences": list(sentences)}, ensure_ascii=False)}]}


def _json(content: str) -> dict[str, Any] | None:
    try:
        value = json.loads(content)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _numbers(text: str) -> list[str]:
    return re.findall(r"\d+(?::\d+)*", text)


def _dominant_script(text: str) -> str | None:
    counts = script_counts(text)
    return max(counts, key=lambda s: counts[s]) if counts else None


def parse_normalized(content: str, language: str, typed: str) -> tuple[str, str] | None:
    """(native, english) when the reply is usable: the native text is mostly in the language's script, the English in
    Latin letters, and no number of the typed question was lost. Otherwise None."""
    value = _json(content)
    if not value or not isinstance(value.get("native"), str) or not isinstance(value.get("english"), str):
        return None
    native, english = " ".join(value["native"].split()), " ".join(value["english"].split())
    if not native or not english:
        return None
    if _dominant_script(native) != next(s for s, lang in LANGUAGE_OF_SCRIPT.items() if lang == language):
        return None
    if _dominant_script(english) not in (None, "Latn"):
        return None
    wanted = _numbers(typed)
    if any(n not in _numbers(native) and n not in _numbers(english) for n in wanted):
        return None
    return native, english


def parse_transliterated(content: str, originals: Sequence[str]) -> list[str | None] | None:
    """The sentences in Latin letters. None when the reply is not a list with one entry per sentence; a sentence that is
    empty, not in Latin letters, or lost a number of the original is None in the list (the caller keeps its original)."""
    value = _json(content)
    sentences = value.get("sentences") if value else None
    if not isinstance(sentences, list) or len(sentences) != len(originals):
        return None
    out: list[str | None] = []
    for text, original in zip(sentences, originals):
        ok = (isinstance(text, str) and bool(text.strip()) and _dominant_script(text) in (None, "Latn")
              and all(n in _numbers(text) for n in _numbers(original)))
        out.append(" ".join(text.split()) if ok and isinstance(text, str) else None)
    return out


__all__ = ["normalize_body", "transliterate_body", "parse_normalized", "parse_transliterated", "SCRIPT_OF_LANGUAGE"]
