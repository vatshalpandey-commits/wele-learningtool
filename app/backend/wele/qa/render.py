"""Answer rendering (M8, WF-04 sections 8 and 9).

* English questions get the answer as written.
* ``hi``, ``ta`` and ``ml`` questions get it translated sentence by sentence with IndicTrans2 (en -> X) on the CPU.
  Citation keys never go to the translator: the text is translated alone (inline keys are stripped) and each
  sentence keeps its own citation list. Numbers and times are protected by the translation module (WF-05 section 4).
  ``text_en`` keeps the English of every sentence.
* A failed translation shows the English answer, marked ``translated = false`` with ``language = en`` (the note).

Citation chips resolve to the record (or chapter), its video, its span in seconds and HH:MM:SS, the frame and its
thumbnail URL for visual records, and ``segment_refs`` for transcript records.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Protocol

from wele.qa.citations import CheckedSentence, strip_inline_keys
from wele.qa.evidence import Evidence, to_hms
from wele.qa.language import SCRIPT_OF_LANGUAGE

log = logging.getLogger("wele.qa")


class SentenceTranslator(Protocol):
    def __call__(self, sentences: Sequence[str], src: str, tgt: str) -> list[str | None]: ...


def citation(item: Evidence, *, library: bool) -> dict[str, Any]:
    visual = item.is_visual and item.frame_id
    return {
        "key": item.key, "kind": item.kind, "video_id": item.video_id,
        "video_title": item.video_title if library else None,
        "record_id": item.record_id, "chapter_id": item.chapter_id, "content_type": item.content_type,
        "start": round(float(item.start), 3), "end": round(float(item.end), 3),
        "start_hms": to_hms(item.start), "end_hms": to_hms(item.end),
        "frame_id": item.frame_id if visual else None,
        "thumb_url": f"/media/frames/{item.video_id}/{item.frame_id}/thumb" if visual else None,
        "segment_refs": list(item.segment_refs) if item.content_type == "audio_transcript" else [],
    }


def translate_texts(translate: SentenceTranslator | None, texts: Sequence[str], language: str) -> list[str] | None:
    """The texts in ``language``, or None when any of them failed (the caller falls back to English)."""
    if language == "en" or not texts:
        return list(texts)
    if translate is None:
        return None
    try:
        out = translate([strip_inline_keys(t) for t in texts], "en", language)
    except Exception:
        log.exception("Translating the answer to %s failed", language)
        return None
    if len(out) != len(texts) or any(not t for t in out):
        return None
    return [str(t) for t in out]


def answer_sentence(text: str, text_en: str, keys: Sequence[str], evidence: dict[str, Evidence], *, library: bool,
                    form: str = "text") -> dict[str, Any]:
    return {"text": text, "text_en": text_en, "citations": [citation(evidence[k], library=library) for k in keys], "form": form}


def build_answer(sentences: Sequence[CheckedSentence], evidence: dict[str, Evidence], language: str, *,
                 translate: SentenceTranslator | None, library: bool, insufficient: bool = False, low_confidence: bool = False,
                 suggestions: Sequence[str] = (), translated_texts: Sequence[str] | None = None) -> dict[str, Any]:
    """The ``Answer`` of api.schema.json. ``translated_texts`` reuses translations made while streaming."""
    english = [s.text for s in sentences]
    texts: list[str] | None = list(translated_texts) if translated_texts is not None else translate_texts(translate, english, language)
    shown = language
    if texts is None:  # the English answer, with the note
        texts, shown = english, "en"
    return {
        "language": shown, "script": SCRIPT_OF_LANGUAGE[shown], "translated": shown != "en",
        "sentences": [answer_sentence(t, s.text, s.keys, evidence, library=library, form=s.form) for t, s in zip(texts, sentences)],
        "insufficient_evidence": insufficient or not sentences, "low_confidence": low_confidence,
        "suggestions": [citation(evidence[k], library=library) for k in suggestions if k in evidence],
    }
