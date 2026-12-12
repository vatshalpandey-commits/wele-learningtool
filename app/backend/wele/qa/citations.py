"""Citation validation (M9, WF-04 section 7).

Per sentence (also run on each streamed sentence, I19):

* cited keys that are not in the evidence are removed;
* range questions: citations outside [t1, t2] are removed;
* a sentence left without a valid citation is dropped;
* a time mentioned in the text must fall inside a cited span (± 15 s) or appear in the cited evidence; otherwise it
  is replaced by the start of the first cited span.

Per answer (after generation ends):

* point questions need a citation within t ± 15 s (AC-6); visual questions need a visual or OCR citation (AC-7).
  A failure regenerates once with a reminder; a second point failure sets ``low_confidence``, a second visual
  failure answers "The frame at ... isn't available" and offers the nearest frame;
* when every sentence was dropped the answer is ``insufficient_evidence``, suggesting the top 3 evidence items.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import regex as re

from wele.qa.evidence import Evidence
from wele.qa.intent import Intent, hms

CLOCK = re.compile(r"(?<![\d:])(\d{1,2}:[0-5]\d(?::[0-5]\d)?)(?![\d:])")
INLINE_KEYS = re.compile(r"\s*[\[(](?:E\d+(?:\s*[,;]\s*)?)+[\])]")


def clock_seconds(text: str) -> float:
    parts = [int(p) for p in text.split(":")]
    return float(parts[0] * 3600 + parts[1] * 60 + parts[2]) if len(parts) == 3 else float(parts[0] * 60 + parts[1])


def strip_inline_keys(text: str) -> str:
    """"Gradients flow back [E2, E3]." -> "Gradients flow back." (citations are carried as structured data)."""
    return re.sub(r"\s+([.,;:!?।])", r"\1", INLINE_KEYS.sub("", text)).strip()


@dataclass
class CheckedSentence:
    text: str
    keys: list[str]
    removed: list[str] = field(default_factory=list)
    times_replaced: int = 0
    form: str = "text"  # ADR-0020: text, item (a bullet) or step (a numbered step)


FORMS = ("text", "item", "step")

# What a question asks for, read from its English (the pivot of a hi/ta/ml question) or its own words.
_ASKS_STEPS = re.compile(r"step[- ]by[- ]step|\bsteps?\b|\bhow (do|does|can|should|to)\b|\bprocedure\b|\bwalk me through\b", re.I)
_ASKS_LIST = re.compile(r"\bsummar|\bkey (ideas|points|concepts|takeaways)\b|\bmain (ideas|points|topics)\b|\blist\b|\bwhat topics\b|\boverview\b", re.I)


def shape_by_question(questions: Sequence[str | None], sentences: Sequence[CheckedSentence]) -> None:
    """ADR-0020 on the real model: the 9B model rarely marks lists or steps itself (none in 22 answers on the user's
    lectures). When it marked none, and the question asks for steps or a list, every sentence after the first becomes a
    step or an item; the first stays as the lead-in. Only the layout changes: no text and no citation does. Answers of two
    sentences or fewer stay prose."""
    if len(sentences) < 3 or any(s.form != "text" for s in sentences):
        return
    text = " ".join(q for q in questions if q)
    form = "step" if _ASKS_STEPS.search(text) else "item" if _ASKS_LIST.search(text) else None
    if form is None:
        return
    for s in sentences[1:]:
        s.form = form


@dataclass
class Validator:
    evidence: dict[str, Evidence]
    intent: Intent
    window_s: float = 15.0

    @classmethod
    def of(cls, items: Sequence[Evidence], intent: Intent, window_s: float = 15.0) -> Validator:
        return cls({e.key: e for e in items}, intent, window_s)

    def _in_range(self, item: Evidence) -> bool:
        t1, t2 = self.intent.t1, self.intent.t2
        if self.intent.kind != "range" or t1 is None or t2 is None:
            return True
        return item.start <= t2 and item.end >= t1  # overlaps [t1, t2]

    def sentence(self, raw: dict[str, Any]) -> CheckedSentence | None:
        """The sentence with its valid citations, or None when it has to be dropped."""
        text = strip_inline_keys(str(raw.get("text") or ""))
        keys: list[str] = []
        removed: list[str] = []
        for key in raw.get("citations") or []:
            key = str(key).strip()
            item = self.evidence.get(key)
            if item is None or not self._in_range(item):
                removed.append(key)
            elif key not in keys:
                keys.append(key)
        if not text or not keys:
            return None
        form = str(raw.get("form") or "text")
        checked = CheckedSentence(text, keys, removed, form=form if form in FORMS else "text")
        checked.text = self._fix_times(checked)
        return checked

    def _fix_times(self, checked: CheckedSentence) -> str:
        cited = [self.evidence[k] for k in checked.keys]
        quoted = " ".join(f"{e.text} {e.text_en or ''}" for e in cited)

        def fix(match: re.Match[str]) -> str:
            mention = match.group(1)
            seconds = clock_seconds(mention)
            if mention in quoted or any(e.start - self.window_s <= seconds <= e.end + self.window_s for e in cited):
                return mention
            checked.times_replaced += 1
            return hms(cited[0].start)

        return CLOCK.sub(fix, checked.text)

    def failures(self, sentences: Sequence[CheckedSentence]) -> list[str]:
        """Answer-level checks: ``point`` and ``visual``."""
        cited = [self.evidence[k] for s in sentences for k in s.keys]
        out = []
        t = self.intent.t
        if self.intent.kind == "point" and t is not None and sentences:
            if not any(e.start - self.window_s <= t <= e.end + self.window_s for e in cited if e.kind == "record"):
                out.append("point")
        if self.intent.kind == "visual" and sentences and not any(e.is_visual for e in cited):
            out.append("visual")
        return out

    def suggestions(self, model_keys: Sequence[str] | None = None, n: int = 3) -> list[str]:
        """Keys to suggest: the model's suggested evidence when valid, else the top 3 evidence items."""
        keys = [k for k in (model_keys or []) if k in self.evidence][:n]
        if keys:
            return keys
        ranked = sorted(self.evidence.values(), key=lambda e: (not e.primary, int(e.key[1:])))
        return [e.key for e in ranked[:n]]

    def nearest_frame(self) -> Evidence | None:
        frames = [e for e in self.evidence.values() if e.is_visual]
        t = self.intent.t
        if not frames or t is None:
            return frames[0] if frames else None
        return min(frames, key=lambda e: 0.0 if e.start <= t <= e.end else min(abs(e.start - t), abs(e.end - t)))
