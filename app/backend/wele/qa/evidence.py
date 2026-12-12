"""Evidence assembly (WF-04 sections 4 to 6).

Each piece of evidence gets a key (E1, E2, ...) and shows its type, time span, language, original text, English text,
frame ID and, for library questions, the video title. The total stays within the budget (6,000 tokens):

* ranges and summaries over the budget are map-reduced in 5-minute windows (:func:`windows`);
* other plans drop their least useful items (neighbours first, then the lowest-ranked hits); PRIMARY items stay.

Summary questions use the video's chapters as evidence when it has them (I15), cited as chapter spans, and a
question that matches a chapter title also gets that chapter.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import regex as re

from wele.retrieval.search import Hit

SPOKEN_CONTEXT_CHARS = 400
ITEM_OVERHEAD_TOKENS = 16
TYPE_LABEL = {"audio_transcript": "transcript", "visual_description": "slide description", "ocr_text": "on-screen text (OCR)",
              None: "chapter"}


def to_hms(seconds: float) -> str:
    total = int(max(0.0, seconds))
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def estimate_tokens(text: str) -> int:
    """A conservative token estimate: about 4 bytes of UTF-8 per token (Indic letters are 3 bytes each)."""
    return math.ceil(len(text.encode("utf-8")) / 4)


@dataclass
class Evidence:
    key: str
    kind: str  # record | chapter
    video_id: str
    start: float
    end: float
    text: str  # the original text
    text_en: str | None = None
    language: str | None = None
    content_type: str | None = None  # None for chapters
    record_id: str | None = None
    chapter_id: str | None = None
    frame_id: str | None = None
    frame_ref: str | None = None
    visual_kind: str | None = None
    segment_refs: list[str] = field(default_factory=list)
    spoken_context_en: str | None = None
    video_title: str | None = None
    primary: bool = False
    origin: str = "hybrid"
    score: float = 0.0

    @property
    def is_visual(self) -> bool:
        return self.content_type in ("visual_description", "ocr_text")

    def render(self, *, with_title: bool) -> str:
        head = [self.key, TYPE_LABEL.get(self.content_type, "record"), f"{to_hms(self.start)}–{to_hms(self.end)}"]
        if self.language:
            head.append(self.language)
        if self.primary:
            head.append("PRIMARY")
        lines = [" | ".join(head)]
        if with_title and self.video_title:
            lines.append(f"Video: {self.video_title}")
        if self.frame_id:
            lines.append(f"Frame: {self.frame_id}" + (f" ({self.visual_kind})" if self.visual_kind else ""))
        lines.append(f"Original: {self.text}")
        if self.text_en and self.text_en != self.text:
            lines.append(f"English: {self.text_en}")
        if self.spoken_context_en:
            lines.append(f"Spoken context (English): {self.spoken_context_en[:SPOKEN_CONTEXT_CHARS]}")
        return "\n".join(lines)

    def tokens(self, *, with_title: bool = False) -> int:
        return estimate_tokens(self.render(with_title=with_title)) + ITEM_OVERHEAD_TOKENS


def from_hits(hits: Sequence[Hit], titles: dict[str, str] | None = None, *, start_key: int = 1) -> list[Evidence]:
    out = []
    for n, hit in enumerate(hits, start_key):
        p = hit.payload
        out.append(Evidence(
            key=f"E{n}", kind="record", video_id=hit.video_id, start=hit.start, end=hit.end,
            text=str(p.get("content_text") or ""), text_en=(str(p["content_text_en"]) if p.get("content_text_en") else None),
            language=p.get("language"), content_type=p.get("content_type"), record_id=hit.record_id,
            frame_id=p.get("frame_id"), frame_ref=p.get("frame_ref"), visual_kind=p.get("visual_kind"),
            segment_refs=list(p.get("segment_refs") or []), spoken_context_en=p.get("spoken_context_en"),
            video_title=(titles or {}).get(hit.video_id), primary=hit.primary, origin=hit.origin, score=hit.score))
    return out


def chapter_evidence(video_id: str, chapters: dict[str, Any], duration_s: float, *, start_key: int = 1,
                     only: Sequence[str] | None = None, with_summary: bool = True) -> list[Evidence]:
    """The whole-video summary and the chapters (or only the chapters named in ``only``)."""
    out: list[Evidence] = []
    n = start_key
    if with_summary and only is None:
        out.append(Evidence(f"E{n}", "chapter", video_id, 0.0, duration_s, chapters["video_summary"],
                            chapters["video_summary"], "en", origin="chapters"))
        n += 1
    for chapter in chapters["chapters"]:
        if only is not None and chapter["chapter_id"] not in only:
            continue
        text = f"{chapter['title']}. {chapter['summary']}"
        out.append(Evidence(f"E{n}", "chapter", video_id, float(chapter["start"]), float(chapter["end"]), text, text, "en",
                            chapter_id=chapter["chapter_id"], origin="chapters"))
        n += 1
    return out


_WORD = re.compile(r"[\p{L}\p{N}_]{3,}")


def matching_chapters(question_en: str, question: str, chapters: dict[str, Any]) -> list[str]:
    """Chapters whose title the question names (the whole title, or all of its words of 3+ letters)."""
    asked = {w.lower() for w in _WORD.findall(f"{question} {question_en}")}
    found = []
    for chapter in chapters.get("chapters", []):
        title = chapter["title"].strip()
        words = {w.lower() for w in _WORD.findall(title)}
        if title and (title.lower() in f"{question} {question_en}".lower() or (len(words) >= 2 and words <= asked)):
            found.append(chapter["chapter_id"])
    return found


def total_tokens(items: Sequence[Evidence], *, with_title: bool = False) -> int:
    return sum(e.tokens(with_title=with_title) for e in items)


def fit_budget(items: list[Evidence], budget: int, *, with_title: bool = False) -> list[Evidence]:
    """Drop items until the evidence fits: neighbours first, then the lowest-scoring hits. PRIMARY items stay."""
    kept = list(items)
    while total_tokens(kept, with_title=with_title) > budget:
        droppable = [e for e in kept if not e.primary and e.origin != "chapters"]
        if not droppable:
            break
        worst = min(droppable, key=lambda e: (e.origin != "neighbour", e.score, -e.start))
        kept.remove(worst)
    return kept


def windows(items: Sequence[Evidence], window_s: float) -> list[tuple[float, float, list[Evidence]]]:
    """Evidence in consecutive ``window_s`` windows by start time (map-reduce), skipping empty windows."""
    groups: dict[int, list[Evidence]] = {}
    for item in items:
        groups.setdefault(int(item.start // window_s), []).append(item)
    return [(i * window_s, (i + 1) * window_s, groups[i]) for i in sorted(groups)]


def renumber(items: Sequence[Evidence], start: int = 1) -> list[Evidence]:
    for n, item in enumerate(items, start):
        item.key = f"E{n}"
    return list(items)
