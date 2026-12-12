"""Citation validation, the streamed-answer parser, evidence assembly and answer rendering."""

from __future__ import annotations

import json
from collections.abc import Sequence

from wele.contracts.validate import validate
from wele.qa import evidence as ev
from wele.qa.citations import CheckedSentence, Validator, strip_inline_keys
from wele.qa.intent import Intent
from wele.qa.llm import SentenceStream, parse_answer
from wele.qa.render import build_answer

VIDEO = "0f6e2a8c-3d1b-5c47-8e9a-2b7d4f1c6a05"


def item(key: str, start: float, end: float, content_type: str = "audio_transcript", **extra: object) -> ev.Evidence:
    frame = {"frame_id": "kf_00002", "frame_ref": "local-storage/frames/x.png"} if content_type != "audio_transcript" else {}
    defaults: dict[str, object] = {"text": f"text of {key} at 12:30", "text_en": f"english of {key}", "language": "en",
                                   "record_id": "1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed", "segment_refs": ["s_00001", "s_00002"]}
    defaults.update(frame)
    defaults.update(extra)
    return ev.Evidence(key, "record", VIDEO, start, end, content_type=content_type, **defaults)  # type: ignore[arg-type]


EVIDENCE = [item("E1", 890, 920, primary=True), item("E2", 900, 960, "visual_description", primary=True),
            item("E3", 600, 630), item("E4", 1200, 1230)]


def test_unknown_keys_are_removed_and_uncited_sentences_dropped() -> None:
    v = Validator.of(EVIDENCE, Intent("general"))
    s = v.sentence({"text": "Backprop is explained.", "citations": ["E1", "E9", "E1"]})
    assert s is not None and s.keys == ["E1"] and s.removed == ["E9"]
    assert v.sentence({"text": "Made up.", "citations": ["E7"]}) is None
    assert v.sentence({"text": "No citations.", "citations": []}) is None
    assert v.sentence({"text": "  ", "citations": ["E1"]}) is None


def test_range_questions_drop_citations_outside_the_range() -> None:
    v = Validator.of(EVIDENCE, Intent("range", t1=880, t2=1000))
    s = v.sentence({"text": "Both are covered.", "citations": ["E3", "E1", "E4"]})
    assert s is not None and s.keys == ["E1"] and s.removed == ["E3", "E4"]
    assert v.sentence({"text": "Outside.", "citations": ["E3"]}) is None


def test_point_and_visual_answers_are_checked() -> None:
    point = Validator.of(EVIDENCE, Intent("point", t=900))
    far = [CheckedSentence("Far away.", ["E4"])]
    assert point.failures(far) == ["point"]
    assert point.failures([CheckedSentence("Near.", ["E1"])]) == []
    visual = Validator.of(EVIDENCE, Intent("visual", t=905, visual=True))
    assert visual.failures([CheckedSentence("Only speech.", ["E1"])]) == ["visual"]  # a visual answer without a frame
    assert visual.failures([CheckedSentence("The slide.", ["E2"])]) == []
    assert visual.nearest_frame() is not None and visual.nearest_frame().key == "E2"  # type: ignore[union-attr]


def test_invented_times_are_replaced_with_the_cited_span() -> None:
    v = Validator.of(EVIDENCE, Intent("general"))
    s = v.sentence({"text": "At 15:05 and again at 45:00 it is shown.", "citations": ["E1"]})
    assert s is not None and s.text == "At 15:05 and again at 14:50 it is shown." and s.times_replaced == 1
    quoted = v.sentence({"text": "The slide says 12:30.", "citations": ["E1"]})  # the time is in the evidence text
    assert quoted is not None and quoted.text == "The slide says 12:30." and quoted.times_replaced == 0


def test_inline_keys_are_stripped_from_the_text() -> None:
    assert strip_inline_keys("Gradients flow back [E2, E3].") == "Gradients flow back."
    assert strip_inline_keys("Yes (E1) and no [E4]") == "Yes and no"


def test_insufficient_evidence_suggests_the_top_three_items() -> None:
    v = Validator.of(EVIDENCE, Intent("general"))
    assert v.suggestions() == ["E1", "E2", "E3"]
    assert v.suggestions(["E4", "E99"]) == ["E4"]


def test_the_stream_parser_hands_out_each_sentence_once_complete() -> None:
    answer = {"sentences": [{"text": "First {brace} \"quoted\" one.", "citations": ["E1"]},
                            {"text": "Second, with a ] bracket.", "citations": ["E2", "E3"]}],
              "insufficient_evidence": False}
    text = json.dumps(answer, ensure_ascii=False)
    parser = SentenceStream()
    seen: list[tuple[int, dict]] = []
    for i in range(0, len(text), 3):
        for sentence in parser.feed(text[i:i + 3]):
            seen.append((i, sentence))
    assert [s for _, s in seen] == answer["sentences"]
    assert seen[0][0] < seen[1][0] < len(text) - 3  # each came out before the answer was complete
    assert parse_answer(parser.buffer) == answer
    assert parse_answer('{"sentences": [') is None


def fake_translate(sentences: Sequence[str], src: str, tgt: str) -> list[str | None]:
    return [f"[{tgt}] {s} ({len(s)})" for s in sentences]


def test_translation_keeps_each_sentence_with_its_own_citations() -> None:
    evidence = {e.key: e for e in EVIDENCE}
    sentences = [CheckedSentence("Backprop is shown [E1].", ["E1"]), CheckedSentence("The slide lists the steps.", ["E2", "E1"])]
    answer = build_answer(sentences, evidence, "ta", translate=fake_translate, library=False)
    validate("api.schema.json", "Answer", answer)
    assert answer["language"] == "ta" and answer["script"] == "Taml" and answer["translated"]
    first, second = answer["sentences"]
    assert first["text"] == "[ta] Backprop is shown. (18)" and first["text_en"] == "Backprop is shown [E1]."
    assert [c["key"] for c in first["citations"]] == ["E1"]
    assert [c["key"] for c in second["citations"]] == ["E2", "E1"]
    chip = second["citations"][0]
    assert chip["frame_id"] == "kf_00002" and chip["thumb_url"] == f"/media/frames/{VIDEO}/kf_00002/thumb"
    assert chip["start_hms"] == "00:15:00" and chip["segment_refs"] == []
    assert first["citations"][0]["segment_refs"] == ["s_00001", "s_00002"] and first["citations"][0]["frame_id"] is None


def test_a_failed_translation_shows_the_english_answer() -> None:
    evidence = {e.key: e for e in EVIDENCE}
    sentences = [CheckedSentence("One.", ["E1"]), CheckedSentence("Two.", ["E3"])]
    answer = build_answer(sentences, evidence, "hi", translate=lambda s, a, b: ["एक", None], library=False)
    validate("api.schema.json", "Answer", answer)
    assert answer["language"] == "en" and not answer["translated"] and [s["text"] for s in answer["sentences"]] == ["One.", "Two."]
    empty = build_answer([], evidence, "en", translate=None, library=False, suggestions=["E1", "E3"])
    validate("api.schema.json", "Answer", empty)
    assert empty["insufficient_evidence"] and [c["key"] for c in empty["suggestions"]] == ["E1", "E3"]


def test_the_budget_keeps_primary_items_and_windows_split_by_five_minutes() -> None:
    long = [item(f"E{n}", n * 100.0, n * 100.0 + 30, text="word " * 600, origin="neighbour" if n % 2 else "hybrid",
                 primary=n == 3, score=n / 10) for n in range(1, 13)]
    assert ev.total_tokens(long) > 6000
    kept = ev.fit_budget(long, 6000)
    assert ev.total_tokens(kept) <= 6000 and any(e.primary for e in kept)
    assert all(e.origin == "hybrid" for e in kept if not e.primary)  # neighbours went first
    groups = ev.windows(long, 300.0)
    assert [(a, b) for a, b, _ in groups] == [(0, 300), (300, 600), (600, 900), (900, 1200), (1200, 1500)]
    assert sum(len(g) for _, _, g in groups) == 12


def test_chapter_evidence_and_title_matching() -> None:
    chapters = {"language": "en", "video_summary": "A lecture on optimisation.", "chapters": [
        {"chapter_id": "ch_001", "start": 0, "end": 300, "title": "Gradient descent basics", "summary": "Steps.\nRate.", "frame_ids": []},
        {"chapter_id": "ch_002", "start": 300, "end": 600, "title": "Momentum", "summary": "Velocity.\nDamping.", "frame_ids": []}]}
    items = ev.chapter_evidence(VIDEO, chapters, 600.0)
    assert [(e.key, e.chapter_id, e.start, e.end) for e in items] == [("E1", None, 0.0, 600.0), ("E2", "ch_001", 0.0, 300.0),
                                                                      ("E3", "ch_002", 300.0, 600.0)]
    assert ev.matching_chapters("Explain the momentum chapter", "", chapters) == ["ch_002"]
    assert ev.matching_chapters("What are the gradient descent basics?", "", chapters) == ["ch_001"]
    assert ev.matching_chapters("What is a loss?", "", chapters) == []
    answer = build_answer([CheckedSentence("Overview.", ["E1"])], {e.key: e for e in items}, "en", translate=None, library=False)
    validate("api.schema.json", "Answer", answer)
    assert answer["sentences"][0]["citations"][0]["kind"] == "chapter"
