"""Question language and intent parsing."""

from __future__ import annotations

import pytest

from wele.qa.intent import apply_llm_times, hms, parse
from wele.qa.language import ascii_digits, detect

DURATION = 3000.0  # 50:00
PLAYBACK = 100.0


def intent_of(question: str, **kwargs: object):  # type: ignore[no-untyped-def]
    found = detect(question)
    return parse(found.parse_text, duration_s=kwargs.get("duration", DURATION), playback_time_s=kwargs.get("playback", PLAYBACK),
                 scope=str(kwargs.get("scope", "video")))


@pytest.mark.parametrize(("question", "kind", "t", "t1", "t2"), [
    # en
    ("What is explained at 15:00?", "point", 900, None, None),
    ("what happens at 0:42:10", "point", 2530, None, None),
    ("minute 15", "point", 900, None, None),
    ("what is said at 15 min 30 s", "point", 930, None, None),
    ("explain what was said at 90 seconds", "point", 90, None, None),
    ("between 12:00 and 13:00", "range", None, 720, 780),
    ("12:00 to 13:00", "range", None, 720, 780),
    ("what happens in 12–13 min", "range", None, 720, 780),
    ("first 5 minutes", "range", None, 0, 300),
    ("last 10 minutes", "range", None, 2400, 3000),
    ("what is said at the beginning", "range", None, 0, 300),
    ("how does it end?", "general", None, None, None),
    ("what happens at the end", "range", None, 2700, 3000),
    ("what is he saying now?", "point", PLAYBACK, None, None),
    # hi
    ("15 मिनट पर क्या बताया गया?", "point", 900, None, None),
    ("१५ मिनट पर क्या बताया गया?", "point", 900, None, None),
    ("12:00 से 13:00 तक क्या हुआ?", "range", None, 720, 780),
    ("१२:०० से १३:०० तक क्या हुआ?", "range", None, 720, 780),
    ("पहले 5 मिनट में क्या हुआ", "range", None, 0, 300),
    # ta
    ("15வது நிமிடத்தில் என்ன விளக்கப்படுகிறது?", "point", 900, None, None),
    ("௧௫வது நிமிடத்தில் என்ன விளக்கப்படுகிறது?", "point", 900, None, None),
    ("12:00 முதல் 13:00 வரை என்ன?", "range", None, 720, 780),
    # ml
    ("15-ാം മിനിറ്റിൽ എന്താണ് പറയുന്നത്?", "point", 900, None, None),
    ("൧൫-ാം മിനിറ്റിൽ എന്താണ് പറയുന്നത്?", "point", 900, None, None),
    ("12:00 മുതൽ 13:00 വരെ എന്താണ്?", "range", None, 720, 780),
])
def test_time_rules_in_four_languages(question: str, kind: str, t: float | None, t1: float | None, t2: float | None) -> None:
    intent = intent_of(question)
    assert intent.kind == kind, intent
    assert intent.t == t and intent.t1 == t1 and intent.t2 == t2
    assert intent.clarification is None and not intent.needs_llm


@pytest.mark.parametrize(("question", "kind", "visual_kind"), [
    ("what is on the slide at 5:30?", "visual", None),
    ("explain the diagram at 5:30", "visual", "diagram"),
    ("what does this chart show?", "visual", "chart"),
    ("इस स्लाइड में क्या है?", "visual", None),
    ("5:30 पर आरेख क्या दिखाता है?", "visual", "diagram"),
    ("இந்த ஸ்லைடு என்ன சொல்கிறது?", "visual", None),
    ("5:30 ൽ ഡയഗ്രം എന്താണ്?", "visual", "diagram"),
    ("which slides in the video show code?", "general", "code"),
])
def test_visual_questions(question: str, kind: str, visual_kind: str | None) -> None:
    intent = intent_of(question)
    assert intent.kind == kind and intent.visual and intent.visual_kind == visual_kind


@pytest.mark.parametrize(("question", "kind", "comparison"), [
    ("summarize the video", "summary", False),
    ("give me the key points", "summary", False),
    ("वीडियो का सारांश बताइए", "summary", False),
    ("இந்த வீடியோவின் சுருக்கம்", "summary", False),
    ("ഈ വീഡിയോയുടെ സംഗ്രഹം", "summary", False),
    ("compare SGD versus Adam", "general", True),
    ("SGD और Adam में अंतर क्या है?", "general", True),
    ("what is gradient descent?", "general", False),
])
def test_summary_comparison_and_general(question: str, kind: str, comparison: bool) -> None:
    intent = intent_of(question)
    assert intent.kind == kind and intent.comparison is comparison


def test_library_questions_ignore_times() -> None:
    intent = intent_of("what is said about loss functions at 5:00?", scope="library")
    assert intent.kind == "library" and intent.t is None


def test_times_beyond_the_end_ask_for_clarification() -> None:
    intent = intent_of("what is said at 50:30?")
    assert intent.clarification is not None and "50:00" in intent.clarification
    assert intent.details == {"reason": "time_out_of_range", "duration_s": DURATION, "asked_s": 3030}
    assert intent_of("between 55:00 and 58:00").clarification is not None
    clipped = intent_of("between 45:00 and 58:00")  # starts inside: cut at the end
    assert clipped.clarification is None and clipped.t2 == DURATION
    assert intent_of("at 50:00").clarification is None


def test_times_written_as_words_go_to_the_llm() -> None:
    for question in ("what is said at fifteen minutes", "पंद्रह मिनट पर क्या है", "பதினைந்து நிமிடத்தில் என்ன?"):
        intent = intent_of(question)
        assert intent.needs_llm, question
    assert not intent_of("I'm confused about the loss").needs_llm
    intent = apply_llm_times(intent_of("what is said at fifteen minutes"), {"t": 900, "t1": None, "t2": None}, duration_s=DURATION)
    assert (intent.kind, intent.t, intent.source) == ("point", 900.0, "llm")
    intent = apply_llm_times(intent_of("from ten to twelve minutes"), {"t": None, "t1": 600, "t2": 720}, duration_s=DURATION)
    assert (intent.kind, intent.t1, intent.t2) == ("range", 600.0, 720.0)
    late = apply_llm_times(intent_of("at ninety minutes"), {"t": 5400, "t1": None, "t2": None}, duration_s=DURATION)
    assert late.clarification is not None
    unchanged = apply_llm_times(intent_of("at fifteen minutes"), None, duration_s=DURATION)
    assert unchanged.kind == "general" and not unchanged.needs_llm


def test_question_language_script_and_pin() -> None:
    assert ascii_digits("१५:३० ௧௫ ൧൫") == "15:30 15 15"
    hi = detect("१५ मिनट पर gradient क्या है?")
    assert (hi.detected, hi.language, hi.answer_language, hi.needs_pivot) == ("hi", "hi", "hi", True)
    assert hi.text.startswith("१५") and hi.parse_text.startswith("15")
    assert detect("15வது நிமிடத்தில்").detected == "ta" and detect("15വാം മിനിറ്റിൽ").detected == "ml"
    en = detect("What is gradient descent?")
    assert (en.detected, en.script, en.needs_pivot) == ("en", "Latn", False)
    pinned = detect("What is gradient descent?", pin="ta")
    assert (pinned.language, pinned.answer_language, pinned.needs_pivot) == ("ta", "ta", False)
    assert detect("यह gradient_descent function क्या करता है?").script == "mixed"

    class Romanized:
        def detect(self, text: str) -> str:
            return "hi"

    roman = detect("yeh kya hai", lid=Romanized())
    assert roman.romanized and roman.detected == "hi" and not roman.needs_pivot  


def test_intent_json_keeps_zero_times() -> None:
    data = intent_of("first 5 minutes").to_json()
    assert data["t1"] == 0.0 and data["kind"] == "range" and data["visual"] is False
    assert hms(3725) == "1:02:05" and hms(65) == "1:05"
