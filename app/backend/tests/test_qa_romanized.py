"""Questions typed in Latin letters (I14): detected by the query language identifier, rewritten into the native
script and English by one structured qwen3.5:9b call under the GPU lease (mocked here), searched with the rewrite,
answered in native script, or in Latin letters when ``romanized_answers`` is ``latin``."""

from __future__ import annotations

from contextlib import closing
from typing import Any

import pytest
from qa_fixtures import FakeLlm
from qdrant_fixtures import QdrantServer, qdrant, qdrant_server  # noqa: F401  (fixtures)
from test_qa_service import ask, cited, lecture, service_for, settings  # noqa: F401  (fixtures and helpers)

from wele.qa import romanized
from wele.qa.language import detect
from wele.storage import app_settings
from wele.storage.db import connect
from wele.storage.paths import PathResolver

TYPED = {
    "hi": ("0:40 par kya samjhaya gaya?", "0:40 पर क्या समझाया गया?", "What was explained at 0:40?"),
    "ta": ("indha slide enna kaattugiradhu", "இந்த ஸ்லைடு என்ன காட்டுகிறது", "What does this slide show?"),
    "ml": ("ee videoyil learning rate enthaanu", "ഈ വീഡിയോയിൽ learning rate എന്താണ്", "What is the learning rate in this video?"),
}


class ScriptedLid:
    """IndicLID stand-in: the language of each typed text."""

    def __init__(self, answers: dict[str, str]) -> None:
        self.answers = answers
        self.seen: list[str] = []

    def detect(self, text: str) -> str:
        self.seen.append(text)
        return self.answers.get(text, "en")


def llm_with(storage: PathResolver, *languages: str) -> tuple[FakeLlm, ScriptedLid]:
    llm = FakeLlm(storage.db_path)
    for language in languages:
        typed, native, english = TYPED[language]
        llm.rewrites[typed] = (native, english)
    return llm, ScriptedLid({TYPED[lang][0]: lang for lang in languages})


@pytest.mark.parametrize("language", ["hi", "ta", "ml"])
def test_romanized_questions_are_detected_and_normalized(language: str, settings: Any, storage: PathResolver,  # noqa: F811
                                                         qdrant: QdrantServer, lecture: str) -> None:  # noqa: F811
    typed, native, english = TYPED[language]
    llm, lid = llm_with(storage, language)
    service, backends = service_for(settings, storage, qdrant, llm, lid=lid)
    turn = ask(service, storage, video_id=lecture, question_text=typed)
    assert turn["status"] == "completed", turn["error"]
    assert lid.seen == [typed]
    assert turn["question_language"] == language and turn["question_script"] == "Latn"
    assert turn["question_normalized"] == native
    # one short structured call under the API's GPU lease, before the answer
    first = llm.bodies[0]
    assert first["format"]["title"].startswith("WeLe romanized question") and first["think"] is False
    assert first["options"]["temperature"] == 0.0 and first["messages"][-1]["content"] == typed
    assert llm.lease_states[0] == ("api", "qa question normalization")
    # the English pivot reached the answer prompt; the native-script question drives the original-language legs
    answer_body = next(b for b in llm.bodies if b["format"]["title"].startswith("WeLe answer"))
    prompt = "\n".join(m["content"] for m in answer_body["messages"])
    assert english in prompt and native in prompt
    # the answer is rendered in native script: translated en -> language, no IndicTrans2 pivot of the Latin text
    assert turn["answer"]["language"] == language and turn["answer"]["translated"]
    assert all(s["text"].startswith(f"[{language}] ") for s in turn["answer"]["sentences"])
    assert [t for t in backends.translations if t[1] == "en"] == []


def test_the_rewrite_finds_the_time_and_intent(settings: Any, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                               lecture: str) -> None:
    llm, lid = llm_with(storage, "hi")
    llm.rewrites[TYPED["hi"][0]] = ("0:40 पर क्या है?", "Explain this")  # only the native rewrite carries the time
    service, _ = service_for(settings, storage, qdrant, llm, lid=lid)
    turn = ask(service, storage, video_id=lecture, question_text=TYPED["hi"][0])
    assert turn["intent"]["kind"] == "point" and turn["intent"]["t"] == 40


def test_an_unusable_rewrite_falls_back_to_the_question_as_typed(settings: Any, storage: PathResolver,  # noqa: F811
                                                                 qdrant: QdrantServer, lecture: str) -> None:  # noqa: F811
    for reply in ("not json", {"native": "still latin letters", "english": "x"}, {"native": TYPED["ta"][1], "english": ""}):
        llm, lid = llm_with(storage, "ta")
        llm.rewrite_reply = reply
        service, _ = service_for(settings, storage, qdrant, llm, lid=lid)
        turn = ask(service, storage, video_id=lecture, question_text=TYPED["ta"][0])
        assert turn["status"] == "completed" and turn["question_normalized"] is None
        assert turn["question_language"] == "ta" and turn["answer"]["language"] == "ta"


def test_english_questions_make_no_extra_call(settings: Any, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                              lecture: str) -> None:
    llm, lid = llm_with(storage)
    service, _ = service_for(settings, storage, qdrant, llm, lid=lid)
    turn = ask(service, storage, video_id=lecture, question_text="What is explained at 0:40?")
    assert turn["question_normalized"] is None and turn["question_script"] == "Latn"
    assert all(not b["format"]["title"].startswith("WeLe romanized") for b in llm.bodies)


def set_setting(storage: PathResolver, key: str, value: Any) -> None:
    with closing(connect(storage.db_path)) as conn:
        app_settings.set_values(conn, {key: value})


def test_latin_answers_are_transliterated_by_the_same_model(settings: Any, storage: PathResolver,  # noqa: F811
                                                            qdrant: QdrantServer, lecture: str) -> None:  # noqa: F811
    set_setting(storage, "romanized_answers", "latin")
    llm, lid = llm_with(storage, "hi")
    service, _ = service_for(settings, storage, qdrant, llm, lid=lid)
    turn = ask(service, storage, video_id=lecture, question_text=TYPED["hi"][0])
    assert turn["status"] == "completed"
    answer = turn["answer"]
    assert answer["language"] == "hi" and answer["script"] == "Latn"
    assert all(s["text"].startswith("latin") and s["text_en"] for s in answer["sentences"])
    last = llm.bodies[-1]
    assert last["format"]["title"].startswith("WeLe romanized answer")
    assert llm.lease_states[-1] == ("api", "qa answer transliteration")
    assert cited(turn)  # the citations are untouched


def test_native_answers_are_the_default_and_a_bad_transliteration_keeps_them(settings: Any, storage: PathResolver,  # noqa: F811
                                                                           qdrant: QdrantServer, lecture: str) -> None:  # noqa: F811
    llm, lid = llm_with(storage, "ta")
    service, _ = service_for(settings, storage, qdrant, llm, lid=lid)
    turn = ask(service, storage, video_id=lecture, question_text=TYPED["ta"][0])
    assert turn["answer"]["script"] == "Taml" and not any(b["format"]["title"].startswith("WeLe romanized answer") for b in llm.bodies)

    set_setting(storage, "romanized_answers", "latin")
    llm.latin = {}
    original = romanized.parse_transliterated
    try:
        romanized.parse_transliterated = lambda content, originals: None  # type: ignore[assignment]
        turn = ask(service, storage, video_id=lecture, question_text=TYPED["ta"][0])
    finally:
        romanized.parse_transliterated = original
    assert turn["status"] == "completed" and turn["answer"]["script"] == "Taml"


def test_a_sentence_that_fails_is_asked_again_then_kept_in_its_script(settings: Any, storage: PathResolver,  # noqa: F811
                                                                    qdrant: QdrantServer, lecture: str) -> None:  # noqa: F811
    set_setting(storage, "romanized_answers", "latin")
    llm, lid = llm_with(storage, "hi")
    first = {"n": 0}
    reply = llm._reply

    def flaky(body: dict[str, Any]) -> str:
        if body["format"]["title"].startswith("WeLe romanized answer"):
            first["n"] += 1
            sentences = __import__("json").loads(body["messages"][-1]["content"])["sentences"]
            if first["n"] == 1:  # the first try: every sentence but the first comes back in the wrong script
                return __import__("json").dumps({"sentences": ["latin 00:40"] + ["हिंदी"] * (len(sentences) - 1)})
        return reply(body)

    llm._reply = flaky  # type: ignore[method-assign]
    service, _ = service_for(settings, storage, qdrant, llm, lid=lid)
    turn = ask(service, storage, video_id=lecture, question_text=TYPED["hi"][0])
    assert turn["status"] == "completed" and first["n"] >= 1
    sentences = turn["answer"]["sentences"]
    if len(sentences) > 1:
        assert first["n"] == 2  # the failed sentences were asked for again
    assert turn["answer"]["script"] == "Latn" and all(s["text"].startswith("latin") for s in sentences)


# Pure helpers -------------------------------------------------------------------------------------------------

def test_detection_marks_latin_indic_text_as_romanized() -> None:
    result = detect(TYPED["ta"][0], lid=ScriptedLid({TYPED["ta"][0]: "ta"}))
    assert (result.script, result.detected, result.romanized, result.needs_pivot) == ("Latn", "ta", True, False)
    pinned = detect(TYPED["ta"][0], pin="en", lid=ScriptedLid({TYPED["ta"][0]: "ta"}))
    assert pinned.romanized and pinned.answer_language == "en"
    assert not detect("What is a gradient?", lid=ScriptedLid({})).romanized


def test_the_rewrite_is_checked() -> None:
    good = '{"native": "15 मिनट पर क्या है", "english": "What is at 15 minutes"}'
    assert romanized.parse_normalized(good, "hi", "15 minute par kya hai") == ("15 मिनट पर क्या है", "What is at 15 minutes")
    assert romanized.parse_normalized(good, "ta", "x") is None  # wrong script for Tamil
    assert romanized.parse_normalized(good, "hi", "12:30 par kya hai") is None  # the time was lost
    assert romanized.parse_normalized('{"native": "", "english": "x"}', "hi", "x") is None
    assert romanized.parse_normalized("[]", "hi", "x") is None
    assert romanized.parse_transliterated('{"sentences": ["ek", "do"]}', ["एक", "दो"]) == ["ek", "do"]
    assert romanized.parse_transliterated('{"sentences": ["ek"]}', ["एक", "दो"]) is None  # the wrong number of sentences
    assert romanized.parse_transliterated('{"sentences": ["एक"]}', ["एक"]) == [None]  # not in Latin letters
    assert romanized.parse_transliterated('{"sentences": ["at das", "do"]}', ["12:30 बजे", "दो"]) == [None, "do"]  # a time was lost


def test_a_romanized_range_question_is_read_from_its_rewrite(settings: Any, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                            lecture: str) -> None:
    typed = "0:25 se 1:00 tak kya samjhaya gaya"  # typed alone, the lone time "0:25" would read as a point question
    llm = FakeLlm(storage.db_path)
    llm.rewrites[typed] = ("0:25 से 1:00 तक क्या समझाया गया", "What was explained from 0:25 to 1:00?")
    service, _ = service_for(settings, storage, qdrant, llm, lid=ScriptedLid({typed: "hi"}))
    turn = ask(service, storage, video_id=lecture, question_text=typed)
    assert turn["status"] == "completed" and turn["intent"]["kind"] == "range"
    assert (turn["intent"]["t1"], turn["intent"]["t2"]) == (25, 60)
