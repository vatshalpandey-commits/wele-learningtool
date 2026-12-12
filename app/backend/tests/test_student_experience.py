"""ADR-0018 (tutor-style answer prompt), ADR-0019 (quiz cards) and ADR-0020 (lists in answers, stopping an answer).

A real Qdrant with the 75 s fixture lecture, the fake CPU models and a scripted Ollama, as in test_qa_service.py.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from qa_fixtures import FakeLlm, FakeQaBackends, evidence_keys, index_lecture, make_worker
from qdrant_fixtures import QdrantServer, qdrant, qdrant_server  # noqa: F401  (fixtures)

from wele.config import Settings, load_settings
from wele.contracts.validate import validate
from wele.prompting import with_rule
from wele.qa import llm
from wele.qa import quiz as quizzes
from wele.qa.service import QaService, create_turn, turn_dict
from wele.storage.db import connect, transaction
from wele.storage.paths import PathResolver


@pytest.fixture
def settings(tmp_path: Path, qdrant: QdrantServer) -> Settings:  # noqa: F811
    return load_settings(env_file=None, data_root=tmp_path / "local-storage", job_heartbeat_s=1, job_lease_ttl_s=30,
                         worker_poll_interval_s=0.05, dev_allow_missing_stages=True, qdrant_url=qdrant.url)


@pytest.fixture
def lecture(settings: Settings, storage: PathResolver, qdrant: QdrantServer, make_video: Callable[..., str]) -> str:  # noqa: F811
    return index_lecture(make_worker(settings, storage, qdrant), storage, make_video)


def service_for(settings: Settings, storage: PathResolver, qdrant: QdrantServer, fake: FakeLlm) -> QaService:  # noqa: F811
    backends = FakeQaBackends(qdrant.client, fake)
    return QaService(settings, storage, lambda: backends)


def new_turn(storage: PathResolver, **body: Any) -> str:
    request = {"scope": "video", "question_mode": "typed", **body}
    with closing(connect(storage.db_path)) as conn, transaction(conn):
        return create_turn(conn, request)


def load_turn(storage: PathResolver, turn_id: str) -> dict[str, Any]:
    with closing(connect(storage.db_path)) as conn:
        turn = turn_dict(conn, conn.execute("SELECT * FROM qa_turns WHERE turn_id = ?", (turn_id,)).fetchone())
    validate("api.schema.json", "QaTurn", turn)
    return turn


def first_keys(body: dict[str, Any], n: int = 3) -> list[str]:
    return [e["key"] for e in evidence_keys(body)][:n] or ["E1"]


# ADR-0020: lists in answers ----------------------------------------------------------------------------------

def test_the_model_may_mark_sentences_as_steps_and_the_answer_keeps_it(settings: Settings, storage: PathResolver,
                                                                       qdrant: QdrantServer, lecture: str) -> None:  # noqa: F811
    def steps(body: dict[str, Any]) -> dict[str, Any]:
        keys = first_keys(body)
        return {"sentences": [
            {"text": "Gradient descent repeats three steps.", "citations": [keys[0]]},
            {"text": "Compute the slope.", "citations": [keys[0]], "form": "step"},
            {"text": "Move against the slope.", "citations": [keys[-1]], "form": "step"},
            {"text": "Stop when the change is small.", "citations": [keys[-1]], "form": "bogus"},
        ], "insufficient_evidence": False}

    service = service_for(settings, storage, qdrant, FakeLlm(storage.db_path, script=[steps]))
    turn_id = new_turn(storage, video_id=lecture, question_text="Explain gradient descent step by step")
    service.run_turn(turn_id)
    turn = load_turn(storage, turn_id)
    assert turn["status"] == "completed"
    assert [s["form"] for s in turn["answer"]["sentences"]] == ["text", "step", "step", "text"]  # unknown forms are text


def test_the_model_must_choose_a_form_for_every_sentence() -> None:
    """Optional, the 9B model left it out of every answer on the user's lectures; required, it has to choose."""
    item = llm.ANSWER_SCHEMA["properties"]["sentences"]["items"]
    assert item["properties"]["form"]["enum"] == ["text", "item", "step"]
    assert "form" in item["required"]
    # an older or fake answer without form still parses, and shows as plain text
    assert llm.parse_answer('{"sentences": [{"text": "x", "citations": ["E1"]}], "insufficient_evidence": false}') is not None


# ADR-0018: the tutor prompt (P-5), pinned with ten golden questions per language -------------------------------

GOLDEN = {
    "en": ["What is gradient descent?", "Summarise this lecture.", "Explain the learning rate step by step.",
           "What is explained at 0:40?", "What code is on the slide at 0:30?", "Give an example of a slope.",
           "Why does the learning rate matter?", "What happens from 0:20 to 0:50?", "Who explains the basic idea?",
           "List the key ideas."],
    "hi": ["ग्रेडिएंट डिसेंट क्या है?", "इस लेक्चर का सारांश दीजिए।", "लर्निंग रेट को चरण दर चरण समझाइए।",
           "0:40 पर क्या समझाया गया है?", "0:30 पर स्लाइड पर कौन सा कोड है?", "ढलान का एक उदाहरण दीजिए।",
           "लर्निंग रेट क्यों मायने रखता है?", "0:20 से 0:50 तक क्या होता है?", "मूल विचार कौन समझाता है?",
           "मुख्य विचारों की सूची बनाइए।"],
    "ta": ["கிரேடியன்ட் டிசென்ட் என்றால் என்ன?", "இந்த விரிவுரையைச் சுருக்கவும்.", "கற்றல் விகிதத்தைப் படிப்படியாக விளக்கவும்.",
           "0:40 இல் என்ன விளக்கப்படுகிறது?", "0:30 இல் ஸ்லைடில் என்ன குறியீடு உள்ளது?", "சாய்வுக்கு ஒரு உதாரணம் கொடுங்கள்.",
           "கற்றல் விகிதம் ஏன் முக்கியம்?", "0:20 முதல் 0:50 வரை என்ன நடக்கிறது?", "அடிப்படை யோசனையை யார் விளக்குகிறார்?",
           "முக்கிய கருத்துக்களைப் பட்டியலிடவும்."],
    "ml": ["ഗ്രേഡിയന്റ് ഡിസന്റ് എന്താണ്?", "ഈ പ്രഭാഷണം സംഗ്രഹിക്കുക.", "ലേണിംഗ് റേറ്റ് ഘട്ടം ഘട്ടമായി വിശദീകരിക്കുക.",
           "0:40 ൽ എന്താണ് വിശദീകരിക്കുന്നത്?", "0:30 ൽ സ്ലൈഡിൽ ഏത് കോഡ് ആണ്?", "ചരിവിന് ഒരു ഉദാഹരണം നൽകുക.",
           "ലേണിംഗ് റേറ്റ് എന്തുകൊണ്ട് പ്രധാനമാണ്?", "0:20 മുതൽ 0:50 വരെ എന്ത് സംഭവിക്കുന്നു?", "അടിസ്ഥാന ആശയം ആരാണ് വിശദീകരിക്കുന്നത്?",
           "പ്രധാന ആശയങ്ങൾ പട്ടികപ്പെടുത്തുക."],
}


def test_the_tutor_instructions_lead_with_the_answer_and_fit_the_length_to_the_question() -> None:
    text = llm.INSTRUCTIONS
    for rule in ("first sentence answers the question", "Do not greet", "do not repeat the question",
                 "two or three sentences", "form \"item\"", "form \"step\"", "Answer only from the evidence", "Do not start with \"This lecture\""):
        assert rule in text, rule
    assert llm.MAX_ANSWER_TOKENS >= 1536  # a numbered answer of up to ten steps still fits


@pytest.mark.parametrize("language", sorted(GOLDEN))
def test_golden_questions_get_the_tutor_prompt_in_every_language(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                                  lecture: str, language: str) -> None:
    fake = FakeLlm(storage.db_path)
    service = service_for(settings, storage, qdrant, fake)
    for question in GOLDEN[language]:
        turn_id = new_turn(storage, video_id=lecture, question_text=question, language_pin=None if language == "en" else language)
        service.run_turn(turn_id)
        turn = load_turn(storage, turn_id)
        assert turn["status"] == "completed", (question, turn["error"])
    answers = [b for b in fake.bodies if b.get("format", {}).get("title", "").startswith("WeLe answer")]
    assert len(answers) >= len(GOLDEN[language])
    for body in answers:
        system, user = body["messages"][0], body["messages"][-1]
        assert system["role"] == "system" and system["content"] == with_rule(llm.INSTRUCTIONS)  # ADR-0022: evidence is data
        assert user["content"].startswith("Question: ") and "Evidence:\n<evidence>\n" in user["content"]
        assert body["format"]["properties"]["sentences"]["items"]["properties"]["form"]
        assert body["options"]["num_predict"] == llm.MAX_ANSWER_TOKENS


# ADR-0020: stopping an answer --------------------------------------------------------------------------------

def test_a_queued_question_can_be_stopped_before_it_starts(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                           lecture: str) -> None:
    fake = FakeLlm(storage.db_path)
    service = service_for(settings, storage, qdrant, fake)
    turn_id = new_turn(storage, video_id=lecture, question_text="What is gradient descent?")
    assert service.cancel(turn_id) == "cancelled"
    service.run_turn(turn_id)  # the thread reaches it later: nothing runs
    turn = load_turn(storage, turn_id)
    assert turn["status"] == "failed" and turn["error"]["code"] == "E_CANCELLED"
    assert turn["error"]["message"] == "You stopped this answer"
    assert fake.bodies == []
    assert service.cancel(turn_id) == "finished"


def test_a_streaming_answer_stops_at_the_next_chunk_and_keeps_its_drafts(settings: Settings, storage: PathResolver,
                                                                         qdrant: QdrantServer, lecture: str) -> None:  # noqa: F811
    turn_id = new_turn(storage, video_id=lecture, question_text="What is gradient descent?")
    service: QaService

    class Stopping(FakeLlm):
        def stream(self, body: dict[str, Any]) -> Any:
            keys = first_keys(body)
            text = json.dumps({"sentences": [{"text": f"Sentence {i}.", "citations": [keys[0]]} for i in range(6)],
                               "insufficient_evidence": False})
            for i in range(0, len(text), 7):
                if i > len(text) // 2:
                    service.cancel(turn_id)
                yield text[i:i + 7]

    fake = Stopping(storage.db_path)
    service = service_for(settings, storage, qdrant, fake)
    service.run_turn(turn_id)
    turn = load_turn(storage, turn_id)
    assert turn["status"] == "failed" and turn["error"]["code"] == "E_CANCELLED"
    with closing(connect(storage.db_path)) as conn:
        partials = conn.execute("SELECT COUNT(*) FROM job_events WHERE turn_id = ? AND event_type = 'qa_partial'", (turn_id,)).fetchone()[0]
    assert 0 < partials < 6  # the sentences already shown stay as a draft; the rest never came


# ADR-0019: quiz scheduling -------------------------------------------------------------------------------------

NOW = datetime(2026, 11, 12, 9, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(("step", "result", "new_step", "due_in"), [
    (0, "got_it", 1, timedelta(days=3)),
    (1, "got_it", 2, timedelta(days=7)),
    (2, "got_it", 3, None),
    (3, "got_it", 3, None),
    (0, "not_yet", 0, timedelta(days=1)),
    (2, "not_yet", 0, timedelta(days=1)),
])
def test_review_scheduling(step: int, result: str, new_step: int, due_in: timedelta | None) -> None:
    got_step, due = quizzes.schedule(step, result, NOW)
    assert got_step == new_step
    assert due == (None if due_in is None else NOW + due_in)


# ADR-0019: quiz generation and API -----------------------------------------------------------------------------

def quiz_reply(body: dict[str, Any]) -> dict[str, Any]:
    keys = first_keys(body)
    return {"items": [
        {"question": "What does gradient descent follow?", "answer": "The slope, downhill.", "citations": [keys[0]]},
        {"question": "Why does the learning rate matter?", "answer": "It sets the step size.", "citations": [keys[-1]]},
        {"question": "An item with no evidence", "answer": "Dropped.", "citations": ["E99"]},
        {"question": "", "answer": "Empty question: dropped.", "citations": [keys[0]]},
    ]}


def test_the_api_writes_cited_quiz_cards_and_schedules_reviews(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                                lecture: str, make_video: Callable[..., str]) -> None:
    from wele.api.app import create_app
    from wele.offline_guard import OfflineGuard
    from wele.storage.deletion import unregister_delete_hook

    app = create_app(settings, guard=OfflineGuard(enabled=True, db_path=storage.db_path))
    unregister_delete_hook("qdrant")
    fake = FakeLlm(storage.db_path, script=[quiz_reply])
    app.state.wele.qa_backends = FakeQaBackends(qdrant.client, fake)
    pending = make_video(title="Still processing", status="indexing")
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        created = client.post(f"/api/v1/videos/{lecture}/quiz", json={"count": 3, "around_s": None})
        assert created.status_code == 202, created.text
        quiz = created.json()
        validate("api.schema.json", "Quiz", quiz)
        assert quiz["status"] == "queued"
        done = quizzes.wait(storage.db_path, quiz["quiz_id"])
        assert done == "completed"
        quiz = client.get(f"/api/v1/quizzes/{quiz['quiz_id']}").json()
        validate("api.schema.json", "Quiz", quiz)
        cards = quiz["cards"]
        assert [c["question"] for c in cards] == ["What does gradient descent follow?", "Why does the learning rate matter?"]
        assert all(c["citation"]["video_id"] == lecture and c["step"] == 0 and c["due_at"] for c in cards)
        body = [b for b in fake.bodies if b.get("format", {}).get("title", "").startswith("WeLe quiz")][0]
        assert "3 questions" in body["messages"][-1]["content"]

        due = client.get("/api/v1/quiz/cards", params={"due": "true"}).json()
        validate("api.schema.json", "QuizCardPage", due)
        assert {c["card_id"] for c in due["items"]} == {c["card_id"] for c in cards}

        reviewed = client.post(f"/api/v1/quiz/cards/{cards[0]['card_id']}/review", json={"result": "got_it"})
        assert reviewed.status_code == 200
        validate("api.schema.json", "QuizCard", reviewed.json())
        assert reviewed.json()["step"] == 1 and reviewed.json()["last_result"] == "got_it"
        due = client.get("/api/v1/quiz/cards", params={"due": "true"}).json()["items"]
        assert [c["card_id"] for c in due] == [cards[1]["card_id"]]
        assert len(client.get("/api/v1/quiz/cards", params={"video_id": lecture}).json()["items"]) == 2

        assert client.post(f"/api/v1/quiz/cards/{cards[0]['card_id']}/review", json={"result": "maybe"}).status_code == 422
        assert client.delete(f"/api/v1/quiz/cards/{cards[1]['card_id']}").status_code == 204
        assert client.delete(f"/api/v1/quiz/cards/{cards[1]['card_id']}").status_code == 404
        assert client.get("/api/v1/quizzes/0f6e2a8c-3d1b-5c47-8e9a-2b7d4f1c6a05").status_code == 404
        not_ready = client.post(f"/api/v1/videos/{pending}/quiz", json={"count": 3})
        assert not_ready.status_code == 409 and not_ready.json()["error"]["code"] == "E_NOT_READY"
        assert client.post(f"/api/v1/videos/{lecture}/quiz", json={"count": 11}).status_code == 422

        # Deleting the lecture deletes its cards
        with closing(connect(storage.db_path)) as conn, transaction(conn):
            conn.execute("DELETE FROM videos WHERE video_id = ?", (lecture,))
        assert client.get("/api/v1/quiz/cards").json()["items"] == []


def test_a_quiz_with_no_cited_item_fails_and_says_why(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                      lecture: str) -> None:
    fake = FakeLlm(storage.db_path, script=[{"items": [{"question": "Q?", "answer": "A.", "citations": ["E99"]}]}])
    service = service_for(settings, storage, qdrant, fake)
    with closing(connect(storage.db_path)) as conn, transaction(conn):
        quiz_id = quizzes.create(conn, lecture, 3, None)
    service.run_quiz(quiz_id)
    with closing(connect(storage.db_path)) as conn:
        quiz = quizzes.quiz_dict(conn, quiz_id)
    validate("api.schema.json", "Quiz", quiz)
    assert quiz["status"] == "failed" and quiz["error"]["code"] == "E_INSUFFICIENT_EVIDENCE" and quiz["cards"] == []


def test_quiz_me_on_this_uses_the_evidence_around_the_moment(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                             lecture: str) -> None:
    fake = FakeLlm(storage.db_path, script=[quiz_reply])
    service = service_for(settings, storage, qdrant, fake)
    with closing(connect(storage.db_path)) as conn, transaction(conn):
        quiz_id = quizzes.create(conn, lecture, 2, 40.0)
    service.run_quiz(quiz_id)
    body = [b for b in fake.bodies if b.get("format", {}).get("title", "").startswith("WeLe quiz")][0]
    spans = evidence_keys(body)
    assert spans and all(s["start"] <= "00:02:10" and s["end"] >= "00:00:00" for s in spans)
    with closing(connect(storage.db_path)) as conn:
        cards = quizzes.quiz_dict(conn, quiz_id)["cards"]
    assert cards and all(abs(c["citation"]["start"] - 40.0) <= 90.0 for c in cards)


def test_quizzes_share_the_question_thread(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                           lecture: str) -> None:
    fake = FakeLlm(storage.db_path, script=[quiz_reply])
    service = service_for(settings, storage, qdrant, fake)
    with closing(connect(storage.db_path)) as conn, transaction(conn):
        quiz_id = quizzes.create(conn, lecture, 2, None)
    service.submit_quiz(quiz_id)
    assert quizzes.wait(storage.db_path, quiz_id) == "completed"
    assert threading.active_count() >= 1
    service.stop()


# ADR-0020 on the real 9B model: it rarely marks lists or steps, so the question decides the layout when it did not.

@pytest.mark.parametrize(("question", "forms"), [
    ("Summarise this lecture.", ["text", "item", "item"]),
    ("What are the key ideas?", ["text", "item", "item"]),
    ("Explain the main idea step by step.", ["text", "step", "step"]),
    ("How do I choose the learning rate?", ["text", "step", "step"]),
    ("What is gradient descent?", ["text", "text", "text"]),
])
def test_the_question_decides_the_layout_when_the_model_marked_none(question: str, forms: list[str]) -> None:
    from wele.qa.citations import CheckedSentence, shape_by_question

    sentences = [CheckedSentence(f"Sentence {i}.", ["E1"]) for i in range(3)]
    shape_by_question([question], sentences)
    assert [s.form for s in sentences] == forms


def test_the_models_own_layout_is_kept_and_short_answers_stay_prose() -> None:
    from wele.qa.citations import CheckedSentence, shape_by_question

    marked = [CheckedSentence("Lead.", ["E1"]), CheckedSentence("A.", ["E1"], form="item"), CheckedSentence("B.", ["E1"])]
    shape_by_question(["Explain it step by step."], marked)
    assert [s.form for s in marked] == ["text", "item", "text"]
    two = [CheckedSentence("One.", ["E1"]), CheckedSentence("Two.", ["E1"])]
    shape_by_question(["Summarise this lecture."], two)
    assert [s.form for s in two] == ["text", "text"]


def test_a_summary_question_is_laid_out_as_a_list_end_to_end(settings: Settings, storage: PathResolver,
                                                                       qdrant: QdrantServer, lecture: str) -> None:  # noqa: F811
    def prose(body: dict[str, Any]) -> dict[str, Any]:
        keys = first_keys(body)
        return {"sentences": [{"text": f"Point {i}.", "citations": [keys[0]]} for i in range(4)], "insufficient_evidence": False}

    service = service_for(settings, storage, qdrant, FakeLlm(storage.db_path, script=[prose]))
    turn_id = new_turn(storage, video_id=lecture, question_text="Summarise this lecture.")
    service.run_turn(turn_id)
    assert [s["form"] for s in load_turn(storage, turn_id)["answer"]["sentences"]] == ["text", "item", "item", "item"]
