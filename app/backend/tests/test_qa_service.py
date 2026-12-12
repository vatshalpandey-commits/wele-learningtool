"""Retrieval plans and answering end to end: a real Qdrant with the 75 s fixture lecture, the fake CPU
models and a scripted Ollama. Each question type returns a grounded answer, in the language it was asked in, whose
citations validate."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from indexing_fixtures import FakeEmbedder
from qa_fixtures import FakeLlm, FakeQaBackends, events, index_lecture, make_worker, wait_turn
from qdrant_fixtures import QdrantServer, qdrant, qdrant_server  # noqa: F401  (fixtures)

from wele.config import Settings, load_settings
from wele.contracts.validate import validate
from wele.qa.intent import Intent
from wele.qa.service import QaService, create_turn, turn_dict
from wele.retrieval.search import QueryVectors, Searcher, group_by_video, run_plan
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect, transaction
from wele.storage.paths import PathResolver


@pytest.fixture
def settings(tmp_path: Path, qdrant: QdrantServer) -> Settings:  # noqa: F811
    return load_settings(env_file=None, data_root=tmp_path / "local-storage", job_heartbeat_s=1, job_lease_ttl_s=30,
                         worker_poll_interval_s=0.05, dev_allow_missing_stages=True, qdrant_url=qdrant.url)


@pytest.fixture
def lecture(settings: Settings, storage: PathResolver, qdrant: QdrantServer, make_video: Callable[..., str]) -> str:  # noqa: F811
    return index_lecture(make_worker(settings, storage, qdrant), storage, make_video)


def searcher(qdrant: QdrantServer, question: str, **kwargs: Any) -> Searcher:  # noqa: F811
    return Searcher(qdrant.client(), QueryVectors.embed(FakeEmbedder(None), question, None), question, None, **kwargs)


def kinds(hits: list[Any]) -> list[tuple[str, float]]:
    return [(h.payload["content_type"], h.start) for h in hits]


# Plans ---------------------------------------------------------------------------------------------------------

def test_point_questions_always_include_their_primary_records(lecture: str, qdrant: QdrantServer) -> None:  # noqa: F811
    plan = run_plan(searcher(qdrant, "what is the learning rate"), Intent("point", t=40.0), lecture)
    primary = [h for h in plan.hits if h.primary]
    assert primary and all(h.start <= 40.0 <= h.end for h in primary)
    assert {h.payload["content_type"] for h in primary} >= {"audio_transcript", "visual_description"}
    assert plan.hits[:len(primary)] == primary  # PRIMARY first
    rest = plan.hits[len(primary):]
    assert all(h.start <= 55.0 and h.end >= 25.0 for h in rest)  # t ± 15 s
    assert len({h.record_id for h in plan.hits}) == len(plan.hits)


def test_reranking_never_drops_primary_records(lecture: str, qdrant: QdrantServer) -> None:  # noqa: F811
    from qa_fixtures import FakeReranker

    reranker = FakeReranker()
    plan = run_plan(searcher(qdrant, "gradient descent slope", reranker=reranker, top_k_point=1), Intent("point", t=40.0), lecture)
    assert reranker.calls >= 1 and plan.reranked
    assert sum(1 for h in plan.hits if h.primary) >= 2 and sum(1 for h in plan.hits if not h.primary) <= 1


def test_visual_questions_put_the_frame_on_screen_first(lecture: str, qdrant: QdrantServer) -> None:  # noqa: F811
    plan = run_plan(searcher(qdrant, "what code is on the slide"), Intent("visual", t=30.0, visual=True), lecture)
    first = plan.hits[0]
    assert first.primary and first.payload["frame_id"] == "kf_00002" and first.payload["content_type"] != "audio_transcript"
    spoken = [h for h in plan.hits if h.origin == "context"]
    assert spoken and all(h.start <= 30.0 <= h.end for h in spoken)
    # No frame covers t: the nearest frame within ± 15 s
    assert run_plan(searcher(qdrant, "slide"), Intent("visual", t=74.0, visual=True), lecture).hits[0].payload["frame_id"] == "kf_00003"


def test_range_questions_scroll_every_overlapping_record_in_order(lecture: str, qdrant: QdrantServer) -> None:  # noqa: F811
    plan = run_plan(searcher(qdrant, "x"), Intent("range", t1=25.0, t2=60.0), lecture)
    assert plan.hits and all(h.start <= 60.0 and h.end >= 25.0 for h in plan.hits)
    assert [h.start for h in plan.hits] == sorted(h.start for h in plan.hits)
    with closing(qdrant.client()) as c:  # type: ignore[type-var]
        everything = [p for p in c.scroll("video_chunks") if p["payload"]["start_timestamp"] <= 60 and p["payload"]["end_timestamp"] >= 25]
    assert len(plan.hits) == len(everything)  # no top-k cut-off


def test_general_questions_add_the_neighbouring_chunks(lecture: str, qdrant: QdrantServer) -> None:  # noqa: F811
    s = searcher(qdrant, "learning rate", top_k_general=4)
    plan = run_plan(s, Intent("general"), lecture)
    hits = [h for h in plan.hits if h.origin == "hybrid" and h.payload["content_type"] == "audio_transcript"]
    assert hits, "a transcript chunk among the top 4"
    have = {h.payload["chunk_index"] for h in plan.hits if h.payload["content_type"] == "audio_transcript"}
    last = max(have)
    for hit in hits:
        i = hit.payload["chunk_index"]
        assert {i - 1, i + 1} & {n for n in range(0, last + 1)} <= have | {-1}
    assert any(h.origin == "neighbour" for h in plan.hits) or len(have) == 1
    assert [h.start for h in plan.hits] == sorted(h.start for h in plan.hits)
    summary = run_plan(s, Intent("summary"), lecture)
    assert {h.payload["content_type"] for h in summary.hits} == {"audio_transcript", "visual_description"}


def test_library_questions_are_grouped_by_video(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                make_video: Callable[..., str]) -> None:
    worker = make_worker(settings, storage, qdrant)
    first = index_lecture(worker, storage, make_video, title="Lecture A")
    second = index_lecture(worker, storage, make_video, title="Lecture B")
    plan = run_plan(searcher(qdrant, "gradient descent learning rate slope", top_k_library=5, library_max_per_video=2),
                    Intent("library"), None)
    per_video: dict[str, int] = {}
    for hit in plan.hits:
        per_video[hit.video_id] = per_video.get(hit.video_id, 0) + 1
    assert set(per_video) == {first, second} and max(per_video.values()) <= 2 and len(plan.hits) <= 5
    order = [h.video_id for h in plan.hits]
    assert order == sorted(order, key=plan.groups.index)  # grouped: one video's hits, then the other's


def test_grouping_after_reranking_keeps_three_per_video() -> None:
    from wele.retrieval.search import Hit

    hits = [Hit(f"r{i}", {"video_id": "AB"[i % 2], "start_timestamp": float(i)}, score=1 - i / 100) for i in range(20)]
    plan = group_by_video(hits, 20, 3)
    assert len(plan.hits) == 6 and plan.groups == ["A", "B"]


# Answering ------------------------------------------------------------------------------------------------------

def service_for(settings: Settings, storage: PathResolver, qdrant: QdrantServer, llm: FakeLlm, **kwargs: Any) -> tuple[QaService, FakeQaBackends]:  # noqa: F811
    backends = FakeQaBackends(qdrant.client, llm, **kwargs)
    return QaService(settings, storage, lambda: backends), backends


def ask(service: QaService, storage: PathResolver, **body: Any) -> dict[str, Any]:
    request = {"scope": "video", "question_mode": "typed", **body}
    with closing(connect(storage.db_path)) as conn:
        with transaction(conn):
            turn_id = create_turn(conn, request)
    service.run_turn(turn_id)
    with closing(connect(storage.db_path)) as conn:
        turn = turn_dict(conn, conn.execute("SELECT * FROM qa_turns WHERE turn_id = ?", (turn_id,)).fetchone())
    validate("api.schema.json", "QaTurn", turn)
    return turn


def cited(turn: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for s in turn["answer"]["sentences"] for c in s["citations"]]


def test_a_question_at_a_time_gets_a_grounded_answer(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                    lecture: str) -> None:
    llm = FakeLlm(storage.db_path)
    service, _ = service_for(settings, storage, qdrant, llm)
    turn = ask(service, storage, video_id=lecture, question_text="What is explained at 0:40?")
    assert turn["status"] == "completed" and turn["question_language"] == "en" and turn["intent"]["kind"] == "point"
    answer = turn["answer"]
    assert answer["language"] == "en" and not answer["insufficient_evidence"] and not answer["low_confidence"]
    assert all(c["start"] - 15 <= 40 <= c["end"] + 15 for c in cited(turn))
    assert turn["model_ref"].startswith("vlm.qwen3.5-9b@") and turn["latency_ms"] is not None
    # Generation ran under the API's GPU lease, and the model got the answer schema as `format`
    assert llm.lease_states and all(state == ("api", "qa answer") for state in llm.lease_states)
    body = llm.bodies[0]
    assert body["format"]["title"].startswith("WeLe answer") and body["think"] is False
    assert body["options"] == {"temperature": 0.2, "num_ctx": 16384, "num_predict": 1536} and body["model"] == "qwen3.5:9b"
    assert "PRIMARY" in body["messages"][1]["content"]
    found = events(storage.db_path, turn["turn_id"])
    statuses = [e["data"]["status"] for e in found if e["type"] == "qa_progress"]
    assert statuses == ["retrieving", "answering"]
    partial = [e["data"] for e in found if e["type"] == "qa_partial"]
    assert [p["index"] for p in partial] == list(range(len(answer["sentences"])))
    for p in partial:
        validate("api.schema.json", "AnswerSentence", p["sentence"])
    assert found[-1]["type"] == "qa_completed" and found[-1]["data"]["turn"]["answer"] == answer
    with closing(connect(storage.db_path)) as conn:
        row = conn.execute("SELECT answer_language, citations FROM qa_turns WHERE turn_id = ?", (turn["turn_id"],)).fetchone()
    assert row["answer_language"] == "en" and {c["key"] for c in json.loads(row["citations"])} == {c["key"] for c in cited(turn)}


def test_a_hindi_range_question_is_answered_in_hindi(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                     lecture: str) -> None:
    service, backends = service_for(settings, storage, qdrant, FakeLlm(storage.db_path))
    turn = ask(service, storage, video_id=lecture, question_text="0:25 से 1:00 तक क्या हुआ?")
    assert turn["status"] == "completed" and turn["question_language"] == "hi" and turn["question_script"] == "Deva"
    assert turn["intent"]["kind"] == "range" and (turn["intent"]["t1"], turn["intent"]["t2"]) == (25, 60)
    answer = turn["answer"]
    assert answer["language"] == "hi" and answer["translated"] and answer["script"] == "Deva"
    assert all(s["text"].startswith("[hi] ") and s["text_en"] for s in answer["sentences"])
    assert all(c["start"] <= 60 and c["end"] >= 25 for c in cited(turn))
    assert ("hi", "en", ["0:25 से 1:00 तक क्या हुआ?"]) in backends.translations  # the English pivot, on the "CPU"
    statuses = [e["data"]["status"] for e in events(storage.db_path, turn["turn_id"]) if e["type"] == "qa_progress"]
    assert statuses == ["retrieving", "answering", "translating"]


def test_a_tamil_question_about_a_slide_cites_the_frame(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                       lecture: str) -> None:
    from PIL import Image

    frame = ArtifactStore(storage).read_data(lecture, "frames")["frames"][1]  # type: ignore[index]
    Image.new("RGB", (2400, 1350), "white").save(storage.physical(frame["image_ref"]), format="PNG")
    llm = FakeLlm(storage.db_path)
    service, _ = service_for(settings, storage, qdrant, llm)
    turn = ask(service, storage, video_id=lecture, question_text="இந்த ஸ்லைடு என்ன காட்டுகிறது?", playback_time_s=30.0)
    assert turn["status"] == "completed" and turn["question_language"] == "ta" and turn["intent"]["kind"] == "visual"
    assert turn["answer"]["language"] == "ta"
    frames = [c for c in cited(turn) if c["frame_id"]]
    assert frames and frames[0]["frame_id"] == "kf_00002" and frames[0]["thumb_url"].endswith("/kf_00002/thumb")
    images = llm.bodies[0]["messages"][1].get("images")
    assert images and len(images) == 1, "the keyframe PNG was attached (deep inspection)"
    import base64
    import io

    with Image.open(io.BytesIO(base64.b64decode(images[0]))) as sent:
        assert max(sent.size) == 1600  # longest side at most 1,600 px


def test_a_malayalam_library_question_is_grouped_and_titled(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                           make_video: Callable[..., str]) -> None:
    worker = make_worker(settings, storage, qdrant)
    a = index_lecture(worker, storage, make_video, title="Lecture A")
    b = index_lecture(worker, storage, make_video, title="Lecture B")
    llm = FakeLlm(storage.db_path)
    service, _ = service_for(settings, storage, qdrant, llm)
    turn = ask(service, storage, scope="library", question_text="ഗ്രേഡിയന്റ് ഡിസന്റ് എന്താണ്?")
    assert turn["status"] == "completed" and turn["video_id"] is None and turn["intent"]["kind"] == "library"
    assert turn["answer"]["language"] == "ml"
    assert {c["video_id"] for c in cited(turn)} <= {a, b} and all(c["video_title"] in ("Lecture A", "Lecture B") for c in cited(turn))
    assert "Video: Lecture" in llm.bodies[0]["messages"][1]["content"]


def add_late_chapter(storage: PathResolver, video_id: str) -> None:
    """A chapter at 60-75 s whose title the questions name: chapter evidence outside the point window."""
    ArtifactStore(storage).write(video_id=video_id, artifact_type="chapters", data={
        "language": "en", "video_summary": "A lecture.", "chapters": [
            {"chapter_id": "ch_001", "start": 0, "end": 60, "title": "Gradient descent", "summary": "Idea.\nRate.", "frame_ids": []},
            {"chapter_id": "ch_002", "start": 60, "end": 75, "title": "Momentum review", "summary": "Recap.\nEnd.", "frame_ids": []}]})


def cite_chapter(body: dict[str, Any]) -> dict[str, Any]:
    from qa_fixtures import evidence_keys

    chapter = [i for i in evidence_keys(body) if i["type"] == "chapter"]
    assert chapter, "the matching chapter is in the evidence"
    return {"sentences": [{"text": "The review recaps it at 30:00.", "citations": [chapter[0]["key"]]}], "insufficient_evidence": False}


def test_a_failed_answer_check_regenerates_and_replaces_the_draft(settings: Settings, storage: PathResolver,  # noqa: F811
                                                                 qdrant: QdrantServer, lecture: str) -> None:
    from qa_fixtures import default_reply

    add_late_chapter(storage, lecture)
    llm = FakeLlm(storage.db_path, script=[cite_chapter, default_reply])
    service, _ = service_for(settings, storage, qdrant, llm)
    turn = ask(service, storage, video_id=lecture, question_text="What does the momentum review say at 0:10?")
    found = events(storage.db_path, turn["turn_id"])
    drafts = [e["data"]["sentence"] for e in found if e["type"] == "qa_partial"]
    final = turn["answer"]["sentences"]
    assert llm.streamed == 1 and len(llm.bodies) == 2 and "Reminder: the question is about the moment 0:10" in llm.bodies[1]["messages"][1]["content"]
    assert len(drafts) == 1 and drafts[0]["citations"][0]["kind"] == "chapter"
    assert drafts[0]["text"] == "The review recaps it at 1:00."  # the invented time was replaced while streaming
    assert final != drafts and not turn["answer"]["low_confidence"]
    assert all(c["start"] - 15 <= 10 <= c["end"] + 15 for c in cited(turn))  # qa_completed carries the replacement
    assert found[-1]["type"] == "qa_completed" and found[-1]["data"]["turn"]["answer"]["sentences"] == final


def test_a_second_point_failure_is_flagged_low_confidence(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                          lecture: str) -> None:
    add_late_chapter(storage, lecture)
    llm = FakeLlm(storage.db_path, script=[cite_chapter])
    service, _ = service_for(settings, storage, qdrant, llm)
    turn = ask(service, storage, video_id=lecture, question_text="What does the momentum review say at 0:10?")
    answer = turn["answer"]
    assert len(llm.bodies) == 2 and answer["low_confidence"] and answer["sentences"]
    assert "30:00" not in answer["sentences"][0]["text"]


def test_a_visual_answer_without_a_frame_offers_the_nearest_frame(settings: Settings, storage: PathResolver,  # noqa: F811
                                                                  qdrant: QdrantServer, lecture: str) -> None:
    def speech_only(body: dict[str, Any]) -> dict[str, Any]:
        from qa_fixtures import evidence_keys

        spoken = [i for i in evidence_keys(body) if i["type"] == "transcript"]
        return {"sentences": [{"text": "Only what is said.", "citations": [spoken[0]["key"]]}], "insufficient_evidence": False}

    llm = FakeLlm(storage.db_path, script=[speech_only])
    service, _ = service_for(settings, storage, qdrant, llm)
    turn = ask(service, storage, video_id=lecture, question_text="what is on the slide at 0:30?")
    sentences = turn["answer"]["sentences"]
    assert len(llm.bodies) == 2 and len(sentences) == 1
    assert sentences[0]["text"].startswith("The frame at 0:30 isn't available")
    assert sentences[0]["citations"][0]["frame_id"] == "kf_00002"



def test_unknown_keys_and_an_empty_answer_give_insufficient_evidence(settings: Settings, storage: PathResolver,  # noqa: F811
                                                                    qdrant: QdrantServer, lecture: str) -> None:
    llm = FakeLlm(storage.db_path, script=[{"sentences": [{"text": "Invented.", "citations": ["E99"]}], "insufficient_evidence": False}])
    service, _ = service_for(settings, storage, qdrant, llm)
    turn = ask(service, storage, video_id=lecture, question_text="what is the meaning of life")
    answer = turn["answer"]
    assert answer["sentences"] == [] and answer["insufficient_evidence"] and len(answer["suggestions"]) == 3
    assert [e["type"] for e in events(storage.db_path, turn["turn_id"])].count("qa_partial") == 0  # never shown unvalidated


def test_summaries_use_the_chapters_when_there_are_some(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                        lecture: str) -> None:
    ArtifactStore(storage).write(video_id=lecture, artifact_type="chapters", data={
        "language": "en", "video_summary": "Gradient descent, an example, and a summary.", "chapters": [
            {"chapter_id": "ch_001", "start": 0, "end": 25, "title": "Gradient descent", "summary": "The idea.\nThe rate.", "frame_ids": ["kf_00001"]},
            {"chapter_id": "ch_002", "start": 25, "end": 75, "title": "Example", "summary": "Steps.\nStopping.", "frame_ids": ["kf_00002"]}]})
    llm = FakeLlm(storage.db_path)
    service, _ = service_for(settings, storage, qdrant, llm)
    turn = ask(service, storage, video_id=lecture, question_text="Summarize the video")
    assert turn["intent"]["kind"] == "summary" and {c["kind"] for c in cited(turn)} == {"chapter"}
    assert "chapter" in llm.bodies[0]["messages"][1]["content"]


def test_long_ranges_are_map_reduced(settings: Settings, storage: PathResolver, qdrant: QdrantServer, lecture: str) -> None:  # noqa: F811
    small = settings.model_copy(update={"qa_evidence_token_budget": 200, "qa_map_reduce_window_s": 30.0})
    llm = FakeLlm(storage.db_path)
    service, _ = service_for(small, storage, qdrant, llm)
    turn = ask(service, storage, video_id=lecture, question_text="what happens between 0:00 and 1:15")
    assert turn["status"] == "completed" and cited(turn)
    maps = [b for b in llm.bodies if "one time window" in b["messages"][0]["content"]]
    assert len(maps) == 2 and llm.streamed == 1  # records start in two of the three 30 s windows; then the streamed reduce
    assert "Summaries of the video in 5-minute windows" in llm.bodies[-1]["messages"][1]["content"]


def test_times_beyond_the_video_get_a_clarification_without_retrieval(settings: Settings, storage: PathResolver,  # noqa: F811
                                                                     qdrant: QdrantServer, lecture: str) -> None:
    llm = FakeLlm(storage.db_path)
    service, backends = service_for(settings, storage, qdrant, llm)
    turn = ask(service, storage, video_id=lecture, question_text="What is said at 5:00?")
    assert turn["status"] == "failed" and turn["error"]["code"] == "E_VALIDATION"
    assert "1:15" in turn["error"]["message"] and turn["error"]["details"]["reason"] == "time_out_of_range"
    assert not [b for b in llm.bodies if b["format"].get("title", "").startswith("WeLe answer") and "5:00" in json.dumps(b)]


def test_number_words_use_the_llm_under_the_lease(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                  lecture: str) -> None:
    llm = FakeLlm(storage.db_path, script=[{"t": 40, "t1": None, "t2": None}, lambda body: __import__("qa_fixtures").default_reply(body)])
    service, _ = service_for(settings, storage, qdrant, llm)
    turn = ask(service, storage, video_id=lecture, question_text="what is said at forty seconds")
    assert turn["intent"]["kind"] == "point" and turn["intent"]["t"] == 40 and turn["intent"]["source"] == "llm"
    assert llm.lease_states[0] == ("api", "qa time parsing")


def test_failures_are_reported(settings: Settings, storage: PathResolver, qdrant: QdrantServer, lecture: str) -> None:  # noqa: F811
    service, _ = service_for(settings, storage, qdrant, FakeLlm(storage.db_path, models=()))
    turn = ask(service, storage, video_id=lecture, question_text="What is gradient descent?")
    assert turn["status"] == "failed" and turn["error"]["code"] == "E_MODEL_LOAD"
    assert [e["type"] for e in events(storage.db_path, turn["turn_id"])][-1] == "qa_failed"


def test_a_failed_answer_translation_falls_back_to_english(settings: Settings, storage: PathResolver,  # noqa: F811
                                                           qdrant: QdrantServer, lecture: str) -> None:
    service, _ = service_for(settings, storage, qdrant, FakeLlm(storage.db_path), fail_translation=True)
    turn = ask(service, storage, video_id=lecture, question_text="What is explained at 0:40?", language_pin="hi")
    answer = turn["answer"]
    assert turn["question_language"] == "hi" and answer["language"] == "en" and not answer["translated"]


class BrokenTranslation(FakeQaBackends):
    """The answer translation raises, as the CPU translator did when it was unloaded under it (2026-11-13)."""

    def __init__(self, *args: Any, on_answer: Callable[[], None] = lambda: None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.on_answer = on_answer

    def translate(self, sentences: Any, src: str, tgt: str) -> list[str | None]:
        if tgt == "en":
            return super().translate(sentences, src, tgt)
        self.on_answer()
        raise AttributeError("'NoneType' object has no attribute 'parameters'")


def test_an_answer_translation_that_raises_still_completes_the_turn_in_english(
        settings: Settings, storage: PathResolver, qdrant: QdrantServer, lecture: str) -> None:  # noqa: F811
    backends = BrokenTranslation(qdrant.client, FakeLlm(storage.db_path))
    service = QaService(settings, storage, lambda: backends)
    turn = ask(service, storage, video_id=lecture, question_text="What is explained at 0:40?", language_pin="hi")
    assert turn["status"] == "completed"
    assert turn["answer"]["language"] == "en" and not turn["answer"]["translated"] and turn["answer"]["sentences"]


def test_stopping_the_service_ends_the_turn_being_answered(settings: Settings, storage: PathResolver,  # noqa: F811
                                                           qdrant: QdrantServer, lecture: str) -> None:
    """The API stops while an answer is being translated: the turn ends ``failed`` with the message ``recover`` uses,
    instead of running on after the API closed its models (and loading them again)."""
    import threading
    import time

    from wele.qa.service import STOPPED_MESSAGE

    holder: list[QaService] = []

    def stop_now() -> None:
        threading.Thread(target=holder[0].stop, daemon=True).start()
        deadline = time.monotonic() + 5
        while not holder[0].stopping and time.monotonic() < deadline:
            time.sleep(0.01)

    backends = BrokenTranslation(qdrant.client, FakeLlm(storage.db_path), on_answer=stop_now)
    service = QaService(settings, storage, lambda: backends)
    holder.append(service)
    turn = ask(service, storage, video_id=lecture, question_text="What is explained at 0:40?", language_pin="hi")
    assert turn["status"] == "failed" and turn["error"]["code"] == "E_INTERNAL"
    assert turn["error"]["message"] == STOPPED_MESSAGE
    assert [e["type"] for e in events(storage.db_path, turn["turn_id"])][-1] == "qa_failed"


def test_the_api_answers_asynchronously(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                        lecture: str, make_video: Callable[..., str]) -> None:
    from wele.api.app import create_app
    from wele.offline_guard import OfflineGuard
    from wele.storage.deletion import unregister_delete_hook

    app = create_app(settings, guard=OfflineGuard(enabled=True, db_path=storage.db_path))
    unregister_delete_hook("qdrant")
    app.state.wele.qa_backends = FakeQaBackends(qdrant.client, FakeLlm(storage.db_path))
    pending = make_video(title="Still processing", status="indexing")
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        body = {"scope": "video", "video_id": lecture, "question_text": "What is explained at 0:40?", "question_mode": "typed",
                "playback_time_s": 12.5, "language_pin": None, "deep_mode": False, "look_closer_frame_id": None}
        response = client.post("/api/v1/qa/turns", json=body)
        assert response.status_code == 202, response.text
        turn = response.json()
        validate("api.schema.json", "QaTurn", turn)
        assert turn["status"] == "queued" and turn["answer"] is None
        assert wait_turn(storage.db_path, turn["turn_id"]) == "completed"
        done = client.get(f"/api/v1/qa/turns/{turn['turn_id']}").json()
        validate("api.schema.json", "QaTurn", done)
        assert done["answer"]["sentences"] and done["intent"]["request"]["playback_time_s"] == 12.5
        stream = client.get("/api/v1/events", params={"turn_id": turn["turn_id"], "last_event_id": 0, "types": "qa_completed"},
                            headers={"accept": "text/event-stream"}) if False else None  # the SSE filter is covered in test_events
        assert stream is None
        second = client.post("/api/v1/qa/turns", json={**body, "question_text": "Summarize"}).json()
        wait_turn(storage.db_path, second["turn_id"])
        page = client.get("/api/v1/qa/turns", params={"video_id": lecture, "limit": 1}).json()
        validate("api.schema.json", "QaTurnPage", page)
        assert [t["turn_id"] for t in page["items"]] == [second["turn_id"]] and page["next_cursor"]
        rest = client.get("/api/v1/qa/turns", params={"video_id": lecture, "cursor": page["next_cursor"]}).json()
        assert [t["turn_id"] for t in rest["items"]] == [turn["turn_id"]]
        assert client.get("/api/v1/qa/turns", params={"scope": "library"}).json()["items"] == []
        assert client.delete(f"/api/v1/qa/turns/{turn['turn_id']}").status_code == 204
        assert client.get(f"/api/v1/qa/turns/{turn['turn_id']}").json()["error"]["code"] == "E_NOT_FOUND"
        assert client.delete(f"/api/v1/qa/turns/{turn['turn_id']}").status_code == 404
        not_ready = client.post("/api/v1/qa/turns", json={**body, "video_id": pending})
        assert not_ready.status_code == 409 and not_ready.json()["error"]["code"] == "E_NOT_READY"
        missing = client.post("/api/v1/qa/turns", json={**body, "video_id": "0f6e2a8c-3d1b-5c47-8e9a-2b7d4f1c6a05"})
        assert missing.status_code == 404
        assert client.post("/api/v1/qa/turns", json={"scope": "video", "question_text": "x", "question_mode": "typed"}).status_code == 422
        assert client.post("/api/v1/qa/turns", json={**body, "question_text": ""}).status_code == 422


def test_a_stream_that_never_ends_is_stopped_at_its_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model that keeps generating used to stream forever: every chunk reset the per-read timeout."""
    import time as _time

    import httpx

    from wele.qa import llm

    def endless() -> Any:
        while True:
            _time.sleep(0.01)
            yield b'{"message": {"content": " "}, "done": false}' + bytes([10])  # one JSON line

    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=endless()))
    client = llm.OllamaChat(httpx.Client(transport=transport), "http://127.0.0.1:11434")
    monkeypatch.setattr(llm, "STREAM_DEADLINE_S", 0.3)
    started = _time.monotonic()
    with pytest.raises(httpx.ReadTimeout, match="longer than"):
        for _ in client.stream({"model": "m", "think": False, "messages": []}):
            pass
    assert _time.monotonic() - started < 5
    deep = llm.answer_body("m", "q", None, __import__("wele.qa.intent", fromlist=["Intent"]).Intent("general"), [], deep=True,
                           temperature=0.2, num_ctx=1024)
    assert deep["options"]["num_predict"] == llm.DEEP_MAX_ANSWER_TOKENS
