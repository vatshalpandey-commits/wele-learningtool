"""One live run: the fixture lecture indexed with the real IndicTrans2 and BGE-M3, then questions answered
with the real CPU models and ``qwen3.5:9b`` in the local Ollama. Skipped when Ollama, Qdrant or a model is missing."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import pytest
from indexing_fixtures import seed_lecture
from qdrant_fixtures import QdrantServer, qdrant, qdrant_server  # noqa: F401  (fixtures)

from wele import jobs
from wele.asr.guards import dominant_script
from wele.config import Settings, load_settings
from wele.contracts.validate import validate
from wele.qa.backends import DefaultQaBackends
from wele.qa.service import QaService, create_turn, turn_dict
from wele.storage import app_settings
from wele.storage.db import connect, transaction
from wele.storage.paths import PathResolver

MODELS = ("embed.bge-m3", "mt.indictrans2-indic-en", "mt.indictrans2-en-indic", "rerank.bge-reranker-v2-m3")


def _services_or_skip(settings: Settings) -> None:
    from wele.asr.engines import ModelMissing, resolve_local

    try:
        tags = httpx.get(f"{settings.ollama_url}/api/tags", timeout=2.0).json()
    except (httpx.HTTPError, ValueError):
        pytest.skip("Ollama is not running")
    if not any(m.get("name", "").startswith("qwen3.5:9b") for m in tags.get("models", [])):
        pytest.skip("qwen3.5:9b is not pulled")
    for key in MODELS:
        try:
            resolve_local(key, settings)
        except ModelMissing:
            pytest.skip(f"{key} is not downloaded")
    try:
        import torch

        if not torch.cuda.is_available():
            pytest.skip("No CUDA GPU for indexing")
    except ImportError:
        pytest.skip("torch is missing")


@pytest.fixture
def settings(tmp_path: Path, qdrant: QdrantServer) -> Settings:  # noqa: F811
    return load_settings(env_file=None, data_root=tmp_path / "local-storage", job_heartbeat_s=1, job_lease_ttl_s=120,
                         worker_poll_interval_s=0.05, dev_allow_missing_stages=True, qdrant_url=qdrant.url)


def ask(service: QaService, storage: PathResolver, **body: Any) -> dict[str, Any]:
    with closing(connect(storage.db_path)) as conn:
        with transaction(conn):
            turn_id = create_turn(conn, {"scope": "video", "question_mode": "typed", **body})
    service.run_turn(turn_id)
    with closing(connect(storage.db_path)) as conn:
        turn = turn_dict(conn, conn.execute("SELECT * FROM qa_turns WHERE turn_id = ?", (turn_id,)).fetchone())
    validate("api.schema.json", "QaTurn", turn)
    return turn


def test_live_questions_get_grounded_answers(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                             make_video: Callable[..., str]) -> None:
    _services_or_skip(settings)
    from wele.vectordb.register import register_indexing
    from wele.worker.runner import Worker
    from wele.worker.stages import StageRegistry

    registry = StageRegistry()
    register_indexing(registry)
    from wele.qa.chapters import register_chaptering

    register_chaptering(registry)
    worker = Worker(settings, storage, registry=registry, worker_id="worker-live", sampler=None)
    video_id = make_video(title="Gradient descent")
    seed_lecture(storage, video_id)
    with closing(connect(storage.db_path)) as conn:
        job_id = jobs.create_rerun(conn, video_id, "pivot_translation")
    job = worker.lease_next_job()
    assert job is not None and job["job_id"] == job_id and worker.run_job(job) == "succeeded"
    from wele.storage.artifacts import ArtifactStore

    chapters = ArtifactStore(storage).read_data(video_id, "chapters")  # chapters after Ready, from the real model
    assert chapters is not None and chapters["chapters"] and chapters["video_summary"]
    print("LIVE chapters:", [(c["start"], c["title"]) for c in chapters["chapters"]], chapters["video_summary"][:160])

    with closing(connect(storage.db_path)) as conn:
        app_settings.set_values(conn, {"rerank_enabled": True})
    service = QaService(settings, storage, lambda: DefaultQaBackends(settings))
    try:
        point = ask(service, storage, video_id=video_id, question_text="What is said about the learning rate at 0:22?")
        assert point["status"] == "completed", point["error"]
        assert point["answer"]["sentences"], point["answer"]
        assert any(c["start"] - 15 <= 22 <= c["end"] + 15 for s in point["answer"]["sentences"] for c in s["citations"])
        assert point["model_ref"].startswith("vlm.qwen3.5-9b@")

        hindi = ask(service, storage, video_id=video_id, question_text="0:25 से 1:00 तक क्या समझाया गया?")
        assert hindi["status"] == "completed", hindi["error"]
        assert hindi["question_language"] == "hi" and hindi["intent"]["kind"] == "range"
        answer = hindi["answer"]
        assert answer["sentences"] and all(c["start"] <= 60 and c["end"] >= 25 for s in answer["sentences"] for c in s["citations"])
        if answer["translated"]:
            assert all(dominant_script(s["text"]) == "Deva" for s in answer["sentences"])
        slide = ask(service, storage, video_id=video_id, question_text="இந்த ஸ்லைடு என்ன காட்டுகிறது?", playback_time_s=30.0)
        assert slide["status"] == "completed", slide["error"]
        assert slide["intent"]["kind"] == "visual" and slide["question_language"] == "ta"
        frames = [c for s in slide["answer"]["sentences"] for c in s["citations"] if c["frame_id"]]
        assert frames and frames[0]["frame_id"] == "kf_00002"
        library = ask(service, storage, scope="library", question_text="ഗ്രേഡിയന്റ് ഡിസന്റിൽ ലേണിംഗ് റേറ്റ് എന്താണ്?")
        assert library["status"] == "completed", library["error"]
        assert library["answer"]["sentences"] and library["question_language"] == "ml"
        assert all(c["video_title"] == "Gradient descent" for s in library["answer"]["sentences"] for c in s["citations"])
        print("LIVE slide:", [(s["text"], s["text_en"]) for s in slide["answer"]["sentences"]])
        print("LIVE library:", [(s["text"], s["text_en"]) for s in library["answer"]["sentences"]])
        print("\nLIVE point:", [s["text"] for s in point["answer"]["sentences"]])
        print("LIVE hindi:", [(s["text"], s["text_en"]) for s in answer["sentences"]], "translated:", answer["translated"])
    finally:
        service.stop()
