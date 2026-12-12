"""Chapters (I15): the chaptering stage after vector_upsert, its schema-valid artifact, the warning
on failure, and ``GET /videos/{id}/chapters`` with translations cached as variants."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from qa_fixtures import DIGEST, FakeLlm, FakeQaBackends, index_lecture, make_worker
from qdrant_fixtures import QdrantServer, qdrant, qdrant_server  # noqa: F401  (fixtures)

from wele.config import Settings, load_settings
from wele.contracts.validate import validate
from wele.qa.chapters import assemble, make_windows
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.vision.describe import OllamaUnavailable, VlmModel


@pytest.fixture
def settings(tmp_path: Path, qdrant: QdrantServer) -> Settings:  # noqa: F811
    return load_settings(env_file=None, data_root=tmp_path / "local-storage", job_heartbeat_s=1, job_lease_ttl_s=30,
                         worker_poll_interval_s=0.05, dev_allow_missing_stages=True, qdrant_url=qdrant.url)


class FakeChapterVlm:
    def __init__(self, worker: Any = None, *, down: bool = False) -> None:
        self.worker, self.down = worker, down
        self.bodies: list[dict[str, Any]] = []
        self.leased: list[bool] = []
        self.loaded = 0

    def find(self, name: str) -> VlmModel | None:
        if self.down:
            raise OllamaUnavailable("Ollama is not reachable")
        return VlmModel(name, DIGEST)

    def load(self, name: str) -> None:
        self.loaded += 1

    def unload(self, name: str) -> None:
        pass

    def chat(self, body: dict[str, Any]) -> str:
        self.bodies.append(body)
        if self.worker is not None:
            self.leased.append(self.worker.gpu.state().holder_kind == "worker")
        if "video_summary" in body["format"]["properties"]:
            return json.dumps({"video_summary": "An introduction to gradient descent, a worked example and a summary."})
        return json.dumps({"chapters": [
            {"start": 0, "title": "Gradient descent", "summary": "What gradient descent is.\nWhy the learning rate matters."},
            {"start": 26.0, "title": "A worked example " + "x" * 90, "summary": "An example in Hindi.\nSmall steps downhill."},
            {"start": 61, "title": "Summary", "summary": "The recap.\nThanks."},
            {"start": 70, "title": "Too short", "summary": "Bye.\nEnd."}]})


class FakeVision:
    def __init__(self, vlm: FakeChapterVlm) -> None:
        self._vlm = vlm

    def vlm(self) -> FakeChapterVlm:
        return self._vlm


def chaptered(settings: Settings, storage: PathResolver, qdrant: QdrantServer, make_video: Callable[..., str],  # noqa: F811
              vlm: FakeChapterVlm) -> tuple[str, Any]:
    worker = make_worker(settings, storage, qdrant, chaptering=True, vision=FakeVision(vlm))
    vlm.worker = worker
    return index_lecture(worker, storage, make_video), worker


def stages(storage: PathResolver, video_id: str) -> list[tuple[str, str]]:
    with closing(connect(storage.db_path)) as conn:
        return [(r["stage"], r["status"]) for r in conn.execute("SELECT stage, status FROM job_stages WHERE video_id = ? ORDER BY rowid", (video_id,))]


def test_chapters_appear_after_the_video_is_ready(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                   make_video: Callable[..., str]) -> None:
    vlm = FakeChapterVlm()
    video_id, _ = chaptered(settings, storage, qdrant, make_video, vlm)
    assert stages(storage, video_id)[-2:] == [("vector_upsert", "succeeded"), ("chaptering", "succeeded")]
    info = ArtifactStore(storage).current(video_id, "chapters")
    assert info is not None
    envelope = ArtifactStore(storage).read(info)
    validate("stage_artifacts.schema.json", None, envelope)  # the artifact validates against its schema
    data = envelope["data"]
    assert data["language"] == "en" and data["video_summary"].startswith("An introduction")
    chapters = data["chapters"]
    assert [c["chapter_id"] for c in chapters] == ["ch_001", "ch_002", "ch_003"]
    assert [(c["start"], c["end"]) for c in chapters] == [(0.0, 25.0), (25.0, 60.0), (60.0, 75.0)]  # snapped to slide changes
    assert len(chapters[1]["title"]) == 80 and chapters[0]["summary"].count("\n") == 1
    assert [c["frame_ids"] for c in chapters] == [["kf_00001"], ["kf_00002"], ["kf_00003"]]
    assert all(vlm.leased) and len(vlm.bodies) == 2  # one 10-minute window + the whole-video summary, under the lease
    window = vlm.bodies[0]
    assert window["think"] is False and window["format"]["required"] == ["chapters"]
    assert "Candidate start times in seconds: 0.0" in window["messages"][1]["content"] and "Slide kf_00002" in window["messages"][1]["content"]
    with closing(connect(storage.db_path)) as conn:
        assert conn.execute("SELECT status FROM videos WHERE video_id = ?", (video_id,)).fetchone()["status"] == "ready"


def test_a_chaptering_failure_only_warns(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                         make_video: Callable[..., str]) -> None:
    video_id, _ = chaptered(settings, storage, qdrant, make_video, FakeChapterVlm(down=True))
    assert stages(storage, video_id)[-1] == ("chaptering", "succeeded")
    with closing(connect(storage.db_path)) as conn:
        warning = conn.execute("SELECT data FROM job_events WHERE video_id = ? AND stage = 'chaptering' AND level = 'warning'",
                               (video_id,)).fetchone()
        assert json.loads(warning["data"])["code"] == "W_CHAPTERS_FAILED"
        assert conn.execute("SELECT j.status FROM jobs j WHERE j.video_id = ?", (video_id,)).fetchone()["status"] == "succeeded"
    assert ArtifactStore(storage).current(video_id, "chapters") is None


def test_windows_and_assembly_rules() -> None:
    records = [{"content_type": "audio_transcript", "start_timestamp": t, "end_timestamp": t + 30, "content_text": f"hindi {t}",
                "content_text_en": f"english {t}"} for t in range(0, 1500, 60)]
    windows = make_windows(records, [0.0, 300.0, 700.0], 1500.0)
    assert [(w.start, w.end) for w in windows] == [(0, 600), (600, 1200), (1200, 1500)]
    assert windows[1].candidates == [600, 700.0] and windows[0].lines[0].endswith("english 0")
    chapters = assemble([{"start": 10, "title": "A", "summary": "a\nb\nc"}, {"start": 690, "title": "B", "summary": "x"},
                         {"start": 700, "title": "C", "summary": "y"}, {"start": 1300, "title": "b", "summary": "z"}],
                        [0.0, 300.0, 700.0], 1500.0, [{"frame_id": "kf_00001", "span_start": 0.0}, {"frame_id": "kf_00002", "span_start": 700.0}])
    # B snaps to the slide change at 700; C starts < 20 s later and is dropped; "b" repeats B's title and merges
    assert [(c["title"], c["start"], c["end"]) for c in chapters] == [("A", 0.0, 700.0), ("B", 700.0, 1500.0)]
    assert chapters[0]["summary"] == "a\nb c" and chapters[1]["frame_ids"] == ["kf_00002"]


def test_the_chapters_endpoint_translates_once_and_caches(settings: Settings, storage: PathResolver, qdrant: QdrantServer,  # noqa: F811
                                                          make_video: Callable[..., str]) -> None:
    from wele.api.app import create_app
    from wele.offline_guard import OfflineGuard
    from wele.storage.deletion import unregister_delete_hook

    video_id, _ = chaptered(settings, storage, qdrant, make_video, FakeChapterVlm())
    plain = index_lecture(make_worker(settings, storage, qdrant), storage, make_video)  # chaptering not registered: skipped
    app = create_app(settings, guard=OfflineGuard(enabled=True, db_path=storage.db_path))
    unregister_delete_hook("qdrant")
    backends = FakeQaBackends(qdrant.client, FakeLlm())
    app.state.wele.qa_backends = backends
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        english = client.get(f"/api/v1/videos/{video_id}/chapters").json()
        validate("api.schema.json", "Chapters", english)
        assert english["language"] == "en" and english["chapters"][1]["start_hms"] == "00:00:25"
        hindi = client.get(f"/api/v1/videos/{video_id}/chapters", params={"lang": "hi"}).json()
        validate("api.schema.json", "Chapters", hindi)
        assert hindi["language"] == "hi" and hindi["video_summary"].startswith("[hi] ")
        assert hindi["chapters"][0]["title"] == "[hi] Gradient descent" and hindi["chapters"][0]["summary"].count("\n") == 1
        assert [c["start"] for c in hindi["chapters"]] == [c["start"] for c in english["chapters"]]
        calls = len(backends.translations)
        assert client.get(f"/api/v1/videos/{video_id}/chapters", params={"lang": "hi"}).json() == hindi
        assert len(backends.translations) == calls  # cached as the chapters variant
        assert ArtifactStore(storage).current(video_id, "chapters", "hi") is not None
        failed = client.get(f"/api/v1/videos/{plain}/chapters")
        assert failed.status_code == 409 and failed.json()["error"]["details"]["chapters_status"] == "failed"
        assert client.get(f"/api/v1/videos/{video_id}/chapters", params={"lang": "fr"}).status_code == 422
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE videos SET status = 'indexing' WHERE video_id = ?", (video_id,))
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        assert client.get(f"/api/v1/videos/{video_id}/chapters").json()["error"]["code"] == "E_NOT_READY"


def test_pending_chapters_answer_409_pending(storage: PathResolver, make_video: Callable[..., str]) -> None:
    from wele.qa.chapters import chapters_status

    video_id = make_video(status="ready")
    assert chapters_status(storage.db_path, video_id) == "pending"


def test_chapter_requests_cap_the_output_length() -> None:
    """Without a cap the model sometimes keeps adding chapters until Ollama answers 500."""
    from wele.qa.chapters import SUMMARY_MAX_TOKENS, WINDOW_MAX_TOKENS, Window, summary_body, window_body

    window = window_body("qwen3.5:9b", Window(0.0, 600.0, ["[00:00:00–00:00:10] hello"], [0.0]))
    summary = summary_body("qwen3.5:9b", [{"start": 0.0, "title": "Intro", "summary": "a\nb"}])
    assert window["options"]["num_predict"] == WINDOW_MAX_TOKENS == 1024
    assert summary["options"]["num_predict"] == SUMMARY_MAX_TOKENS == 512


def test_a_reply_cut_off_mid_json_keeps_its_complete_chapters() -> None:
    """Real-media acceptance (2026-11-13): on an 8-minute lecture the model thought aloud inside a summary until its
    reply was cut off, and the lecture got no chapters. The summary is now capped by the schema, and a cut-off reply
    keeps the chapters it finished."""
    from wele.qa import chapters as ch

    assert ch.WINDOW_SCHEMA["properties"]["chapters"]["items"]["properties"]["summary"]["maxLength"] == ch.SUMMARY_MAX
    whole = (r'{"chapters": [{"start": 0, "title": "Features of C", "summary": "What C offers.\nIt is small and fast."},'
             r' {"start": 150.5, "title": "Portability", "summary": "Programs run on other machines.\nLittle change is needed."},'
             r' {"start": 300, "title": "Pointers", "summary": "Wait, that is too long for one chapter if I follow')
    parsed = ch._parse_window(whole)
    assert parsed is not None and [c["title"] for c in parsed["chapters"]] == ["Features of C", "Portability"]
    assert ch._parse_window('{"chapters": [{"start": 0, "title": "A", "summ') is None
    assert ch._parse_window("no json at all") is None
    full = r'{"chapters": [{"start": 0, "title": "A", "summary": "x\ny"}]}'
    assert ch._parse_window(full) == {"chapters": [{"start": 0, "title": "A", "summary": "x\ny"}]}


def test_a_chapter_in_the_last_seconds_joins_the_one_before() -> None:
    from wele.qa import chapters as ch

    proposed = [{"start": 0, "title": "Intro", "summary": "a\nb"}, {"start": 480, "title": "Modules", "summary": "c\nd"},
                {"start": 511, "title": "Case sensitivity", "summary": "e\nf"}]
    out = ch.assemble(proposed, [], 514.6, [])
    assert [c["title"] for c in out] == ["Intro", "Modules"] and out[-1]["end"] == 514.6
    assert [c["title"] for c in ch.assemble(proposed[2:], [], 514.6, [])] == ["Case sensitivity"]  # never the only chapter
