"""The visual stages end to end on synthetic slide lectures (FFmpeg needed; OCR and the VLM are fakes):
candidates, gating, keyframes and thumbnails, OCR and descriptions under the GPU lease, the frames API,
and the I9 near-duplicate flow through the API (keep both, skip)."""

from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from test_descriptions import GOOD, MockOllama
from test_stages import FFMPEG, FFPROBE
from vision_fixtures import make_slide_video, slide

from wele.config import Settings, load_settings
from wele.contracts.validate import validate
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.vision import candidates as cand
from wele.vision import ocr as ocr_rules
from wele.vision.stages import register_visual
from wele.worker.builtin import register_builtin
from wele.worker.runner import Worker
from wele.worker.stages import StageRegistry

pytestmark = pytest.mark.skipif(FFMPEG is None or FFPROBE is None, reason="FFmpeg is not installed")

SLIDES = [(1, 20.0), (2, 25.0), (3, 30.0), (4, 15.0)]  # (slide number, seconds): a 90 s lecture (frame budget 6)


class FakeSurya:
    def __init__(self, worker: Worker, log: list[str]) -> None:
        self.worker, self.log = worker, log
        log.append("load")

    def recognize(self, images: list[Any]) -> list[list[ocr_rules.Line]]:
        assert self.worker.gpu.state().holder_kind is not None, "OCR ran without the GPU lease"
        self.log.append(f"batch:{len(images)}")
        return [[ocr_rules.Line(f"Slide text {img.width}x{img.height}", [10, 10, 300, 40], 0.93),
                 ocr_rules.Line("Point 1", [10, 60, 200, 80], 0.91)] for img in images]

    def close(self) -> None:
        self.log.append("close")


class FakeVision:
    def __init__(self, worker: Worker) -> None:
        self.worker = worker
        self.surya_log: list[str] = []
        self.ollama = MockOllama([GOOD] * 100)
        self.lease_held: list[bool] = []
        original = self.ollama.handler

        def handler(request):  # type: ignore[no-untyped-def]
            if request.url.path == "/api/chat":
                self.lease_held.append(self.worker.gpu.state().holder_kind is not None)
            return original(request)

        self.ollama.handler = handler  # type: ignore[method-assign]

    def surya_ref(self) -> str:
        return "ocr.surya@0123456789ab"

    def surya(self, device: str) -> FakeSurya:
        return FakeSurya(self.worker, self.surya_log)

    def tesseract(self) -> None:
        return None

    def vlm(self):  # type: ignore[no-untyped-def]
        return self.ollama.client()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return load_settings(env_file=None, data_root=tmp_path / "local-storage", job_heartbeat_s=1, job_lease_ttl_s=30,
                         worker_poll_interval_s=0.05, ffmpeg_path=FFMPEG, ffprobe_path=FFPROBE, dev_allow_missing_stages=True)


@pytest.fixture
def worker(settings: Settings, storage: PathResolver) -> Worker:
    registry = StageRegistry()
    register_builtin(registry)
    register_visual(registry)
    made = Worker(settings, storage, registry=registry, worker_id="worker-test", sampler=None)
    made.vision_backends = FakeVision(made)  # type: ignore[attr-defined]
    return made


@pytest.fixture(scope="module")
def lecture(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("lecture")
    return make_slide_video(folder / "lecture.mp4", [(slide(n, size=(1280, 720)), s) for n, s in SLIDES], audio=True)


@pytest.fixture(scope="module")
def reupload(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The same lecture re-encoded at another quality with a 10 s title card in front."""
    folder = tmp_path_factory.mktemp("reupload")
    card = Image.new("RGB", (1280, 720), (30, 30, 30))
    return make_slide_video(folder / "copy.mp4", [(card, 10.0)] + [(slide(n, size=(1280, 720)), s) for n, s in SLIDES], crf=33)


@pytest.fixture
def add(storage: PathResolver, make_video: Callable[..., str], make_job: Callable[..., str]) -> Callable[..., tuple[str, str]]:
    def _add(sample: Path, title: str = "lecture") -> tuple[str, str]:
        video_id = make_video(title=title)
        logical = f"local-storage/videos/{video_id}/source{sample.suffix}"
        dest = storage.physical(logical)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(sample, dest)
        with closing(connect(storage.db_path)) as conn:
            conn.execute("UPDATE videos SET original_path = ?, size_bytes = ? WHERE video_id = ?", (logical, dest.stat().st_size, video_id))
        return video_id, make_job("ingest", video_id)

    return _add


def q(storage: PathResolver, sql: str, *args: Any) -> list[sqlite3.Row]:
    with closing(connect(storage.db_path)) as conn:
        return conn.execute(sql, args).fetchall()


def artifact(storage: PathResolver, video_id: str, kind: str) -> dict[str, Any]:
    (row,) = q(storage, "SELECT path FROM stage_artifacts WHERE video_id = ? AND artifact_type = ? AND is_current = 1", video_id, kind)
    envelope = json.loads(storage.physical(row["path"]).read_text(encoding="utf-8"))
    validate("stage_artifacts.schema.json", None, envelope)
    return envelope


def run_job(worker: Worker, job_id: str) -> str:
    job = worker.lease_next_job()
    assert job is not None and job["job_id"] == job_id
    return worker.run_job(job)


def test_a_slide_lecture_yields_one_frame_per_slide_with_spans_ocr_and_descriptions(
        worker: Worker, storage: PathResolver, add: Callable[..., tuple[str, str]], lecture: Path) -> None:
    video_id, job_id = add(lecture)
    assert run_job(worker, job_id) == "succeeded"
    stages = {r["stage"]: r["status"] for r in q(storage, "SELECT stage, status FROM job_stages WHERE job_id = ?", job_id)}
    assert {s: stages[s] for s in ("frame_candidates", "frame_gating", "ocr", "visual_description")} == dict.fromkeys(
        ("frame_candidates", "frame_gating", "ocr", "visual_description"), "succeeded")

    frames = artifact(storage, video_id, "frames")["data"]
    kept = frames["frames"]
    assert len(kept) == len(SLIDES)
    starts = [0.0, 20.0, 45.0, 75.0]
    for frame, start, (_, seconds) in zip(kept, starts, SLIDES):
        assert abs(frame["span_start"] - start) <= 1.0, kept
        assert abs(frame["span_end"] - (start + seconds)) <= 1.0, kept
    assert [f["frame_id"] for f in kept] == ["kf_00001", "kf_00002", "kf_00003", "kf_00004"]
    assert frames["gating"]["interval_s"] == 2.0 and frames["gating"]["scene_detector"] == cand.SCENE_DETECTOR
    assert any(f["origin"] == "scene" for f in kept[1:])
    for frame in kept:
        with Image.open(storage.physical(frame["image_ref"])) as image:
            assert image.format == "PNG" and image.size == (1280, 720)
        with Image.open(storage.physical(frame["thumb_ref"])) as thumb:
            assert thumb.format == "WEBP" and thumb.width == 320
    assert not cand.store_dir(storage.tmp_dir, video_id).exists()  # no candidate images after gating
    assert q(storage, "SELECT frame_count FROM videos WHERE video_id = ?", video_id)[0]["frame_count"] == 4
    (fp,) = q(storage, "SELECT * FROM video_fingerprints WHERE video_id = ?", video_id)
    assert fp["interval_s"] == 10 and len(fp["hashes"]) == 16 * 9 and fp["duration_s"] == pytest.approx(90, abs=0.5)

    ocr = artifact(storage, video_id, "ocr")
    assert ocr["producer"]["model_ref"] == "ocr.surya@0123456789ab"
    assert [f["full_text"] for f in ocr["data"]["frames"]] == ["Slide text 1280x720\nPoint 1"] * 4
    assert all(f["language"] == "en" and f["engine"] == "surya" for f in ocr["data"]["frames"])
    vision: FakeVision = worker.vision_backends  # type: ignore[attr-defined]
    assert vision.surya_log == ["load", "batch:4", "close"]

    described = artifact(storage, video_id, "visual_descriptions")
    assert described["producer"]["model_ref"].startswith("vlm.qwen3.5-9b@56671c2ab938")
    assert [d["frame_id"] for d in described["data"]["frames"]] == [f["frame_id"] for f in kept]
    assert vision.lease_held == [True] * 4
    chats = vision.ollama.chats()
    assert all("Slide text 1280x720" in c["messages"][1]["content"] for c in chats)
    assert [p for p, b in vision.ollama.requests if p == "/api/generate" and b.get("keep_alive") == 0], "the VLM was not unloaded"


def test_a_rerun_of_gating_swaps_in_a_new_frame_set_and_reuses_the_rest(
        worker: Worker, storage: PathResolver, add: Callable[..., tuple[str, str]], lecture: Path) -> None:
    video_id, job_id = add(lecture)
    assert run_job(worker, job_id) == "succeeded"
    first = artifact(storage, video_id, "frames")["artifact_id"]
    from wele import jobs

    with closing(connect(storage.db_path)) as conn:
        rerun = jobs.create_rerun(conn, video_id, "frame_gating")
    assert run_job(worker, rerun) == "succeeded"
    second = artifact(storage, video_id, "frames")
    assert second["artifact_id"] != first and len(second["data"]["frames"]) == 4
    folder = storage.physical(f"local-storage/frames/{video_id}")
    assert sorted(p.name for p in folder.glob("*.png")) == sorted(Path(f["image_ref"]).name for f in second["data"]["frames"])
    assert not any(p.name.startswith("frames_old_") for p in storage.tmp_dir.iterdir())


def test_the_frames_api(api_client: TestClient, worker: Worker, storage: PathResolver, add: Callable[..., tuple[str, str]], lecture: Path) -> None:
    video_id, job_id = add(lecture)
    assert run_job(worker, job_id) == "succeeded"
    not_ready = api_client.get(f"/api/v1/videos/{video_id}/frames")
    assert not_ready.status_code == 409 and not_ready.json()["error"]["code"] == "E_NOT_READY"
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE videos SET status = 'ready' WHERE video_id = ?", (video_id,))
    body = api_client.get(f"/api/v1/videos/{video_id}/frames").json()
    validate("api.schema.json", "FrameList", body)
    assert [f["frame_id"] for f in body["frames"]] == ["kf_00001", "kf_00002", "kf_00003", "kf_00004"]
    first = body["frames"][1]
    assert first["start_hms"] == "00:00:20" and first["visual_kind"] == "slide" and first["has_ocr"] is True
    thumb = api_client.get(first["thumb_url"])
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/webp"
    assert api_client.get(first["image_url"]).headers["content-type"] == "image/png"
    detail = api_client.get(f"/api/v1/videos/{video_id}/frames/kf_00002").json()
    validate("api.schema.json", "FrameDetail", detail)
    assert detail["description_en"] == GOOD["description_en"] and detail["spoken_context_en"] is None
    assert detail["ocr"]["text"] == "Slide text 1280x720\nPoint 1" and detail["ocr"]["engine"] == "surya"
    assert api_client.get(f"/api/v1/videos/{video_id}/frames/kf_00099").status_code == 404
    assert api_client.get(f"/api/v1/videos/{video_id}/frames/nope").status_code == 404
    assert api_client.get(f"/api/v1/videos/{uuid.uuid4()}/frames").status_code == 404


def _intake(storage: PathResolver, video_id: str) -> str:
    intake_id = str(uuid.uuid4())
    with closing(connect(storage.db_path)) as conn:
        conn.execute("INSERT INTO intakes (intake_id, source_type, staging_path, state, video_id) VALUES (?, 'upload', ?, 'registered', ?)",
                     (intake_id, f"local-storage/staging/{intake_id}", video_id))
    return intake_id


def test_near_duplicate_keep_both_through_the_api(
        api_client: TestClient, worker: Worker, storage: PathResolver, add: Callable[..., tuple[str, str]], lecture: Path, reupload: Path) -> None:
    original, job = add(lecture, "Original lecture")
    assert run_job(worker, job) == "succeeded"
    copy, copy_job = add(reupload, "Re-upload")
    assert run_job(worker, copy_job) == "awaiting_input"

    (row,) = q(storage, "SELECT * FROM jobs WHERE job_id = ?", copy_job)
    assert (row["status"], row["from_stage"], row["lease_owner"]) == ("awaiting_input", "frame_gating", None)
    stages = [r["stage"] for r in q(storage, "SELECT stage FROM job_stages WHERE job_id = ?", copy_job)]
    assert "frame_gating" not in stages and "ocr" not in stages  # no GPU work before the decision
    events = {r["event_type"]: json.loads(r["data"]) for r in q(storage, "SELECT * FROM job_events WHERE job_id = ?", copy_job)}
    assert events["near_duplicate_detected"]["matched_video_id"] == original
    assert events["near_duplicate_detected"]["similarity"] >= 0.9
    assert "awaiting_input" in events

    summary = api_client.get(f"/api/v1/videos/{copy}").json()["video"]
    assert summary["needs_input"]["matched_video_id"] == original and summary["needs_input"]["matched_title"] == "Original lecture"
    response = api_client.post(f"/api/v1/videos/{copy}/near-duplicate", json={"decision": "keep_both"})
    assert response.status_code == 200
    validate("api.schema.json", "VideoSummary", response.json())
    assert run_job(worker, copy_job) == "succeeded"
    stages = [r["stage"] for r in q(storage, "SELECT stage FROM job_stages WHERE job_id = ? AND status = 'succeeded'", copy_job)]
    assert stages.count("frame_candidates") == 1 and "frame_gating" in stages and "visual_description" in stages
    assert len(artifact(storage, copy, "frames")["data"]["frames"]) == 5  # the title card is a frame of its own
    assert not cand.store_dir(storage.tmp_dir, copy).exists()


def test_near_duplicate_skip_deletes_the_copy_and_links_its_intake(
        api_client: TestClient, worker: Worker, storage: PathResolver, add: Callable[..., tuple[str, str]], lecture: Path, reupload: Path) -> None:
    original, job = add(lecture, "Original lecture")
    assert run_job(worker, job) == "succeeded"
    copy, copy_job = add(reupload, "Re-upload")
    intake_id = _intake(storage, copy)
    assert run_job(worker, copy_job) == "awaiting_input"
    storage.empty_tmp()  # a worker restart while waiting empties tmp/
    response = api_client.post(f"/api/v1/videos/{copy}/near-duplicate", json={"decision": "skip"})
    assert response.status_code == 204
    assert not q(storage, "SELECT 1 FROM videos WHERE video_id = ?", copy)
    assert not storage.physical(f"local-storage/videos/{copy}").exists()
    (intake,) = q(storage, "SELECT state, video_id FROM intakes WHERE intake_id = ?", intake_id)
    assert (intake["state"], intake["video_id"]) == ("duplicate", original)
    assert api_client.post(f"/api/v1/videos/{original}/near-duplicate", json={"decision": "skip"}).status_code == 409


def test_gating_rebuilds_missing_candidates_after_a_restart(
        api_client: TestClient, worker: Worker, storage: PathResolver, add: Callable[..., tuple[str, str]], lecture: Path, reupload: Path) -> None:
    original, job = add(lecture, "Original lecture")
    assert run_job(worker, job) == "succeeded"
    copy, copy_job = add(reupload, "Re-upload")
    assert run_job(worker, copy_job) == "awaiting_input"
    storage.empty_tmp()
    assert api_client.post(f"/api/v1/videos/{copy}/near-duplicate", json={"decision": "keep_both"}).status_code == 200
    assert run_job(worker, copy_job) == "succeeded"
    assert len(artifact(storage, copy, "frames")["data"]["frames"]) == 5


def test_a_rerun_from_frame_candidates_does_not_ask_again(
        worker: Worker, storage: PathResolver, add: Callable[..., tuple[str, str]], lecture: Path) -> None:
    first, job = add(lecture, "Original lecture")
    assert run_job(worker, job) == "succeeded"
    second, job2 = add(lecture, "Second copy")  # same bytes would be caught by SHA-256; here the row is forced
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE jobs SET params = ? WHERE job_id = ?", (json.dumps({"near_duplicate_decision": "keep_both"}), job2))
    assert run_job(worker, job2) == "succeeded"
    from wele import jobs

    with closing(connect(storage.db_path)) as conn:
        rerun = jobs.create_rerun(conn, second, "frame_candidates")
    assert run_job(worker, rerun) == "succeeded"
