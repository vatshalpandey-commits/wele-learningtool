from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from wele.config import Settings, load_settings
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.timeutil import to_iso
from wele.worker.gpu_lease import GpuLease
from wele.worker.runner import Worker
from wele.worker.stages import (
    GPU_STAGES,
    INGEST_STAGES,
    JobLeaseLost,
    StageContext,
    StageError,
    StageRegistry,
    StopRequested,
    pipeline_for,
    valid_stage_names,
)


@pytest.fixture
def registry() -> StageRegistry:
    return StageRegistry()


@pytest.fixture
def worker_settings(tmp_path: Path) -> Settings:
    return load_settings(
        env_file=None, data_root=tmp_path / "local-storage", job_heartbeat_s=1, job_lease_ttl_s=3,
        worker_poll_interval_s=0.05, gpu_lease_timeout_worker_s=1,
    )


@pytest.fixture
def make_worker(worker_settings: Settings, storage: PathResolver, registry: StageRegistry) -> Callable[..., Worker]:
    def make(**changes: object) -> Worker:
        settings = worker_settings.model_copy(update=changes) if changes else worker_settings
        return Worker(settings, storage, registry=registry, worker_id="worker-test")

    return make


def rows(storage: PathResolver, sql: str, *params: object) -> list[sqlite3.Row]:
    with closing(connect(storage.db_path)) as conn:
        return conn.execute(sql, params).fetchall()


def job_row(storage: PathResolver, job_id: str) -> sqlite3.Row:
    return rows(storage, "SELECT * FROM jobs WHERE job_id = ?", job_id)[0]


def stage_rows(storage: PathResolver, job_id: str) -> dict[str, sqlite3.Row]:
    result = rows(storage, "SELECT * FROM job_stages WHERE job_id = ? ORDER BY started_at, rowid", job_id)
    return {r["stage"]: r for r in result}


def events(storage: PathResolver, job_id: str | None = None) -> list[sqlite3.Row]:
    if job_id is None:
        return rows(storage, "SELECT * FROM job_events ORDER BY event_id")
    return rows(storage, "SELECT * FROM job_events WHERE job_id = ? ORDER BY event_id", job_id)


def noop(ctx: StageContext) -> None:
    return None


def register_all(registry: StageRegistry, names: tuple[str, ...] = INGEST_STAGES, fn: Callable[[StageContext], None] = noop) -> None:
    for name in names:
        registry.register(name, fn)


# Pipelines and the registry -------------------------------------------------------------------------------

def test_the_ingest_pipeline_follows_the_schema_table() -> None:
    assert INGEST_STAGES == (
        "probe", "playback_proxy", "audio_extract", "frame_candidates", "frame_gating", "vad_lid", "asr", "ocr",
        "visual_description", "pivot_translation", "chunking", "embedding", "vector_upsert", "chaptering",
    )
    assert set(INGEST_STAGES) <= set(valid_stage_names()) and len(valid_stage_names()) == 20
    assert GPU_STAGES <= set(valid_stage_names())
    assert {"vad_lid", "asr", "ocr", "visual_description", "pivot_translation", "embedding"} <= GPU_STAGES
    assert not ({"probe", "playback_proxy", "audio_extract", "frame_candidates", "frame_gating", "chunking", "vector_upsert"} & GPU_STAGES)


def test_pipeline_for_each_job_type() -> None:
    assert pipeline_for("ingest") == list(INGEST_STAGES)
    assert pipeline_for("ingest", "chunking") == ["chunking", "embedding", "vector_upsert", "chaptering"]
    assert pipeline_for("rerun_stage", "pivot_translation")[0] == "pivot_translation"
    assert pipeline_for("reindex") == ["embedding", "vector_upsert"]
    assert pipeline_for("youtube_fetch") == ["download"]
    assert pipeline_for("translate_transcript") == ["translate_transcript"]
    assert pipeline_for("model_setup") == ["model_download"] and pipeline_for("backup") == ["backup"]
    assert pipeline_for("bundle_export") == ["bundle_export"] and pipeline_for("bundle_import") == ["bundle_import"]
    assert pipeline_for("storage_reclaim") == []
    with pytest.raises(ValueError, match="cannot start at stage 'download'"):
        pipeline_for("ingest", "download")
    with pytest.raises(ValueError, match="Unknown job type"):
        pipeline_for("transcode")


def test_stages_register_by_name_and_only_once(registry: StageRegistry) -> None:
    registry.register("probe", noop)

    @registry.register("asr")
    def asr(ctx: StageContext) -> None:
        return None

    assert registry.names() == ["asr", "probe"] and "probe" in registry
    assert registry.get("probe").gpu is False and registry.get("asr").gpu is True  # type: ignore[union-attr]
    assert registry.get("ocr") is None
    with pytest.raises(ValueError, match="already registered"):
        registry.register("probe", noop)
    with pytest.raises(ValueError, match="not a stage of the contract"):
        registry.register("transcribe", noop)


def test_the_default_registry_decorator() -> None:
    from wele.worker.stages import DEFAULT_REGISTRY, stage

    assert DEFAULT_REGISTRY.get("probe") is None  # no stages are built here
    try:
        @stage("probe")
        def probe(ctx: StageContext) -> None:
            return None

        assert DEFAULT_REGISTRY.get("probe") is not None
    finally:
        DEFAULT_REGISTRY.unregister("probe")


# Startup --------------------------------------------------------------------------------------------------

def test_startup_empties_tmp(make_worker: Callable[..., Worker], storage: PathResolver) -> None:
    (storage.tmp_dir / "leftover.part").write_bytes(b"x")
    (storage.tmp_dir / "half-written").mkdir()
    (storage.tmp_dir / "half-written" / "frame.png").write_bytes(b"y")
    keep = storage.data_root / "videos" / "keep.txt"
    keep.write_text("not tmp")
    report = make_worker().startup()
    assert report.tmp_entries_removed == 2
    assert list(storage.tmp_dir.iterdir()) == []
    assert keep.exists()


def test_startup_requeues_jobs_whose_lease_expired(
    make_worker: Callable[..., Worker], storage: PathResolver, db: sqlite3.Connection,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    now = datetime.now(UTC)
    expired, alive, done = make_video(), make_video(), make_video()
    crashed = make_job("ingest", expired, status="running", attempt=2, current_stage="asr", lease_owner="old-worker",
                       lease_expires_at=to_iso(now - timedelta(seconds=5)), heartbeat_at=to_iso(now - timedelta(seconds=70)))
    running = make_job("ingest", alive, status="running", current_stage="ocr", lease_owner="other-worker",
                       lease_expires_at=to_iso(now + timedelta(seconds=40)))
    finished = make_job("ingest", done, status="succeeded", lease_owner=None)

    report = make_worker().startup()
    assert report.jobs_requeued == 1

    back = job_row(storage, crashed)
    assert back["status"] == "queued" and back["attempt"] == 2  # the attempt number does not change
    assert back["lease_owner"] is None and back["lease_expires_at"] is None and back["heartbeat_at"] is None
    assert back["from_stage"] == "asr"  # re-queued at the stage it was in
    assert job_row(storage, running)["status"] == "running" and job_row(storage, running)["lease_owner"] == "other-worker"
    assert job_row(storage, finished)["status"] == "succeeded"

    (event,) = events(storage, crashed)
    assert event["event_type"] == "retry_scheduled" and event["level"] == "info"
    assert event["video_id"] == expired and event["stage"] == "asr"
    assert json.loads(event["data"]) == {"delay_s": 0, "attempt": 2, "reason": "worker restart"}
    assert events(storage, running) == []


def test_a_running_job_without_a_lease_time_is_recovered_too(
    make_worker: Callable[..., Worker], storage: PathResolver, make_video: Callable[..., str], make_job: Callable[..., str]
) -> None:
    job = make_job("ingest", make_video(), status="running", lease_owner="ghost")
    assert make_worker().startup().jobs_requeued == 1
    assert job_row(storage, job)["status"] == "queued"


def test_startup_unloads_gpu_models(make_worker: Callable[..., Worker]) -> None:
    unloaded: list[str] = []
    worker = make_worker()
    worker.add_unload_hook(lambda: unloaded.append("whisper"))
    worker.startup()
    assert unloaded == ["whisper"]


# Taking jobs ----------------------------------------------------------------------------------------------

def test_jobs_are_taken_by_priority_then_age(
    make_worker: Callable[..., Worker], registry: StageRegistry, make_video: Callable[..., str],
    make_job: Callable[..., str], db: sqlite3.Connection,
) -> None:
    order: list[str] = []
    registry.register("download", lambda ctx: order.append(ctx.job_id))
    old = make_job("youtube_fetch", None, created_at="2026-11-04T10:00:00.000Z")
    newer = make_job("youtube_fetch", None, created_at="2026-11-04T10:05:00.000Z")
    urgent = make_job("youtube_fetch", None, priority=200, created_at="2026-11-04T10:10:00.000Z")
    paused = make_job("youtube_fetch", None, status="awaiting_input", priority=500, created_at="2026-11-04T09:00:00.000Z")
    worker = make_worker()
    while worker.poll_once():
        pass
    assert order == [urgent, old, newer]
    assert job_row(worker.resolver, paused)["status"] == "awaiting_input"  # type: ignore[arg-type]


def test_nothing_to_do_is_not_a_job(make_worker: Callable[..., Worker]) -> None:
    assert make_worker().poll_once() is False


def test_taking_a_job_sets_its_lease(
    make_worker: Callable[..., Worker], storage: PathResolver, make_job: Callable[..., str]
) -> None:
    job_id = make_job("backup")  # a job with no video (model_setup jobs run in the API, never in the worker)
    job = make_worker().lease_next_job()
    assert job is not None and job["job_id"] == job_id
    row = job_row(storage, job_id)
    assert (row["status"], row["lease_owner"]) == ("running", "worker-test")
    assert row["lease_expires_at"] > row["heartbeat_at"] and row["started_at"] == row["heartbeat_at"]
    assert make_worker().lease_next_job() is None  # nothing else queued


# Running stages -------------------------------------------------------------------------------------------

def test_a_job_runs_its_stages_in_order_and_succeeds(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    seen: list[tuple[str, int]] = []
    register_all(registry, fn=lambda ctx: seen.append((ctx.stage, ctx.attempt)))
    video_id = make_video()
    job_id = make_job("ingest", video_id)
    worker = make_worker()
    assert worker.poll_once() is True

    assert [name for name, _ in seen] == list(INGEST_STAGES)
    job = job_row(storage, job_id)
    assert job["status"] == "succeeded" and job["finished_at"] and job["lease_owner"] is None
    assert job["error_code"] is None
    stages = stage_rows(storage, job_id)
    assert list(stages) == list(INGEST_STAGES)
    assert all(s["status"] == "succeeded" and s["attempt"] == 1 and s["duration_ms"] is not None for s in stages.values())
    assert all(s["video_id"] == video_id for s in stages.values())

    job_events = [e for e in events(storage, job_id) if not (e["event_type"] == "status_changed" and json.loads(e["data"]).get("scope") == "video")]
    kinds = [(e["event_type"], e["stage"]) for e in job_events]
    assert kinds[0] == ("status_changed", None) and kinds[-1] == ("status_changed", None)
    assert kinds[1:-1] == [item for name in INGEST_STAGES for item in (("stage_started", name), ("stage_finished", name))]
    last = json.loads(events(storage, job_id)[-1]["data"])
    assert last["old"] == "running" and last["new"] == "succeeded" and last["scope"] == "job"
    finished = json.loads([e for e in events(storage, job_id) if e["event_type"] == "stage_finished"][0]["data"])
    assert set(finished) == {"stage", "attempt", "status", "duration_ms", "reused"} and finished["reused"] is False
    assert worker.jobs_done == 1


def test_a_job_starts_at_from_stage(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    seen: list[str] = []
    register_all(registry, fn=lambda ctx: seen.append(ctx.stage))
    job_id = make_job("rerun_stage", make_video(), from_stage="chunking", attempt=3)
    make_worker().poll_once()
    assert seen == ["chunking", "embedding", "vector_upsert", "chaptering"]
    assert {s["attempt"] for s in stage_rows(storage, job_id).values()} == {3}


def test_a_stage_that_is_not_registered_fails_the_job(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    ran: list[str] = []
    registry.register("probe", lambda ctx: ran.append("probe"))
    job_id = make_job("ingest", make_video())
    make_worker().poll_once()
    assert ran == ["probe"]
    job = job_row(storage, job_id)
    assert (job["status"], job["error_code"]) == ("failed", "E_INTERNAL")
    assert "playback_proxy" in job["error_message"] and "WELE_DEV_ALLOW_MISSING_STAGES=1" in job["error_message"]
    assert list(stage_rows(storage, job_id)) == ["probe"], "nothing runs after the missing stage"
    error = [e for e in events(storage, job_id) if e["event_type"] == "error"][0]
    assert error["level"] == "error" and json.loads(error["data"])["code"] == "E_INTERNAL"
    assert job["lease_owner"] is None


def test_with_the_dev_flag_missing_stages_are_skipped_with_a_warning(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    ran: list[str] = []
    registry.register("probe", lambda ctx: ran.append("probe"))
    registry.register("chunking", lambda ctx: ran.append("chunking"))
    job_id = make_job("ingest", make_video())
    make_worker(dev_allow_missing_stages=True).poll_once()

    assert ran == ["probe", "chunking"]
    assert job_row(storage, job_id)["status"] == "succeeded"
    stages = stage_rows(storage, job_id)
    assert list(stages) == list(INGEST_STAGES)
    assert {n for n, s in stages.items() if s["status"] == "succeeded"} == {"probe", "chunking"}
    assert {n for n, s in stages.items() if s["status"] == "skipped"} == set(INGEST_STAGES) - {"probe", "chunking"}
    warnings = [e for e in events(storage, job_id) if e["level"] == "warning"]
    assert [w["stage"] for w in warnings] == [n for n in INGEST_STAGES if n not in ("probe", "chunking")]
    for warning in warnings:
        assert warning["event_type"] == "stage_finished"
        assert f"Stage '{warning['stage']}' is not implemented yet" in warning["message"]
        assert json.loads(warning["data"])["status"] == "skipped"


def test_a_stage_error_fails_the_job_with_its_code(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    def broken(ctx: StageContext) -> None:
        raise StageError("E_MODEL_LOAD", "The Whisper files are missing", retryable=False)

    ran: list[str] = []
    registry.register("probe", noop)
    registry.register("playback_proxy", broken)
    registry.register("audio_extract", lambda ctx: ran.append("audio_extract"))
    job_id = make_job("ingest", make_video())
    make_worker().poll_once()
    job = job_row(storage, job_id)
    assert (job["status"], job["error_code"], job["error_message"]) == ("failed", "E_MODEL_LOAD", "The Whisper files are missing")
    assert job["finished_at"] and ran == []
    stages = stage_rows(storage, job_id)
    assert stages["playback_proxy"]["status"] == "failed" and stages["playback_proxy"]["error_code"] == "E_MODEL_LOAD"
    assert job["current_stage"] == "playback_proxy"
    error = json.loads([e for e in events(storage, job_id) if e["event_type"] == "error"][0]["data"])
    assert error == {"code": "E_MODEL_LOAD", "message": "The Whisper files are missing", "stage": "playback_proxy", "retryable": False}


def test_a_crashing_stage_does_not_stop_the_worker(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str], caplog: pytest.LogCaptureFixture,
) -> None:
    def crash(ctx: StageContext) -> None:
        raise ZeroDivisionError("division by zero")

    registry.register("download", crash)
    registry.register("backup", noop)
    bad = make_job("youtube_fetch", None, created_at="2026-11-04T10:00:00.000Z")
    good = make_job("backup", None, created_at="2026-11-04T10:01:00.000Z")
    worker = make_worker()
    with caplog.at_level(logging.ERROR, logger="wele.worker"):
        assert worker.poll_once() and worker.poll_once()
    assert job_row(storage, bad)["status"] == "failed" and job_row(storage, bad)["error_code"] == "E_INTERNAL"
    assert "ZeroDivisionError" in job_row(storage, bad)["error_message"]
    assert job_row(storage, good)["status"] == "succeeded"
    assert any("Traceback" in (r.exc_text or "") for r in caplog.records), "the traceback goes to the log, not to SQLite"


def test_progress_is_recorded_and_throttled_to_once_a_second(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    def work(ctx: StageContext) -> None:
        for done in range(1, 51):
            ctx.progress(done, 100)
        ctx.progress(100, 100)

    registry.register("ocr", work)
    job_id = make_job("rerun_stage", make_video(), from_stage="ocr")
    make_worker(dev_allow_missing_stages=True).poll_once()
    stage = stage_rows(storage, job_id)["ocr"]
    assert (stage["items_done"], stage["items_total"]) == (100, 100)
    progress = [json.loads(e["data"]) for e in events(storage, job_id) if e["event_type"] == "stage_progress"]
    assert 1 < len(progress) <= 3 and progress[-1]["items_done"] == 100
    assert {"stage", "items_done", "items_total", "eta_s"} <= set(progress[0])


# Job lease and heartbeat ----------------------------------------------------------------------------------

def test_the_job_lease_is_renewed_while_a_stage_runs(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    snapshots: list[tuple[str, str]] = []

    def slow(ctx: StageContext) -> None:
        snapshots.append(tuple(job_row(storage, ctx.job_id)[k] for k in ("heartbeat_at", "lease_expires_at")))  # type: ignore[arg-type]
        time.sleep(2.4)  # longer than two heartbeat intervals and almost the whole 3 s lease
        snapshots.append(tuple(job_row(storage, ctx.job_id)[k] for k in ("heartbeat_at", "lease_expires_at")))  # type: ignore[arg-type]

    registry.register("download", slow)
    job_id = make_job("youtube_fetch", None)
    make_worker().poll_once()
    (first_beat, first_expiry), (last_beat, last_expiry) = snapshots
    assert last_beat > first_beat and last_expiry > first_expiry, "the heartbeat renewed the lease"
    assert job_row(storage, job_id)["status"] == "succeeded"


def test_a_job_that_was_taken_over_is_left_alone(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str], db: sqlite3.Connection,
) -> None:
    def stolen(ctx: StageContext) -> None:
        db.execute("UPDATE jobs SET lease_owner = 'another-worker' WHERE job_id = ?", (ctx.job_id,))
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            ctx.check_job_lease()  # raises once the heartbeat noticed (or at once: the owner changed)
            time.sleep(0.1)

    registry.register("probe", stolen)
    registry.register("playback_proxy", lambda ctx: pytest.fail("must not run after the lease was lost"))
    job_id = make_job("ingest", make_video())
    worker = make_worker()
    assert worker.poll_once() is True
    job = job_row(storage, job_id)
    assert job["status"] == "running" and job["lease_owner"] == "another-worker"  # the new owner's state is untouched
    assert job["error_code"] is None and job["finished_at"] is None


def test_check_job_lease_passes_for_the_owner(make_worker: Callable[..., Worker], make_job: Callable[..., str]) -> None:
    job_id = make_job("backup")
    worker = make_worker()
    worker.lease_next_job()
    worker.check_job_lease(job_id)
    with pytest.raises(JobLeaseLost):
        worker.check_job_lease(str(uuid.uuid4()))


# The GPU lease --------------------------------------------------------------------------------------------

def test_a_gpu_stage_holds_the_lease_only_while_it_works(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    during: list[tuple[object, object]] = []

    def asr(ctx: StageContext) -> None:
        with ctx.gpu_lease("asr") as held:
            held.check()
            lease = rows(storage, "SELECT holder_kind, holder_id, purpose FROM gpu_lease")[0]
            during.append((tuple(lease), held.lease.generation))
        after = rows(storage, "SELECT holder_kind FROM gpu_lease")[0][0]
        during.append(("released between batches", after))

    registry.register("asr", asr)
    job_id = make_job("rerun_stage", make_video(), from_stage="asr")
    make_worker(dev_allow_missing_stages=True).poll_once()
    assert during[0] == (("worker", "worker-test", "asr"), 1)
    assert during[1] == ("released between batches", None)
    assert stage_rows(storage, job_id)["asr"]["lease_wait_ms"] == 0
    assert not [e for e in events(storage, job_id) if e["event_type"] == "lease_waiting"]  # no wait, no event


def test_waiting_for_the_gpu_is_reported_and_counted(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    def asr(ctx: StageContext) -> None:
        with ctx.gpu_lease("asr"):
            pass

    registry.register("asr", asr)
    job_id = make_job("rerun_stage", make_video(), from_stage="asr")
    answer = GpuLease(storage.db_path, kind="api", holder_id="api-1", ttl_s=10)
    held = answer.try_grant(answer.request("qa_answer"))
    assert held is not None
    threading.Timer(0.5, answer.release, args=(held,)).start()  # an answer is being generated
    make_worker(dev_allow_missing_stages=True, gpu_lease_timeout_worker_s=5).poll_once()
    assert job_row(storage, job_id)["status"] == "succeeded"
    assert stage_rows(storage, job_id)["asr"]["lease_wait_ms"] >= 300
    waiting, acquired = (json.loads(e["data"]) for e in events(storage, job_id) if e["event_type"] in ("lease_waiting", "lease_acquired"))
    assert waiting == {"purpose": "asr"} and acquired["purpose"] == "asr" and acquired["waited_ms"] >= 300


def test_waiting_too_long_for_the_gpu_fails_with_a_lease_timeout(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    registry.register("asr", lambda ctx: ctx.gpu_lease("asr").__enter__())
    job_id = make_job("rerun_stage", make_video(), from_stage="asr")
    answer = GpuLease(storage.db_path, kind="api", holder_id="api-1", ttl_s=30)
    assert answer.try_grant(answer.request("qa_answer")) is not None  # never released within the test
    make_worker(dev_allow_missing_stages=True, gpu_lease_timeout_worker_s=1).poll_once()
    job = job_row(storage, job_id)
    assert (job["status"], job["error_code"]) == ("failed", "E_LEASE_TIMEOUT")
    assert json.loads([e for e in events(storage, job_id) if e["event_type"] == "error"][0]["data"])["retryable"] is True


# Shutting down --------------------------------------------------------------------------------------------

def test_a_stop_request_ends_the_job_at_the_next_stage_boundary(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    worker = make_worker()
    ran: list[str] = []

    def stage_that_gets_the_signal(ctx: StageContext) -> None:
        ran.append(ctx.stage)
        worker.request_stop()  # Ctrl+C arrives during this stage; the stage ignores it and finishes

    registry.register("probe", noop)
    registry.register("playback_proxy", stage_that_gets_the_signal)
    registry.register("audio_extract", lambda ctx: ran.append("audio_extract"))
    job_id = make_job("ingest", make_video())
    worker.poll_once()
    assert ran == ["playback_proxy"], "the stage in progress finishes; the next one does not start"
    job = job_row(storage, job_id)
    assert job["status"] == "queued" and job["lease_owner"] is None and job["attempt"] == 1
    assert job["from_stage"] == "audio_extract" and job["current_stage"] == "audio_extract"
    assert stage_rows(storage, job_id)["playback_proxy"]["status"] == "succeeded"

    # next start: the job resumes at the next stage, nothing before it runs again
    registry.register("frame_candidates", lambda ctx: ran.append("frame_candidates"))
    resumed = make_worker(dev_allow_missing_stages=True)
    assert resumed.poll_once() is True
    assert ran == ["playback_proxy", "audio_extract", "frame_candidates"]
    assert job_row(storage, job_id)["status"] == "succeeded"


def test_a_stage_can_stop_at_its_own_batch_boundary(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    worker = make_worker()
    batches: list[int] = []

    def asr(ctx: StageContext) -> None:
        for batch in range(10):
            if ctx.should_stop():
                raise StopRequested
            batches.append(batch)
            if batch == 2:
                worker.request_stop()

    registry.register("asr", asr)
    job_id = make_job("rerun_stage", make_video(), from_stage="asr")
    worker.poll_once()
    assert batches == [0, 1, 2]
    job = job_row(storage, job_id)
    assert (job["status"], job["from_stage"], job["lease_owner"]) == ("queued", "asr", None)  # resumes at the same stage
    assert stage_rows(storage, job_id)["asr"]["status"] == "pending"
    assert [e["event_type"] for e in events(storage, job_id)][-1] == "status_changed"


def test_run_stops_promptly_when_idle(make_worker: Callable[..., Worker]) -> None:
    worker = make_worker(worker_poll_interval_s=5.0)
    thread = threading.Thread(target=worker.run)
    thread.start()
    time.sleep(0.3)
    started = time.monotonic()
    worker.request_stop()
    thread.join(timeout=5)
    assert not thread.is_alive() and time.monotonic() - started < 2


def test_an_idle_worker_sends_heartbeats(make_worker: Callable[..., Worker], caplog: pytest.LogCaptureFixture) -> None:
    worker = make_worker()
    with caplog.at_level(logging.INFO, logger="wele.worker"):
        thread = threading.Thread(target=worker.run)
        thread.start()
        time.sleep(2.6)  # heartbeat every second
        worker.request_stop()
        thread.join(timeout=5)
    messages = [r.getMessage() for r in caplog.records]
    assert any("ready" in m and "heartbeat every 1 s" in m for m in messages)
    beats = [m for m in messages if m.startswith("Worker heartbeat: idle")]
    assert len(beats) >= 2, messages
    assert any("stopped" in m for m in messages)


def test_the_loop_keeps_taking_jobs_until_the_queue_is_empty(
    make_worker: Callable[..., Worker], storage: PathResolver, registry: StageRegistry, make_job: Callable[..., str]
) -> None:
    registry.register("download", noop)
    ids = [make_job("youtube_fetch", None) for _ in range(3)]
    worker = make_worker()
    thread = threading.Thread(target=worker.run)
    thread.start()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and any(job_row(storage, i)["status"] != "succeeded" for i in ids):
        time.sleep(0.05)
    worker.request_stop()
    thread.join(timeout=5)
    assert all(job_row(storage, i)["status"] == "succeeded" for i in ids)
    assert worker.jobs_done == 3
