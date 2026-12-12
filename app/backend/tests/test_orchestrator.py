"""The job orchestrator: reuse, video status and progress, retries with back-off, OOM, cancel, telemetry,
foreign Ollama models (WF-06)."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest

from wele import jobs as job_states
from wele.config import Settings, load_settings
from wele.storage import app_settings
from wele.storage.db import connect, transaction
from wele.storage.paths import PathResolver
from wele.timeutil import utc_now
from wele.worker.foreign_models import ForeignModels
from wele.worker.progress import StageState, eta_seconds, job_progress, stage_fraction
from wele.worker.runner import Worker
from wele.worker.stages import INGEST_STAGES, StageContext, StageError, StageRegistry
from wele.worker.telemetry import GpuSample, StageTelemetry


class Clock:
    def __init__(self) -> None:
        self.now = utc_now()

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def registry() -> StageRegistry:
    return StageRegistry()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return load_settings(env_file=None, data_root=tmp_path / "local-storage", job_heartbeat_s=1, job_lease_ttl_s=30,
                         worker_poll_interval_s=0.05, gpu_lease_timeout_worker_s=1)


@pytest.fixture
def make_worker(settings: Settings, storage: PathResolver, registry: StageRegistry, clock: Clock) -> Callable[..., Worker]:
    def make(**kwargs: object) -> Worker:
        kwargs.setdefault("sampler", None)
        return Worker(settings, storage, registry=registry, worker_id="worker-test", clock=clock, **kwargs)  # type: ignore[arg-type]

    return make


def q(storage: PathResolver, sql: str, *params: object) -> list[sqlite3.Row]:
    with closing(connect(storage.db_path)) as conn:
        return conn.execute(sql, params).fetchall()


def job_of(storage: PathResolver, job_id: str) -> sqlite3.Row:
    return q(storage, "SELECT * FROM jobs WHERE job_id = ?", job_id)[0]


def video_of(storage: PathResolver, video_id: str) -> sqlite3.Row:
    return q(storage, "SELECT * FROM videos WHERE video_id = ?", video_id)[0]


def noop(ctx: StageContext) -> None:
    return None


def all_stages(registry: StageRegistry, fn: Callable[[StageContext], None] = noop, **per_stage: Callable[[StageContext], None]) -> None:
    for name in INGEST_STAGES:
        registry.register(name, per_stage.get(name, fn), gpu=False)


# Video status and progress --------------------------------------------------------------------------------

def test_the_video_follows_the_stage_groups_and_progress_grows(
    make_worker: Callable[..., Worker], registry: StageRegistry, storage: PathResolver,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    seen: list[tuple[str, str, float]] = []

    def record(ctx: StageContext) -> None:
        row = video_of(storage, ctx.video_id)  # type: ignore[arg-type]
        seen.append((ctx.stage, row["status"], row["progress"]))

    all_stages(registry, record)
    video_id = make_video()
    make_job("ingest", video_id)
    make_worker().poll_once()

    statuses = {stage: status for stage, status, _ in seen}
    assert statuses["probe"] == "extracting" and statuses["frame_gating"] == "extracting"
    assert statuses["vad_lid"] == "transcribing" and statuses["asr"] == "transcribing"
    assert statuses["ocr"] == "analyzing_frames" and statuses["visual_description"] == "analyzing_frames"
    assert statuses["chunking"] == "indexing" and statuses["vector_upsert"] == "indexing"
    progress = [p for _, _, p in seen]
    assert progress == sorted(progress) and progress[0] == 0 and progress[-1] > 0.9
    events = [json.loads(e["data"]) for e in q(storage, "SELECT data FROM job_events WHERE event_type = 'status_changed'")]
    video_moves = [(e["old"], e["new"]) for e in events if e.get("scope") == "video"]
    assert video_moves[0][1] == "extracting" and video_moves[-1][1] == "indexing"


def test_chaptering_after_ready_leaves_the_video_status_alone(
    make_worker: Callable[..., Worker], registry: StageRegistry, storage: PathResolver,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    all_stages(registry)
    video_id = make_video(status="ready", progress=1.0)
    make_job("ingest", video_id, from_stage="chaptering")
    make_worker().poll_once()
    assert video_of(storage, video_id)["status"] == "ready"


def test_progress_weights() -> None:
    done = {s: StageState("succeeded") for s in INGEST_STAGES}
    assert job_progress("ingest", None, done) == 1.0
    assert job_progress("ingest", None, {}) == 0.0
    extracting_done = {s: StageState("succeeded") for s in ("probe", "playback_proxy", "audio_extract", "frame_candidates", "frame_gating")}
    assert job_progress("ingest", None, extracting_done) == 0.15
    half_asr = {**extracting_done, "vad_lid": StageState("succeeded"), "asr": StageState("running", 5, 10)}
    assert job_progress("ingest", None, half_asr) == pytest.approx(0.15 + 0.25 * 0.75, abs=1e-3)
    assert job_progress("rerun_stage", "pivot_translation", {}) == pytest.approx(0.85, abs=1e-3)  # earlier stages count as done
    assert stage_fraction(StageState("running", 3, 4)) == 0.75 and stage_fraction(None) == 0.0


def test_eta_uses_history_then_the_planning_estimate(storage: PathResolver, db: sqlite3.Connection,
                                                     make_video: Callable[..., str], make_job: Callable[..., str]) -> None:
    video_id = make_video()
    job_id = make_job("ingest", video_id)
    states = {"probe": StageState("succeeded")}
    planning = eta_seconds(db, "ingest", None, states, 3600.0)
    assert planning is not None and 600 < planning < 4 * 3600  # a one-hour video: planning ratios
    for i in range(3):
        db.execute("INSERT INTO job_stages (stage_run_id, job_id, video_id, stage, attempt, status, items_done, items_total, duration_ms, finished_at)"
                   " VALUES (?, ?, ?, 'asr', ?, 'succeeded', 10, 10, 10000, ?)", (f"run{i}", job_id, video_id, i + 1, f"2026-01-0{i + 1}T00:00:00Z"))
    with_history = eta_seconds(db, "ingest", None, states, 3600.0)
    assert with_history is not None and with_history != planning


# Reuse ----------------------------------------------------------------------------------------------------

def test_a_stage_with_a_current_artifact_is_reused(
    make_worker: Callable[..., Worker], registry: StageRegistry, storage: PathResolver,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    ran: list[str] = []
    all_stages(registry, lambda ctx: ran.append(ctx.stage))
    registry.unregister("asr")
    registry.register("asr", lambda ctx: ran.append("asr"), gpu=False, reuse=lambda ctx: True)
    video_id = make_video()
    job_id = make_job("ingest", video_id)
    make_worker().poll_once()

    assert "asr" not in ran and "ocr" in ran
    row = q(storage, "SELECT * FROM job_stages WHERE job_id = ? AND stage = 'asr'", job_id)[0]
    assert row["status"] == "skipped" and row["duration_ms"] == 0
    event = [json.loads(e["data"]) for e in q(storage, "SELECT data FROM job_events WHERE stage = 'asr' AND event_type = 'stage_finished'")][0]
    assert event["reused"] is True and event["status"] == "skipped"
    assert job_of(storage, job_id)["status"] == "succeeded"


# Retries --------------------------------------------------------------------------------------------------

def failing_once(code: str) -> Callable[[StageContext], None]:
    state = {"calls": 0}

    def run(ctx: StageContext) -> None:
        state["calls"] += 1
        if state["calls"] == 1:
            raise StageError(code, f"{code} happened")

    return run


def test_a_retryable_failure_is_retried_after_its_backoff(
    make_worker: Callable[..., Worker], registry: StageRegistry, storage: PathResolver, clock: Clock,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    all_stages(registry, asr=failing_once("E_YT_RUNTIME"))
    video_id = make_video()
    job_id = make_job("ingest", video_id)
    worker = make_worker()
    worker.poll_once()

    job = job_of(storage, job_id)
    assert job["status"] == "failed" and job["error_code"] == "E_YT_RUNTIME" and job["attempt"] == 1
    video = video_of(storage, video_id)
    assert video["status"] == "failed" and video["last_error_code"] == "E_YT_RUNTIME"
    scheduled = [json.loads(e["data"]) for e in q(storage, "SELECT data FROM job_events WHERE event_type = 'retry_scheduled'")]
    assert scheduled == [{"delay_s": 30, "attempt": 2, "reason": "E_YT_RUNTIME"}]

    assert worker.poll_once() is False  # back-off not over
    clock.advance(31)
    assert worker.poll_once() is True  # requeued and run
    job = job_of(storage, job_id)
    assert job["status"] == "succeeded" and job["attempt"] == 2 and job["error_code"] is None
    video = video_of(storage, video_id)
    assert video["last_error_code"] is None and video["status"] == "indexing"
    asr = q(storage, "SELECT attempt, status FROM job_stages WHERE job_id = ? AND stage = 'asr' ORDER BY attempt", job_id)
    assert [(r["attempt"], r["status"]) for r in asr] == [(1, "failed"), (2, "succeeded")]
    # The retry resumed at the failed stage: earlier stages ran once.
    probe = q(storage, "SELECT attempt FROM job_stages WHERE job_id = ? AND stage = 'probe'", job_id)
    assert [r["attempt"] for r in probe] == [1]


def test_backoff_grows_and_stops_after_three_automatic_attempts(
    make_worker: Callable[..., Worker], registry: StageRegistry, storage: PathResolver, clock: Clock,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    def always(ctx: StageContext) -> None:
        raise StageError("E_OLLAMA_UNAVAILABLE", "down")

    all_stages(registry, visual_description=always)
    video_id = make_video()
    job_id = make_job("ingest", video_id)
    worker = make_worker()
    delays = []
    for _ in range(5):
        worker.poll_once()
        job = job_of(storage, job_id)
        if job["status"] == "failed":
            scheduled = [json.loads(e["data"]) for e in q(storage, "SELECT data FROM job_events WHERE event_type = 'retry_scheduled' ORDER BY event_id")]
            delays = [e["delay_s"] for e in scheduled]
        clock.advance(601)
    job = job_of(storage, job_id)
    assert job["status"] == "failed" and job["attempt"] == 3 and delays == [30, 120]
    assert video_of(storage, video_id)["status"] == "failed"


def test_a_failure_that_is_not_retryable_stays_failed(
    make_worker: Callable[..., Worker], registry: StageRegistry, storage: PathResolver, clock: Clock,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    all_stages(registry, probe=failing_once("E_PROBE_FAILED"))
    video_id = make_video()
    job_id = make_job("ingest", video_id)
    worker = make_worker()
    worker.poll_once()
    clock.advance(3600)
    assert worker.poll_once() is False
    assert job_of(storage, job_id)["status"] == "failed"
    assert not q(storage, "SELECT 1 FROM job_events WHERE event_type = 'retry_scheduled'")


def test_an_internal_error_is_retried_once(
    make_worker: Callable[..., Worker], registry: StageRegistry, storage: PathResolver, clock: Clock,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    def crash(ctx: StageContext) -> None:
        raise RuntimeError("bug")

    all_stages(registry, chunking=crash)
    job_id = make_job("ingest", make_video())
    worker = make_worker()
    worker.poll_once()
    clock.advance(31)
    worker.poll_once()
    job = job_of(storage, job_id)
    assert job["status"] == "failed" and job["attempt"] == 2 and job["error_code"] == "E_INTERNAL"
    clock.advance(3600)
    assert worker.poll_once() is False


def test_out_of_memory_halves_the_batch_size_on_retry(
    make_worker: Callable[..., Worker], registry: StageRegistry, storage: PathResolver, clock: Clock,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    sizes: list[int] = []

    def embed(ctx: StageContext) -> None:
        size = ctx.batch_size(32)
        sizes.append(size)
        if len(sizes) < 3:
            raise StageError("E_GPU_OOM", "CUDA out of memory")

    all_stages(registry, embedding=embed)
    job_id = make_job("ingest", make_video())
    worker = make_worker()
    for _ in range(3):
        worker.poll_once()
        clock.advance(601)
    assert sizes == [32, 16, 8]
    assert job_of(storage, job_id)["status"] == "succeeded"


def test_manual_retry_gets_a_fresh_allowance(storage: PathResolver, db: sqlite3.Connection,
                                              make_video: Callable[..., str], make_job: Callable[..., str]) -> None:
    video_id = make_video(status="failed")
    job_id = make_job("ingest", video_id, status="failed", attempt=3, max_auto_attempts=3, current_stage="asr", error_code="E_PROBE_FAILED")
    with transaction(db):
        job = job_states.get_job(db, job_id)
        job_states.requeue_for_retry(db, job, manual=True)
    row = job_states.get_job(db, job_id)
    assert (row["status"], row["attempt"], row["max_auto_attempts"], row["from_stage"]) == ("queued", 4, 6, "asr")
    assert video_of(storage, video_id)["status"] == "queued"


# Cancel ---------------------------------------------------------------------------------------------------

def test_cancelling_a_running_job_stops_it_at_the_next_boundary(
    make_worker: Callable[..., Worker], registry: StageRegistry, storage: PathResolver,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    leftovers: list[Path] = []

    def asr(ctx: StageContext) -> None:
        path = ctx.tmp_path(".part")
        path.write_text("partial")
        leftovers.append(path)
        with closing(connect(storage.db_path)) as conn, transaction(conn):
            job_states.cancel_job(conn, ctx.job_id)
        ctx.check_job_lease()  # the boundary

    all_stages(registry, asr=asr)
    video_id = make_video()
    job_id = make_job("ingest", video_id)
    worker = make_worker()
    worker.poll_once()

    job = job_of(storage, job_id)
    assert job["status"] == "cancelled" and job["error_code"] == "E_CANCELLED"
    video = video_of(storage, video_id)
    assert video["status"] == "failed" and video["last_error_code"] == "E_CANCELLED"
    assert not leftovers[0].exists()  # partial output discarded
    stages = {r["stage"]: r["status"] for r in q(storage, "SELECT stage, status FROM job_stages WHERE job_id = ?", job_id)}
    assert stages["asr"] == "failed" and "ocr" not in stages
    assert worker.poll_once() is False  # never retried by itself


def test_cancelling_a_queued_job(db: sqlite3.Connection, make_video: Callable[..., str], make_job: Callable[..., str]) -> None:
    job_id = make_job("ingest", make_video())
    with transaction(db):
        job_states.cancel_job(db, job_id)
    assert job_states.get_job(db, job_id)["status"] == "cancelled"
    with pytest.raises(Exception, match="cannot be cancelled"), transaction(db):
        job_states.cancel_job(db, job_id)


def test_a_cancelled_job_is_not_started(make_worker: Callable[..., Worker], registry: StageRegistry, db: sqlite3.Connection,
                                        make_video: Callable[..., str], make_job: Callable[..., str]) -> None:
    all_stages(registry)
    job_id = make_job("ingest", make_video())
    with transaction(db):
        job_states.cancel_job(db, job_id)
    assert make_worker().poll_once() is False


# Telemetry ------------------------------------------------------------------------------------------------

class FakeSampler:
    def __init__(self, samples: list[GpuSample | None]) -> None:
        self.samples = list(samples)
        self.last: GpuSample | None = None

    def sample(self) -> GpuSample | None:
        if self.samples:
            self.last = self.samples.pop(0)
        return self.last


def test_telemetry_records_peak_vram_temperature_and_throttling() -> None:
    sampler = FakeSampler([
        GpuSample(4000, 16000, 60.0), GpuSample(9000, 16000, 78.0, ("sw_power_cap",), False),
        GpuSample(7000, 16000, 85.0, ("hw_thermal_slowdown",), True),
    ])
    with StageTelemetry(sampler, interval_s=0.01) as telemetry:
        threading.Event().wait(0.1)
    summary = telemetry.summary
    assert summary.peak_vram_mb == 9000 and summary.temp_max_c == 85.0
    assert summary.throttled and {"sw_power_cap", "hw_thermal_slowdown"} <= summary.reasons


def test_a_plain_power_cap_is_not_throttling() -> None:
    sampler = FakeSampler([GpuSample(5000, 16000, 70.0, ("sw_power_cap",), False)])
    with StageTelemetry(sampler, interval_s=0.01) as telemetry:
        threading.Event().wait(0.05)
    assert not telemetry.summary.throttled and telemetry.summary.reasons_text == "sw_power_cap"


def test_throttling_for_a_minute_warns_once() -> None:
    warnings: list[int] = []
    sampler = FakeSampler([GpuSample(5000, 16000, 90.0, ("hw_slowdown",), True)])
    with StageTelemetry(sampler, interval_s=0.01, warn_after_s=0.05, on_throttle_warning=lambda: warnings.append(1)):
        threading.Event().wait(0.3)
    assert warnings == [1]


def test_gpu_stages_store_telemetry_in_job_stages(
    make_worker: Callable[..., Worker], registry: StageRegistry, storage: PathResolver,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    sampler = FakeSampler([GpuSample(8000, 16000, 71.0, ("hw_slowdown",), True)])
    for name in INGEST_STAGES:
        registry.register(name, lambda ctx: threading.Event().wait(0.05) if ctx.stage == "asr" else None)
    job_id = make_job("ingest", make_video())
    make_worker(sampler=sampler, telemetry_interval_s=0.01).poll_once()
    asr = q(storage, "SELECT * FROM job_stages WHERE job_id = ? AND stage = 'asr'", job_id)[0]
    assert asr["peak_vram_mb"] == 8000 and asr["gpu_temp_max_c"] == 71.0 and asr["gpu_throttled"] == 1
    assert asr["throttle_reasons"] == "hw_slowdown"
    probe = q(storage, "SELECT * FROM job_stages WHERE job_id = ? AND stage = 'probe'", job_id)[0]
    assert probe["peak_vram_mb"] is None  # not a GPU stage


# Foreign Ollama models ------------------------------------------------------------------------------------

def ollama_client(models: list[dict[str, object]], unloaded: list[str]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [m for m in models if m["name"] not in unloaded]})
        if request.url.path == "/api/generate":
            body = json.loads(request.content)
            assert body["keep_alive"] == 0
            unloaded.append(body["model"])
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_evict_unloads_models_wele_did_not_load(caplog: pytest.LogCaptureFixture) -> None:
    unloaded: list[str] = []
    models = [{"name": "qwen3.5:9b", "size_vram": 9 * 10**9}, {"name": "qwen3.6:35b-a3b-coding", "size_vram": 22 * 10**9}]
    foreign = ForeignModels(ollama_client(models, unloaded), "http://127.0.0.1:11434", own_models=lambda: {"qwen3.5:9b"}, policy=lambda: "evict")
    with caplog.at_level("INFO", logger="wele.foreign_models"):
        result = foreign.prepare()
    assert result == ["qwen3.6:35b-a3b-coding"] and unloaded == ["qwen3.6:35b-a3b-coding"]
    assert "Unloaded qwen3.6:35b-a3b-coding to free 22.0 GB" in caplog.text


def test_wait_waits_until_the_vram_is_free() -> None:
    unloaded: list[str] = []
    models = [{"name": "other:7b", "size_vram": 5 * 10**9}]
    samples = iter([GpuSample(15000, 16000, 50.0), GpuSample(15000, 16000, 50.0), GpuSample(2000, 16000, 50.0)])
    class S:
        def sample(self) -> GpuSample:
            return next(samples)
    waiting: list[list[str]] = []
    foreign = ForeignModels(ollama_client(models, unloaded), "http://127.0.0.1:11434", own_models=lambda: set(), policy=lambda: "wait",
                            sampler=S(), poll_s=0, sleep=lambda s: None)
    assert foreign.prepare(waiting.append) == [] and waiting == [["other:7b"]] and unloaded == []


def test_wait_times_out() -> None:
    models = [{"name": "other:7b", "size_vram": 5 * 10**9}]
    class S:
        def sample(self) -> GpuSample:
            return GpuSample(15000, 16000, 50.0)
    foreign = ForeignModels(ollama_client(models, []), "http://127.0.0.1:11434", own_models=lambda: set(), policy=lambda: "wait",
                            sampler=S(), timeout_s=0.05, poll_s=0.01)
    with pytest.raises(TimeoutError):
        foreign.prepare()


def test_ollama_being_down_is_not_an_error() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    foreign = ForeignModels(httpx.Client(transport=httpx.MockTransport(down)), "http://127.0.0.1:11434",
                            own_models=lambda: set(), policy=lambda: "evict")
    assert foreign.prepare() == []


def test_the_worker_prepares_the_gpu_once_before_the_first_gpu_stage(
    make_worker: Callable[..., Worker], registry: StageRegistry, storage: PathResolver, settings: Settings,
    make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    from wele.offline_guard import OfflineGuard

    unloaded: list[str] = []
    models = [{"name": "qwen3.6:35b-a3b-coding", "size_vram": 22 * 10**9}]

    class FakeGuard:
        def http_client(self, name: str) -> httpx.Client:
            return ollama_client(models, unloaded)

    for name in INGEST_STAGES:
        registry.register(name, noop)
    make_job("ingest", make_video())
    worker = make_worker(guard=FakeGuard())  # type: ignore[arg-type]
    worker.poll_once()
    assert unloaded == ["qwen3.6:35b-a3b-coding"]  # once, not once per GPU stage
    assert OfflineGuard is not None


# Misc ----------------------------------------------------------------------------------------------------

def test_the_worker_default_policy_is_read_from_settings(make_worker: Callable[..., Worker], storage: PathResolver) -> None:
    with closing(connect(storage.db_path)) as conn:
        assert app_settings.get_value(conn, "foreign_models_policy") == "evict"
    assert make_worker()._policy() == "evict"
