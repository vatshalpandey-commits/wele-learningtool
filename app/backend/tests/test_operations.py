"""the launcher (I21), setup from the API (I21), backups and restore (I22), diagnostics (I23)."""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import tempfile
import time
import zipfile
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from indexing_fixtures import EMBED_REF, FakeEmbedder, FakeEmbedding, FakeTranslation, seed_lecture
from qdrant_fixtures import QdrantServer, qdrant, qdrant_exe, qdrant_server  # noqa: F401  (fixtures)

from wele import jobs
from wele.api.app import create_app
from wele.config import Settings, load_settings
from wele.contracts.validate import validate
from wele.offline_guard import OfflineGuard
from wele.operations import backup as engine
from wele.operations import backup_jobs, diagnostics, restore
from wele.operations.setup import ModelSetupJobs, StatusCache, build_status
from wele.storage import app_settings
from wele.storage.artifacts import ArtifactStore
from wele.storage.bootstrap import prepare_storage
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.vectordb.register import register_indexing
from wele.worker.runner import Worker
from wele.worker.stages import StageRegistry

API_BASE = "http://127.0.0.1:8000"
TOKEN = "hf_SecretTokenValue1234567890abcdef"


def make_settings(root: Path, qdrant_url: str = "http://127.0.0.1:1") -> Settings:
    # chaptering (Ollama) is not registered in these workers: it is skipped
    return load_settings(env_file=None, data_root=root / "local-storage", job_heartbeat_s=1, job_lease_ttl_s=30,
                         worker_poll_interval_s=0.05, dev_allow_missing_stages=True, qdrant_url=qdrant_url,
                         ollama_url="http://127.0.0.1:1")


def sql(resolver: PathResolver, query: str, *params: Any) -> list[sqlite3.Row]:
    with closing(connect(resolver.db_path)) as conn:
        return conn.execute(query, params).fetchall()


def api_for(settings: Settings) -> TestClient:
    app = create_app(settings, guard=OfflineGuard(enabled=True, db_path=PathResolver.from_settings(settings).db_path))
    return TestClient(app, base_url=API_BASE)


# =================================================================================================================
# Launcher (I21)
# =================================================================================================================

from wele.launcher.services import Probes, Stack, StackConfig  # noqa: E402
from wele.launcher.windows import SingleInstance, StartWithWindows  # noqa: E402


class FakeProc:
    def __init__(self, name: str, log: list[str]) -> None:
        self.name, self.log, self.pid = name, log, 1000 + len(log)
        self.exited: int | None = None

    def poll(self) -> int | None:
        return self.exited

    def request_stop(self) -> None:
        self.log.append(f"stop {self.name}")
        self.exited = 0

    def kill(self) -> None:
        self.log.append(f"kill {self.name}")
        self.exited = -9

    def wait(self, timeout: float) -> bool:
        self.log.append(f"waited {self.name}")
        return self.exited is not None


class FakeRunner:
    def __init__(self, world: dict[str, bool], log: list[str]) -> None:
        self.world, self.log = world, log
        self.calls: list[tuple[str, list[str], Path]] = []

    def start(self, name: str, argv: list[str], *, cwd: Path, log_file: Path | None, env: dict[str, str] | None) -> FakeProc:
        self.calls.append((name, argv, cwd))
        self.log.append(f"start {name}")
        self.world[name] = True  # the service comes up
        return FakeProc(name, self.log)


def fake_stack(tmp_path: Path, world: dict[str, bool] | None = None) -> tuple[Stack, FakeRunner, list[str], list[str]]:
    exe = tmp_path / "qdrant" / "qdrant.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    log: list[str] = []
    world = world if world is not None else {"qdrant": False, "ollama": True, "api": False}
    runner = FakeRunner(world, log)

    def probe(name: str) -> Any:
        def check() -> bool:
            log.append(f"probe {name}")
            return world.get(name, False)
        return check

    opened: list[str] = []
    stack = Stack(StackConfig(qdrant_exe=exe, api_port=8000, logs_dir=tmp_path / "logs", python=Path("python.exe"), repo_root=tmp_path),
                  runner, Probes(probe("qdrant"), probe("ollama"), probe("api")), open_browser=opened.append, sleep=lambda s: None)
    return stack, runner, log, opened


def test_the_launcher_starts_in_order_and_opens_the_browser_last(tmp_path: Path) -> None:
    stack, runner, log, opened = fake_stack(tmp_path)
    assert stack.start() is True
    starts = [line for line in log if line.startswith(("start", "probe ollama"))]
    assert starts == ["start qdrant", "probe ollama", "start worker", "start api"]
    assert log.index("probe qdrant", log.index("start qdrant")) < log.index("start worker")  # Qdrant ready before the worker
    name, argv, cwd = runner.calls[0]
    assert name == "qdrant" and cwd == tmp_path / "qdrant"  # run from its own folder, so it finds config/config.yaml
    assert runner.calls[1][1][-2:] == ["-m", "wele.worker.main"] and runner.calls[2][1][-2:] == ["-m", "wele.api.main"]
    assert opened == ["http://localhost:8000"]
    assert {n: s.state for n, s in stack.status.items()} == {"qdrant": "running", "ollama": "running", "worker": "running", "api": "running"}
    assert stack.overall() == "running"


def test_the_launcher_never_starts_ollama_and_shows_it_down(tmp_path: Path) -> None:
    stack, runner, _, _ = fake_stack(tmp_path, {"qdrant": False, "ollama": False, "api": False})
    assert stack.start() is True
    assert "ollama" not in [c[0] for c in runner.calls]
    assert stack.status["ollama"].state == "stopped"
    from wele.launcher.tray import status_line

    assert "Start Ollama" in status_line(stack, "ollama")


def test_the_launcher_stops_api_then_worker_then_qdrant(tmp_path: Path) -> None:
    stack, _, log, _ = fake_stack(tmp_path)
    stack.start()
    log.clear()
    stack.stop()
    stops = [line for line in log if line.startswith("stop")]
    assert stops == ["stop api", "stop worker", "stop qdrant"]
    # each one has exited before the next is asked
    assert log.index("waited api") < log.index("stop worker") and log.index("waited worker") < log.index("stop qdrant")
    assert all(s.state == "stopped" for n, s in stack.status.items() if n != "ollama")


def test_the_launcher_leaves_alone_what_it_did_not_start(tmp_path: Path) -> None:
    stack, runner, log, _ = fake_stack(tmp_path, {"qdrant": True, "ollama": True, "api": True})
    stack.start()
    assert [c[0] for c in runner.calls] == ["worker"]  # Qdrant and the API were already up
    log.clear()
    stack.stop()
    assert [line for line in log if line.startswith("stop")] == ["stop worker"]


def test_a_worker_that_does_not_stop_in_time_is_ended(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack, _, log, _ = fake_stack(tmp_path)
    stack.start()
    stubborn = stack.procs["worker"]
    monkeypatch.setattr(stubborn, "request_stop", lambda: log.append("stop worker"))  # never exits by itself
    stack.stop()
    assert log.index("stop worker") < log.index("kill worker") < log.index("stop qdrant")


def test_a_qdrant_that_never_gets_ready_fails_the_start(tmp_path: Path) -> None:
    stack, runner, _, opened = fake_stack(tmp_path)
    runner.world = {"qdrant": False}  # the process starts, but /readyz never answers

    class NeverReady(FakeRunner):
        def start(self, name: str, argv: list[str], **kwargs: Any) -> FakeProc:  # type: ignore[override]
            proc = FakeProc(name, self.log)
            proc.exited = 1
            return proc

    stack.runner = NeverReady({}, [])
    assert stack.start() is False
    assert stack.status["qdrant"].state == "failed" and opened == []
    assert stack.overall() == "failed"


def test_a_crashed_service_turns_red(tmp_path: Path) -> None:
    stack, _, _, _ = fake_stack(tmp_path)
    stack.start()
    stack.procs["worker"].exited = 3  # type: ignore[attr-defined]
    stack.refresh()
    assert stack.status["worker"].state == "failed" and "code 3" in stack.status["worker"].detail


def test_a_second_launcher_instance_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    name = f"Local\\WeLe-Launcher-test-{os.getpid()}-{time.monotonic_ns()}"
    first, second = SingleInstance(name), SingleInstance(name)
    assert first.acquire() is True
    try:
        assert second.acquire() is False
        # The entry point exits at once (without starting anything) when the instance is taken.
        from wele.launcher import main as launcher_main

        monkeypatch.setenv("WELE_DATA_ROOT", str(tmp_path / "local-storage"))
        (tmp_path / "none.env").write_text("", encoding="utf-8")
        monkeypatch.setenv("WELE_ENV_FILE", str(tmp_path / "none.env"))
        monkeypatch.setattr(launcher_main, "SingleInstance", lambda: SingleInstance(name))
        started: list[str] = []
        monkeypatch.setattr("wele.launcher.services.Stack.start", lambda *a, **k: started.append("start"))
        monkeypatch.setattr("wele.launcher.services.http_probes",
                            lambda *a: Probes(lambda: False, lambda: False, lambda: False))
        assert launcher_main.main() == launcher_main.EXIT_ALREADY_RUNNING
        assert started == []
        assert "already running" in (tmp_path / "local-storage" / "logs" / "launcher.log").read_text(encoding="utf-8")
    finally:
        first.release()
        from wele.logging_setup import shutdown_logging

        shutdown_logging()
    third = SingleInstance(name)
    assert third.acquire() is True  # released when the first one ends
    third.release()


def test_start_with_windows_is_off_by_default_and_toggles_a_shortcut(tmp_path: Path) -> None:
    made: list[tuple[Path, Path, str]] = []

    def create(path: Path, target: Path, arguments: str, workdir: Path) -> None:
        made.append((path, target, arguments))
        path.write_bytes(b"lnk")

    toggle = StartWithWindows(tmp_path / "Startup", create=create)
    assert toggle.enabled() is False
    toggle.set(True)
    assert toggle.enabled() and made[0][0] == tmp_path / "Startup" / "WeLe.lnk"
    toggle.set(False)
    assert not toggle.enabled() and not (tmp_path / "Startup" / "WeLe.lnk").exists()


# =================================================================================================================
# Setup (I21)
# =================================================================================================================

@pytest.fixture
def no_doctor(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """``build_status`` with every system check green and the model rows chosen by the test."""
    from wele import doctor
    from wele.registry import REGISTRY

    state: dict[str, Any] = {"missing": set()}

    def checks(settings: Any) -> list[Any]:
        return [doctor.CheckResult("Python", "ok", "3.12")]

    def models(settings: Any, system: Any = None) -> list[Any]:
        return [doctor.CheckResult(f"Model {s.model_key}", "fail" if s.model_key in state["missing"] else ("warn" if s.optional else "ok"),
                                   "x", "wele setup models") for s in REGISTRY]

    monkeypatch.setattr(doctor, "run_checks", checks)
    monkeypatch.setattr(doctor, "run_model_checks", models)
    return state


def test_setup_is_complete_only_when_every_required_model_is_present(settings: Settings, storage: PathResolver,
                                                                      no_doctor: dict[str, Any]) -> None:
    status = build_status(settings, ollama_sizes={})
    validate("api.schema.json", "SetupStatus", status)
    assert status["setup_complete"] is True  # the optional deep-mode model does not count
    no_doctor["missing"] = {"asr.indicconformer-600m"}
    status = build_status(settings, ollama_sizes={})
    assert status["setup_complete"] is False
    row = next(m for m in status["models"] if m["model_key"] == "asr.indicconformer-600m")
    assert row == {**row, "present": False, "gated": True} and row["size_bytes"]


def test_setup_is_not_complete_while_a_check_fails(settings: Settings, storage: PathResolver, monkeypatch: pytest.MonkeyPatch,
                                                   no_doctor: dict[str, Any]) -> None:
    from wele import doctor

    monkeypatch.setattr(doctor, "run_checks", lambda s: [doctor.CheckResult("FFmpeg", "fail", "not found", "install FFmpeg")])
    status = build_status(settings, ollama_sizes={})
    assert status["setup_complete"] is False and status["checks"][0] == {"check": "FFmpeg", "status": "fail", "detail": "not found", "fix": "install FFmpeg"}


class FakeReport:
    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.preflight_problems: list[tuple[str, str | None]] = []
        self.results: list[Any] = []


def fake_run_setup(seen: dict[str, Any], *, fail: bool = False, gate: Any = None) -> Any:
    def run(settings: Any, *, token: str | None = None, progress: Any = None) -> Any:
        from wele.setup_models import ProgressEvent

        seen["token"] = token
        seen["offline_env"] = os.environ.get("HF_HUB_OFFLINE")
        logging.getLogger("wele.setup").info("downloading with a token: %s", "yes" if token else "no")
        progress(ProgressEvent("embed.bge-m3", "downloading", 10, 100, "BAAI/bge-m3"))
        progress(ProgressEvent("embed.bge-m3", "done", message="downloaded"))
        if gate is not None:
            gate.wait(5)
        if fail:
            raise __import__("wele.setup_models", fromlist=["SetupError"]).SetupError(
                f"ai4bharat/indic-conformer-600m-multilingual is gated and the token {token} has no access to it",
                "Accept the terms on huggingface.co")
        return FakeReport()
    return run


def everything_text(resolver: PathResolver) -> str:
    """Every value in every table of the database, plus the log files."""
    parts: list[str] = []
    with closing(connect(resolver.db_path)) as conn:
        for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'"):
            for row in conn.execute(f"SELECT * FROM {table}"):
                parts.append(json.dumps([str(v) for v in tuple(row)], ensure_ascii=False))
    logs = resolver.physical("local-storage/logs")
    if logs.is_dir():
        parts += [p.read_text(encoding="utf-8", errors="replace") for p in logs.iterdir() if p.is_file()]
    for wal in resolver.db_path.parent.glob("*"):
        parts.append(wal.read_bytes().decode("latin-1"))
    return "\n".join(parts)


@pytest.mark.parametrize("fail", [False, True])
def test_the_token_is_never_stored_logged_or_echoed(tmp_path: Path, caplog: pytest.LogCaptureFixture, fail: bool) -> None:
    from wele.logging_setup import configure_logging, shutdown_logging

    settings = make_settings(tmp_path)
    resolver = prepare_storage(settings).resolver
    configure_logging(resolver, "api", console=False)
    seen: dict[str, Any] = {}
    caplog.set_level(logging.DEBUG)
    try:
        with api_for(settings) as client:
            state = client.app.state.wele  # type: ignore[attr-defined]
            state.setup = ModelSetupJobs(settings, resolver.db_path, state.guard, runner=fake_run_setup(seen, fail=fail))
            response = client.post("/api/v1/setup/models", json={"hf_token": TOKEN})
            assert response.status_code == 202, response.text
            job = response.json()
            validate("api.schema.json", "Job", job)
            assert job["job_type"] == "model_setup" and TOKEN not in response.text
            state.setup.join(10)
            events = client.get("/api/v1/jobs/" + job["job_id"]).text
            assert TOKEN not in events
    finally:
        shutdown_logging()
    assert seen["token"] == TOKEN  # it reached the download, in memory
    (row,) = sql(resolver, "SELECT * FROM jobs WHERE job_type = 'model_setup'")
    assert row["status"] == ("failed" if fail else "succeeded")
    if fail:
        assert row["error_code"] == "E_MODEL_DOWNLOAD" and "Fix: Accept the terms" in row["error_message"]
    assert json.loads(row["params"]) == {"token_given": True}
    assert TOKEN not in everything_text(resolver)
    assert TOKEN not in caplog.text
    allowed = {r["destination"] for r in sql(resolver, "SELECT destination FROM network_events WHERE reason = 'model_setup'")}
    assert "huggingface.co" in allowed
    progress = sql(resolver, "SELECT data FROM job_events WHERE event_type = 'stage_progress' AND job_id = ?", row["job_id"])
    assert progress and json.loads(progress[0]["data"])["model_key"] == "embed.bge-m3"


def test_a_token_that_is_too_long_is_refused_without_echoing_it(api_client: TestClient) -> None:
    long_token = "hf_" + "Z" * 300
    response = api_client.post("/api/v1/setup/models", json={"hf_token": long_token})
    assert response.status_code == 422 and long_token not in response.text and "ZZZZ" not in response.text
    response = api_client.post("/api/v1/setup/models", json={"hf_token": 5, "other": "x"})
    assert response.status_code == 422


def test_only_one_setup_job_runs_and_a_stopped_one_is_failed(tmp_path: Path) -> None:
    import threading

    settings = make_settings(tmp_path)
    resolver = prepare_storage(settings).resolver
    gate = threading.Event()
    with api_for(settings) as client:
        state = client.app.state.wele  # type: ignore[attr-defined]
        state.setup = ModelSetupJobs(settings, resolver.db_path, state.guard, runner=fake_run_setup({}, gate=gate))
        assert client.post("/api/v1/setup/models", json={}).status_code == 202
        second = client.post("/api/v1/setup/models", json={"hf_token": None})
        assert second.status_code == 409 and second.json()["error"]["code"] == "E_CONFLICT"
        gate.set()
        state.setup.join(10)
    # A job left running by an API that stopped is failed when the next one starts.
    with closing(connect(resolver.db_path)) as conn:
        conn.execute("INSERT INTO jobs (job_id, job_type, status) VALUES ('77777777-7777-4777-8777-777777777777', 'model_setup', 'running')")
        conn.commit()
    jobs_ = ModelSetupJobs(settings, resolver.db_path, OfflineGuard(enabled=True))
    assert jobs_.recover() == 1
    (row,) = sql(resolver, "SELECT * FROM jobs WHERE job_id = '77777777-7777-4777-8777-777777777777'")
    assert row["status"] == "failed" and row["error_code"] == "E_MODEL_DOWNLOAD"


def test_stop_ends_a_model_download_and_it_stays_stopped(tmp_path: Path) -> None:
    """ADR-0033: Stop reaches the download through its progress, and the row stays "Stopped"."""
    import threading
    import time

    from wele.setup_models import ProgressEvent

    settings = make_settings(tmp_path)
    resolver = prepare_storage(settings).resolver
    started, reached = threading.Event(), {"after_stop": 0}

    def endless(settings_: Any, *, token: str | None = None, progress: Any = None) -> Any:
        started.set()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:  # a long download that reports progress
            progress(ProgressEvent("ocr.surya", "downloading", None, None, "Surya"))
            if sql(resolver, "SELECT status FROM jobs WHERE job_type = 'model_setup'")[0]["status"] == "cancelled":
                reached["after_stop"] += 1
            time.sleep(0.05)
        return FakeReport()

    with api_for(settings) as client:
        state = client.app.state.wele  # type: ignore[attr-defined]
        state.setup = ModelSetupJobs(settings, resolver.db_path, state.guard, runner=endless)
        job_id = client.post("/api/v1/setup/models", json={}).json()["job_id"]
        assert started.wait(5)
        stop = client.post(f"/api/v1/jobs/{job_id}/cancel")
        assert stop.status_code == 202 and stop.json()["status"] == "cancelled"
        began = time.monotonic()
        state.setup.join(5)
        assert not state.setup.running and time.monotonic() - began < 2
    assert reached["after_stop"] <= 12  # ended within about half a second of the stop
    (row,) = sql(resolver, "SELECT * FROM jobs WHERE job_id = ?", job_id)
    assert row["status"] == "cancelled" and row["error_code"] == "E_CANCELLED"
    (stage,) = sql(resolver, "SELECT * FROM job_stages WHERE job_id = ?", job_id)
    assert stage["status"] == "failed" and stage["error_code"] == "E_CANCELLED" and stage["finished_at"]


def test_a_download_stopped_between_reports_does_not_overwrite_stopped(tmp_path: Path) -> None:
    import threading

    settings = make_settings(tmp_path)
    resolver = prepare_storage(settings).resolver
    gate = threading.Event()
    with api_for(settings) as client:
        state = client.app.state.wele  # type: ignore[attr-defined]
        # Reports progress once, then works silently (a stalled file) and ends "successfully" after the stop.
        state.setup = ModelSetupJobs(settings, resolver.db_path, state.guard, runner=fake_run_setup({}, gate=gate))
        job_id = client.post("/api/v1/setup/models", json={}).json()["job_id"]
        assert client.post(f"/api/v1/jobs/{job_id}/cancel").status_code == 202
        gate.set()
        state.setup.join(10)
    (row,) = sql(resolver, "SELECT * FROM jobs WHERE job_id = ?", job_id)
    assert row["status"] == "cancelled"
    (stage,) = sql(resolver, "SELECT * FROM job_stages WHERE job_id = ?", job_id)
    assert stage["error_code"] == "E_CANCELLED"


def test_the_worker_never_takes_a_model_setup_job(settings: Settings, storage: PathResolver) -> None:
    with closing(connect(storage.db_path)) as conn:
        conn.execute("INSERT INTO jobs (job_id, job_type, status, lease_expires_at) VALUES "
                     "('66666666-6666-4666-8666-666666666666', 'model_setup', 'running', '2000-01-01T00:00:00Z')")
        conn.execute("INSERT INTO jobs (job_id, job_type, status) VALUES ('55555555-5555-4555-8555-555555555555', 'model_setup', 'queued')")
        conn.commit()
    worker = Worker(settings, storage, registry=StageRegistry(), worker_id="w", sampler=None)
    assert worker.requeue_expired_jobs("test") == 0
    assert worker.lease_next_job() is None


def test_setup_status_route(api_client: TestClient, no_doctor: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("wele.operations.setup._ollama_sizes", lambda settings: {})
    body = api_client.get("/api/v1/setup/status").json()
    validate("api.schema.json", "SetupStatus", body)
    assert body["setup_complete"] is True


def test_the_status_cache_rebuilds_after_its_ttl() -> None:
    calls: list[int] = []
    cache = StatusCache(None, ttl_s=-1.0, builder=lambda s: calls.append(1) or {"n": len(calls)})  # type: ignore[arg-type]
    cache.get()
    cache.get()
    assert len(calls) == 2
    cache = StatusCache(None, ttl_s=60, builder=lambda s: calls.append(1) or {})  # type: ignore[arg-type]
    cache.get(), cache.get()
    assert len(calls) == 3
    # A complete setup is kept longer than an incomplete one.
    cache = StatusCache(None, ttl_s=-1.0, complete_ttl_s=60, builder=lambda s: calls.append(1) or {"setup_complete": True})  # type: ignore[arg-type]
    cache.get(), cache.get()
    assert len(calls) == 4
    cache.invalidate()
    cache.get()
    assert len(calls) == 5


# =================================================================================================================
# Backups (I22)
# =================================================================================================================

VID = "44444444-4444-4444-8444-444444444444"


def library(resolver: PathResolver, video_id: str = VID, title: str = "Gradient descent") -> None:
    with closing(connect(resolver.db_path)) as conn:
        conn.execute("INSERT INTO videos (video_id, sha256, source_type, original_filename, title, size_bytes, original_path)"
                     " VALUES (?, ?, 'upload', ?, ?, 1, ?)",
                     (video_id, "0" * 64, f"{title}.mp4", title, f"local-storage/videos/{video_id}/source.mp4"))
        conn.commit()
    seed_lecture(resolver, video_id)
    poster = resolver.physical(f"local-storage/videos/{video_id}/poster.webp")
    poster.write_bytes(b"poster " + video_id.encode())


def objects(folder: Path) -> set[str]:
    return {p.name for p in (folder / "objects").rglob("*") if p.is_file()}


def test_a_backup_set_follows_the_layout_and_leaves_out_media(settings: Settings, storage: PathResolver, tmp_path: Path) -> None:
    library(storage)
    folder = tmp_path / "backups"
    folder.mkdir()
    result = engine.run_backup(storage, folder, 7)
    manifest = json.loads((folder / "sets" / result.set_name / "manifest.json").read_text(encoding="utf-8"))
    paths = set(manifest["files"])
    assert "local-storage/db/wele.sqlite3" in paths
    assert any(p.startswith(f"local-storage/artifacts/{VID}/") for p in paths)
    assert any(p.startswith(f"local-storage/frames/{VID}/thumbs/") for p in paths)
    assert f"local-storage/videos/{VID}/poster.webp" in paths
    assert not any(p.endswith(("source.mp4", "playback.mp4", ".wav")) for p in paths)
    for entry in manifest["files"].values():
        assert (folder / "objects" / entry["sha256"][:2] / entry["sha256"]).is_file()
    assert len(result.set_name) == 16 and result.set_name.endswith("Z")
    assert result.files_total == len(paths) and result.bytes_new > 0 and result.bytes_total >= result.bytes_new
    # The SQLite copy is a working database.
    db_entry = manifest["files"]["local-storage/db/wele.sqlite3"]
    with closing(sqlite3.connect(folder / "objects" / db_entry["sha256"][:2] / db_entry["sha256"])) as copy:
        assert copy.execute("SELECT title FROM videos").fetchone()[0] == "Gradient descent"


def test_a_second_run_copies_only_what_changed(settings: Settings, storage: PathResolver, tmp_path: Path) -> None:
    library(storage)
    folder = tmp_path / "backups"
    folder.mkdir()
    first = engine.run_backup(storage, folder, 7, now=datetime(2026, 11, 9, 2, 0, tzinfo=timezone.utc))
    before = objects(folder)
    thumb = next(storage.physical(f"local-storage/frames/{VID}/thumbs").iterdir())
    thumb.write_bytes(b"a new thumbnail")
    second = engine.run_backup(storage, folder, 7, now=datetime(2026, 11, 10, 2, 0, tzinfo=timezone.utc))
    added = objects(folder) - before
    # Only the changed thumbnail and the database (its online copy differs byte for byte at most) are new.
    assert len(added) <= 2
    assert second.bytes_new < first.bytes_new
    assert second.bytes_new <= len(b"a new thumbnail") + storage.db_path.stat().st_size + 8192
    third = engine.run_backup(storage, folder, 7, now=datetime(2026, 11, 11, 2, 0, tzinfo=timezone.utc))
    assert third.bytes_new <= storage.db_path.stat().st_size + 8192  # nothing but possibly the database
    assert engine.BackupStore(folder).set_names() == ["20261109T020000Z", "20261110T020000Z", "20261111T020000Z"]


def test_retention_deletes_old_sets_and_unreferenced_objects(settings: Settings, storage: PathResolver, tmp_path: Path) -> None:
    library(storage)
    folder = tmp_path / "backups"
    folder.mkdir()
    thumbs = storage.physical(f"local-storage/frames/{VID}/thumbs")
    versions: list[str] = []
    for day in range(1, 5):
        thumb = next(thumbs.iterdir())
        thumb.write_bytes(f"thumbnail version {day}".encode())
        versions.append(engine.sha256_file(thumb))
        result = engine.run_backup(storage, folder, 2, now=datetime(2026, 11, day, 2, 0, tzinfo=timezone.utc))
    store = engine.BackupStore(folder)
    assert store.set_names() == ["20261103T020000Z", "20261104T020000Z"]
    assert set(result.deleted_sets) == {"20261102T020000Z"} and result.deleted_objects >= 1
    kept = objects(folder)
    assert versions[0] not in kept and versions[1] not in kept  # only the old sets used them
    assert versions[2] in kept and versions[3] in kept
    referenced = {e["sha256"] for n in store.set_names() for e in store.manifest(n)["files"].values()}
    assert kept == referenced  # nothing unreferenced is left


def test_the_backup_target_is_checked(settings: Settings, storage: PathResolver, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(engine.BackupTargetUnavailable, match="does not exist"):
        engine.check_target(tmp_path / "missing", storage)
    (storage.data_root / "backups-inside").mkdir()
    with pytest.raises(engine.BackupTargetUnavailable, match="outside the data root"):
        engine.check_target(storage.data_root / "backups-inside", storage)
    with pytest.raises(engine.BackupTargetUnavailable):
        engine.check_target(None, storage)
    onedrive = tmp_path / "OneDrive" / "WeLe-backups"
    onedrive.mkdir(parents=True)
    monkeypatch.setenv("OneDrive", str(tmp_path / "OneDrive"))
    warnings = engine.check_target(onedrive, storage)
    assert warnings and "OneDrive" in warnings[0]  # a warning, not a refusal


def backup_worker(settings: Settings, resolver: PathResolver, server: QdrantServer | None = None) -> Worker:
    registry = StageRegistry()
    register_indexing(registry)
    backup_jobs.register_backup(registry)
    worker = Worker(settings, resolver, registry=registry, worker_id="worker-backup", sampler=None)
    worker.translation_backends = FakeTranslation(worker)  # type: ignore[attr-defined]
    worker.embedding_backends = FakeEmbedding(worker)  # type: ignore[attr-defined]
    if server is not None:
        worker.qdrant_factory = server.client  # type: ignore[attr-defined]
    return worker


def run_next(worker: Worker) -> str:
    job = worker.lease_next_job()
    assert job is not None
    return worker.run_job(job)


def test_backups_through_the_api_and_the_worker(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    resolver = prepare_storage(settings).resolver
    library(resolver)
    folder = tmp_path / "backups"
    with api_for(settings) as client:
        response = client.post("/api/v1/backups")
        assert response.status_code == 409 and "No backup folder" in response.json()["error"]["message"]
        bad = client.patch("/api/v1/settings", json={"backup_folder": str(tmp_path / "missing")})
        assert bad.status_code == 422 and "does not exist" in bad.text
        inside = client.patch("/api/v1/settings", json={"backup_folder": str(resolver.data_root / "db")})
        assert inside.status_code == 422 and "outside the data root" in inside.text
        folder.mkdir()
        assert client.patch("/api/v1/settings", json={"backup_folder": str(folder), "backup_keep": 3}).status_code == 200
        response = client.post("/api/v1/backups")
        assert response.status_code == 202
        validate("api.schema.json", "Job", response.json())
        assert response.json()["job_type"] == "backup"
        assert client.post("/api/v1/backups").status_code == 409  # already queued
        worker = backup_worker(settings, resolver)  # Qdrant is down: the set has no snapshot, with a warning
        assert run_next(worker) == "succeeded"
        runs = client.get("/api/v1/backups").json()
        for run in runs:
            validate("api.schema.json", "BackupRun", run)
        assert runs[0]["status"] == "succeeded" and runs[0]["set_name"] and runs[0]["files_total"] > 0
        warning = sql(resolver, "SELECT message FROM job_events WHERE event_type = 'error' AND level = 'warning'")
        assert warning and "No Qdrant snapshot" in warning[0]["message"]
        # The drive goes away: the run fails with E_BACKUP_TARGET_UNAVAILABLE (and will be retried).
        shutil.rmtree(folder)
        assert client.post("/api/v1/backups").status_code == 202
        assert run_next(worker) == "failed"
        runs = client.get("/api/v1/backups").json()
        assert runs[0]["status"] == "failed" and runs[0]["error"]["code"] == "E_BACKUP_TARGET_UNAVAILABLE"
        (job,) = sql(resolver, "SELECT * FROM jobs WHERE job_type = 'backup' ORDER BY created_at DESC LIMIT 1")
        assert job["error_code"] == "E_BACKUP_TARGET_UNAVAILABLE"
        assert sql(resolver, "SELECT COUNT(*) AS n FROM job_events WHERE event_type = 'retry_scheduled' AND job_id = ?", job["job_id"])[0]["n"] == 1


def test_the_nightly_backup_is_queued_once_a_day(settings: Settings, storage: PathResolver, tmp_path: Path) -> None:
    folder = tmp_path / "backups"
    folder.mkdir()
    worker = Worker(settings, storage, registry=StageRegistry(), worker_id="w", sampler=None)
    clock = {"now": datetime(2026, 11, 9, 1, 0, tzinfo=timezone.utc)}
    scheduler = backup_jobs.BackupScheduler(worker, check_s=0, now=lambda: clock["now"])
    with closing(connect(storage.db_path)) as conn:
        app_settings.set_values(conn, {"backup_folder": str(folder)})
    assert scheduler.check() is None  # no time set: off
    with closing(connect(storage.db_path)) as conn:
        app_settings.set_values(conn, {"backup_time": "02:00"})
        conn.execute("UPDATE app_settings SET updated_at = '2026-11-08T00:00:00.000Z' WHERE key = 'backup_time'")
        conn.commit()
    # 01:00 UTC: yesterday's 02:00 slot is due (the time was set before it), so a missed night is caught up.
    first = scheduler.check()
    assert first is not None
    assert scheduler.check() is None  # one is queued already
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE jobs SET status = 'succeeded', created_at = '2026-11-09T01:00:00.000Z'")
        conn.commit()
    clock["now"] = datetime(2026, 11, 9, 1, 59, tzinfo=timezone.utc)
    assert scheduler.check() is None  # before today's slot
    clock["now"] = datetime(2026, 11, 9, 2, 1, tzinfo=timezone.utc)
    assert scheduler.check() is not None  # today's slot


def test_a_backup_waits_for_the_running_job(settings: Settings, storage: PathResolver, tmp_path: Path) -> None:
    """The worker runs one job at a time: a backup that comes due during another job is queued behind it."""
    folder = tmp_path / "backups"
    folder.mkdir()
    with closing(connect(storage.db_path)) as conn:
        app_settings.set_values(conn, {"backup_folder": str(folder)})
        conn.execute("INSERT INTO jobs (job_id, job_type, status, created_at) VALUES ('33333333-3333-4333-8333-333333333333', 'storage_reclaim', 'running', '2026-11-09T00:00:00.000Z')")
        conn.commit()
        backup_job = backup_jobs.queue_backup(conn, reason="scheduled")
        conn.commit()
    worker = Worker(settings, storage, registry=StageRegistry(), worker_id="w", sampler=None)
    # The running job keeps its lease; the next job the worker takes after it is the backup.
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE jobs SET lease_expires_at = '2999-01-01T00:00:00.000Z' WHERE job_type = 'storage_reclaim'")
        conn.commit()
    job = worker.lease_next_job()
    assert job is not None and job["job_id"] == backup_job


def test_due_since_follows_the_local_clock() -> None:
    tz = timezone(timedelta(hours=4))
    assert backup_jobs.due_since(None, datetime(2026, 11, 9, 12, 0, tzinfo=tz)) is None
    assert backup_jobs.due_since("02:00", datetime(2026, 11, 9, 12, 0, tzinfo=tz)) == datetime(2026, 11, 8, 22, 0, tzinfo=timezone.utc)
    assert backup_jobs.due_since("23:30", datetime(2026, 11, 9, 12, 0, tzinfo=tz)) == datetime(2026, 11, 8, 19, 30, tzinfo=timezone.utc)


def test_restore_refuses_while_wele_is_running() -> None:
    assert restore.running_parts(8000, probe=lambda url: True, processes=lambda: []) == ["the WeLe API answers on http://127.0.0.1:8000"]
    found = restore.running_parts(8000, probe=lambda url: False, processes=lambda: [(4242, "python -m wele.worker.main")])
    assert found == ["process 4242: python -m wele.worker.main"]
    assert restore.running_parts(8000, probe=lambda url: False, processes=lambda: [(os.getpid(), "wele backup restore")]) == []


def test_the_restore_command_refuses_while_wele_is_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from wele.cli import app

    monkeypatch.setenv("WELE_DATA_ROOT", str(tmp_path / "local-storage"))
    (tmp_path / "none.env").write_text("", encoding="utf-8")
    monkeypatch.setenv("WELE_ENV_FILE", str(tmp_path / "none.env"))
    monkeypatch.setattr(restore, "running_parts", lambda port: ["process 1: wele-worker"])
    result = CliRunner().invoke(app, ["backup", "restore", "--set", "20261109T020000Z", "--folder", str(tmp_path), "--yes"])
    assert result.exit_code == 3 and "WeLe is running" in result.output


def test_a_damaged_object_stops_the_restore_before_anything_changes(settings: Settings, storage: PathResolver, tmp_path: Path) -> None:
    library(storage)
    folder = tmp_path / "backups"
    folder.mkdir()
    result = engine.run_backup(storage, folder, 7)
    store = engine.BackupStore(folder)
    victim = next(e for p, e in store.manifest(result.set_name)["files"].items() if "/artifacts/" in p)
    store.object_path(victim["sha256"]).write_bytes(b"bit rot")
    fresh = prepare_storage(make_settings(tmp_path / "fresh")).resolver
    before = fresh.db_path.read_bytes()
    from wele.errors import WeleError

    with pytest.raises(WeleError, match="damaged"):
        restore.restore_files(fresh, folder, result.set_name)
    assert fresh.db_path.read_bytes() == before and not list(fresh.physical("local-storage/artifacts").rglob("*.json"))


def _snapshot(resolver: PathResolver) -> dict[str, bytes]:
    root = resolver.physical("local-storage")
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
            if p.is_file() and not p.relative_to(root).as_posix().startswith(("tmp/", "logs/"))}


def test_a_restore_that_fails_halfway_puts_the_data_root_back(settings: Settings, storage: PathResolver, tmp_path: Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """ARCH-06: the old restore deleted artifacts/ and frames/ first, so a failure while moving the staged files in
    left a new database beside half a library. Now the old trees and files are kept aside until the end."""
    library(storage, title="The backed-up lecture")
    folder = tmp_path / "backups"
    folder.mkdir()
    result = engine.run_backup(storage, folder, 7)
    # The live library moves on after the backup: another video, and the first one's poster changed.
    library(storage, video_id="55555555-5555-4555-8555-555555555555", title="Added after the backup")
    storage.physical(f"local-storage/videos/{VID}/poster.webp").write_bytes(b"a newer poster")
    before = _snapshot(storage)
    assert any(name.startswith("artifacts/55555555") for name in before)

    real_replace = os.replace
    moved: list[str] = []

    def failing_replace(src: Any, dst: Any) -> None:
        if "restore-" in Path(src).as_posix() and "/frames/" in Path(dst).as_posix():
            moved.append(str(dst))
            if len(moved) == 2:
                raise OSError("The disk was removed")
        real_replace(src, dst)

    monkeypatch.setattr(restore.os, "replace", failing_replace)
    with pytest.raises(OSError, match="disk was removed"):
        restore.restore_files(storage, folder, result.set_name)
    monkeypatch.setattr(restore.os, "replace", real_replace)
    assert len(moved) == 2  # it failed in the middle of the swap, not before it
    assert _snapshot(storage) == before
    assert not [p for p in storage.physical("local-storage").rglob("*pre-restore*")]  # nothing left aside


def test_a_restore_keeps_the_old_database_and_its_journal(settings: Settings, storage: PathResolver, tmp_path: Path) -> None:
    library(storage)
    folder = tmp_path / "backups"
    folder.mkdir()
    result = engine.run_backup(storage, folder, 7)
    wal = Path(f"{storage.db_path}-wal")
    wal.write_bytes(b"pages not yet in the database")
    report = restore.restore_files(storage, folder, result.set_name)
    assert report.kept_database is not None and report.kept_database.is_file()
    assert Path(f"{report.kept_database}-wal").read_bytes() == b"pages not yet in the database"  # kept with it, not deleted
    assert not wal.exists()
    assert not [p for p in storage.physical("local-storage").rglob("*pre-restore*") if p.is_dir()]  # old trees removed at the end


def test_a_restored_library_answers_the_same(tmp_path: Path, qdrant: QdrantServer) -> None:  # noqa: F811
    """Back up an indexed library (with its Qdrant snapshot), restore it into a fresh data root with its own Qdrant,
    once from the snapshot and once by rebuilding: the same questions retrieve the same records."""
    if qdrant_exe() is None:
        pytest.skip("Qdrant is not installed")
    from retrieval_helpers import hybrid_ids

    from wele.vectordb.rebuild import GpuEmbedder, rebuild_index

    a_settings = make_settings(tmp_path / "a", qdrant.url)
    a = prepare_storage(a_settings).resolver
    worker = backup_worker(a_settings, a, qdrant)
    library(a)
    with closing(connect(a.db_path)) as conn:
        jobs.create_rerun(conn, VID, "pivot_translation")
        conn.commit()
    assert run_next(worker) == "succeeded"
    assert sql(a, "SELECT status FROM videos")[0]["status"] == "ready"
    folder = tmp_path / "backups"
    folder.mkdir()
    with closing(connect(a.db_path)) as conn:
        app_settings.set_values(conn, {"backup_folder": str(folder)})
        backup_jobs.queue_backup(conn, reason="manual")
        conn.commit()
    assert run_next(worker) == "succeeded"
    store = engine.BackupStore(folder)
    (set_name,) = store.set_names()
    assert store.snapshot_info()["set_name"] == set_name  # type: ignore[index]
    questions = ("What is said about the learning rate?", "gradient descent", "अब हम एक उदाहरण देखते हैं", "Bye.")
    with _client(qdrant) as client_a:
        expected = {question: hybrid_ids(client_a, VID, question) for question in questions}
    assert all(expected.values())

    for how in ("snapshot", "rebuild"):
        short = Path(tempfile.mkdtemp(prefix="wr"))
        second = QdrantServer(short)
        try:
            b_settings = make_settings(tmp_path / f"b-{how}", second.url)
            b = prepare_storage(b_settings).resolver
            report = restore.restore_files(b, folder, set_name)
            prepare_storage(b_settings)
            assert sql(b, "SELECT title, status FROM videos")[0]["title"] == "Gradient descent"
            assert ArtifactStore(b).read_data(VID, "records") == ArtifactStore(a).read_data(VID, "records")
            assert b.physical(f"local-storage/videos/{VID}/poster.webp").read_bytes() == a.physical(f"local-storage/videos/{VID}/poster.webp").read_bytes()
            assert not b.physical(f"local-storage/videos/{VID}/source.mp4").exists()  # originals are not in backups
            with _client(second) as client_b:
                if how == "snapshot":
                    assert restore.restore_snapshot(client_b, folder, report) is True
                else:
                    # Backups never hold videos: the user puts the originals they kept back before rebuilding.
                    assert {p for _, p in restore.missing_media(b)} == {f"local-storage/videos/{VID}/source.mp4",
                                                                       f"local-storage/videos/{VID}/playback.mp4"}
                    for name in ("source.mp4", "playback.mp4"):
                        shutil.copy(a.physical(f"local-storage/videos/{VID}/{name}"), b.physical(f"local-storage/videos/{VID}/{name}"))
                    assert restore.missing_media(b) == []
                    rebuild_index(b_settings, b, client_b, GpuEmbedder(b_settings, b, lambda: FakeEmbedder(None)), EMBED_REF)
                for question, ranked in expected.items():
                    got = hybrid_ids(client_b, VID, question)
                    assert sorted(got) == sorted(ranked) and got[:3] == ranked[:3], (how, question)
        finally:
            second.stop()
            shutil.rmtree(short, ignore_errors=True)


class _client:
    def __init__(self, server: QdrantServer) -> None:
        self.c = server.client()

    def __enter__(self) -> Any:
        return self.c

    def __exit__(self, *exc: object) -> None:
        self.c.close()


# =================================================================================================================
# Diagnostics (I23)
# =================================================================================================================

TITLE = "Secret Lecture Title ரகசியம்"
FILENAME = "my-private-recording-2026.mp4"
QUESTION = "What did the professor say about my thesis draft?"


def private_library(resolver: PathResolver) -> None:
    library(resolver, VID, TITLE)
    with closing(connect(resolver.db_path)) as conn:
        conn.execute("UPDATE videos SET original_filename = ?, source_url = 'https://www.youtube.com/watch?v=PRIVATEID12' WHERE video_id = ?",
                     (FILENAME, VID))
        conn.execute("INSERT INTO qa_turns (turn_id, status, scope, video_id, question_text, question_mode, answer_text)"
                     " VALUES ('22222222-2222-4222-8222-222222222222', 'completed', 'video', ?, ?, 'typed', 'The secret answer about gradients')",
                     (VID, QUESTION))
        conn.execute("INSERT INTO jobs (job_id, job_type, video_id, status, params, error_message) VALUES"
                     " ('11111111-1111-4111-8111-111111111111', 'ingest', ?, 'failed', ?, ?)",
                     (VID, json.dumps({"title": TITLE}), f"Could not read {FILENAME}"))
        from wele.worker.events import emit_event

        emit_event(conn, "qa_completed", "answered", turn_id="22222222-2222-4222-8222-222222222222",
                   data={"turn": {"question_text": QUESTION, "answer": "The secret answer about gradients"}})
        emit_event(conn, "status_changed", f"Imported {TITLE}", video_id=VID, data={"title": TITLE, "scope": "video"})
        conn.commit()
    logs = resolver.physical("local-storage/logs")
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "api.log").write_text(f"2026-11-09 INFO registered {FILENAME} as {TITLE}\n"
                                  f"2026-11-09 INFO question: {QUESTION}\nauth token={TOKEN}\n", encoding="utf-8")
    old = logs / "api.log.2026-10-01"
    old.write_text("an old log line", encoding="utf-8")
    long_ago = time.time() - 30 * 86400
    os.utime(old, (long_ago, long_ago))


def test_the_diagnostics_bundle_contains_nothing_private(settings: Settings, storage: PathResolver) -> None:
    private_library(storage)
    transcript = "Today we discuss gradient descent."
    assert transcript in json.dumps(ArtifactStore(storage).read_data(VID, "asr_segments"))  # the fixture has it ...
    result = diagnostics.build_bundle(settings, storage, doctor={"checks": [], "models": []})
    assert result.path == storage.physical(f"local-storage/diagnostics/{result.diagnostics_id}.zip")
    with zipfile.ZipFile(result.path) as zf:
        names = set(zf.namelist())
        everything = "\n".join(zf.read(n).decode("utf-8") for n in names)
    assert {"README.txt", "doctor.json", "versions.json", "settings.json", "models.json", "gpu.json", "job_stages.json",
            "job_events.json", "network_events.json", "logs/api.log"} <= names
    assert "logs/api.log.2026-10-01" not in names  # older than 7 days
    for secret in (TITLE, "Secret Lecture Title", FILENAME, "my-private-recording-2026", QUESTION, "The secret answer about gradients",
                   transcript, "PRIVATEID12", TOKEN, "ரகசியம்"):
        assert secret not in everything, secret
    assert f"<video:{VID}>" in everything  # replaced by the ID
    events = json.loads(zipfile.ZipFile(result.path).read("job_events.json"))
    qa = [e for e in events if e["event_type"] == "qa_completed"]
    assert qa and qa[0]["data"] is None
    assert str(Path.home()).lower() not in everything.lower()  # the Windows user name in every path (SEC-10)
    assert str(Path.home()).replace("\\", "\\\\").lower() not in everything.lower()


def test_the_scrubber_removes_the_profile_folder_in_every_form() -> None:
    home = Path("C:\\Users\\Asha Rao")
    scrub = diagnostics.Scrubber({}, home=home)
    line = ('data_root C:\\Users\\Asha Rao\\WeLe, json "C:\\\\Users\\\\Asha Rao\\\\WeLe", posix c:/users/asha rao/.cache, '
            "other C:\\Users\\Public")
    assert scrub(line) == ('data_root <home>\\WeLe, json "<home>\\\\WeLe", posix <home>/.cache, '
                           "other C:\\Users\\Public")


def test_the_scrubber_is_one_pass_and_leaves_short_titles() -> None:
    """SEC-10 / ADR-0023: one pass, longest first, so no label is rewritten; strings under 8 characters ("video", "error")
    are ordinary log words and stay, which keeps the logs readable."""
    scrub = diagnostics.Scrubber({"video": "<video:a1>", "Gradient descent lecture": "<video:b2>", "Gradient": "<video:c3>",
                                  "error": "<video:d4>"}, home=Path("C:\\Users\\nobody-here"))
    out = scrub("Gradient descent lecture, then Gradient, then the video; an error was logged.")
    assert out == "<video:b2>, then <video:c3>, then the video; an error was logged."


def test_diagnostics_through_the_api_download_and_expiry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path)
    resolver = prepare_storage(settings).resolver
    private_library(resolver)
    monkeypatch.setattr(diagnostics, "_doctor", lambda s: {"checks": [], "models": []})
    with api_for(settings) as client:
        response = client.post("/api/v1/diagnostics")
        assert response.status_code == 201
        body = response.json()
        validate("api.schema.json", "DiagnosticsResult", body)
        assert body["download_url"] == f"/media/diagnostics/{body['diagnostics_id']}"
        created, expires = (datetime.strptime(body[k], "%Y-%m-%dT%H:%M:%S.%fZ") for k in ("created_at", "expires_at"))
        assert expires - created == timedelta(days=7)
        download = client.get(body["download_url"])
        assert download.status_code == 200 and download.headers["content-type"] == "application/zip"
        assert "attachment" in download.headers["content-disposition"]
        assert TITLE.encode() not in download.content
        assert client.get("/media/diagnostics/not-an-id").status_code == 404
        path = resolver.physical(f"local-storage/diagnostics/{body['diagnostics_id']}.zip")
        eight_days = time.time() - 8 * 86400
        os.utime(path, (eight_days, eight_days))
        assert client.get(body["download_url"]).status_code == 404
    assert diagnostics.delete_expired(resolver) == 1 and not path.exists()


def test_the_diagnostics_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from wele.cli import app

    monkeypatch.setenv("WELE_DATA_ROOT", str(tmp_path / "local-storage"))
    (tmp_path / "none.env").write_text("", encoding="utf-8")
    monkeypatch.setenv("WELE_ENV_FILE", str(tmp_path / "none.env"))
    monkeypatch.setattr(diagnostics, "_doctor", lambda s: {"checks": [], "models": []})
    result = CliRunner().invoke(app, ["diagnostics"])
    assert result.exit_code == 0, result.output
    assert list((tmp_path / "local-storage" / "diagnostics").glob("*.zip"))


# ADR-0026: videos in backups, and no snapshot when nothing changed ---------------------------------------------------

class CountingSnapshot:
    def __init__(self) -> None:
        self.taken = 0
        self.points = 119

    def fingerprint(self) -> dict[str, Any]:
        return {"collection": "video_chunks__bge-m3__v1", "points": self.points}

    def take(self, target: Path) -> str:
        self.taken += 1
        target.write_bytes(b"snapshot %d" % self.taken)
        return "video_chunks__bge-m3__v1"


def test_backups_hold_the_originals_only_when_asked_and_once(settings: Settings, storage: PathResolver, tmp_path: Path) -> None:
    library(storage)
    original = storage.physical(f"local-storage/videos/{VID}/source.mp4")
    original.write_bytes(b"the lecture itself" * 1000)
    folder = tmp_path / "backups"
    folder.mkdir()
    without = engine.run_backup(storage, folder, 7)
    assert f"local-storage/videos/{VID}/source.mp4" not in engine.BackupStore(folder).manifest(without.set_name)["files"]
    first = engine.run_backup(storage, folder, 7, include_media=True, now=datetime(2026, 11, 13, 2, 0, tzinfo=timezone.utc))
    entry = engine.BackupStore(folder).manifest(first.set_name)["files"][f"local-storage/videos/{VID}/source.mp4"]
    assert entry["size"] == original.stat().st_size and first.bytes_new >= entry["size"]
    second = engine.run_backup(storage, folder, 7, include_media=True, now=datetime(2026, 11, 14, 2, 0, tzinfo=timezone.utc))
    assert second.bytes_new < entry["size"]  # the lecture is not copied again
    fresh = prepare_storage(make_settings(tmp_path / "fresh")).resolver
    restore.restore_files(fresh, folder, second.set_name)
    assert fresh.physical(f"local-storage/videos/{VID}/source.mp4").read_bytes() == original.read_bytes()


def test_the_snapshot_is_reused_until_the_index_changes(settings: Settings, storage: PathResolver, tmp_path: Path) -> None:
    library(storage)
    folder = tmp_path / "backups"
    folder.mkdir()
    snap = CountingSnapshot()
    first = engine.run_backup(storage, folder, 7, snapshot=snap, now=datetime(2026, 11, 13, 2, 0, tzinfo=timezone.utc))
    second = engine.run_backup(storage, folder, 7, snapshot=snap, now=datetime(2026, 11, 14, 2, 0, tzinfo=timezone.utc))
    assert snap.taken == 1 and second.snapshot == "video_chunks__bge-m3__v1"
    info = engine.BackupStore(folder).snapshot_info()
    assert info["set_name"] == second.set_name and info["taken_for"] == first.set_name  # restoring the new set uses it
    snap.points = 120  # a video was indexed
    engine.run_backup(storage, folder, 7, snapshot=snap, now=datetime(2026, 11, 15, 2, 0, tzinfo=timezone.utc))
    assert snap.taken == 2
