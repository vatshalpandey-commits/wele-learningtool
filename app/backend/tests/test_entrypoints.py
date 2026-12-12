"""The installed console scripts, run as real processes."""

from __future__ import annotations

import functools
import http.client
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import pytest
from conftest import TEST_TOKEN

from wele.config import load_settings
from wele.contracts.validate import validate
from wele.storage.bootstrap import prepare_storage
from wele.storage.db import connect
from wele.worker.stages import INGEST_STAGES

SCRIPTS = Path(sys.executable).parent


MODULES = {"wele": "wele.cli", "wele-api": "wele.api.main", "wele-worker": "wele.worker.main"}  # pyproject [project.scripts]


@functools.cache
def _launcher_runs(path: str) -> bool:
    """False when Windows Application Control (Smart App Control) refuses to start the console-script launcher.

    The launcher .exe is a small stub that runs the same ``main()`` as ``python -m <module>``. Windows can block that
    stub (WinError 4551) while still allowing Python, so the process behaviour is then tested through ``python -m``,
    which is also how the tray app starts the API and the worker."""
    try:
        probe = subprocess.Popen([path], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 env={**os.environ, "WELE_API_PORT": "99999"})  # an invalid port: it stops at once anyway
    except OSError as error:
        if getattr(error, "winerror", None) == 4551:
            return False
        raise
    probe.kill()
    probe.wait(timeout=30)
    return True


def script(name: str) -> list[str]:
    path = SCRIPTS / (name + (".exe" if os.name == "nt" else ""))
    if not path.exists():
        pytest.skip(f"{name} is not installed in this environment (run `uv sync`)")
    if _launcher_runs(str(path)):
        return [str(path)]
    return [sys.executable, "-m", MODULES[name]]


def free_port() -> int:
    with closing(socket.socket()) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def clean_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("WELE_", "HF_", "TRANSFORMERS_"))}
    token_file = tmp_path / "api.token"  # the process under test must never touch the developer's real token (ADR-0017)
    token_file.write_text(TEST_TOKEN, encoding="ascii")
    env.update(WELE_DATA_ROOT=str(tmp_path / "local-storage"), WELE_QDRANT_URL="http://127.0.0.1:1",
               WELE_OLLAMA_URL="http://127.0.0.1:1", WELE_TOKEN_FILE=str(token_file), PYTHONIOENCODING="utf-8", **extra)
    return env


def get(port: int, path: str, headers: dict[str, str] | None = None) -> tuple[int, dict | str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path, headers={"X-WeLe-Token": TEST_TOKEN, **(headers or {})})
        response = conn.getresponse()
        raw = response.read().decode("utf-8")
        try:
            return response.status, json.loads(raw)
        except ValueError:
            return response.status, raw
    finally:
        conn.close()


@contextmanager
def running(args: list[str], env: dict[str, str]) -> Iterator[subprocess.Popen[str]]:
    proc = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()


def wait_for_health(port: int, proc: subprocess.Popen[str], timeout: float = 40.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(f"wele-api exited early with {proc.returncode}: {proc.stdout.read() if proc.stdout else ''}")
        try:
            status, body = get(port, "/api/v1/health")
            if status == 200 and isinstance(body, dict):
                return body
        except OSError:
            pass
        time.sleep(0.25)
    pytest.fail("wele-api did not answer /api/v1/health in time")


def test_wele_api_serves_health_on_loopback_only(tmp_path: Path) -> None:
    port = free_port()
    env = clean_env(tmp_path, WELE_API_PORT=str(port))
    with running(script("wele-api"), env) as proc:
        health = wait_for_health(port, proc)
        validate("api.schema.json", "Health", health)
        assert health["services"]["sqlite"]["status"] == "ok"
        assert health["offline_guard"]["enabled"] is True
        assert health["offline_guard"]["last_self_test_at"], "the startup self-test passed"

        # the other endpoints, and the DNS-rebinding defence, work in the real server too
        assert get(port, "/api/v1/settings")[0] == 200
        assert len(get(port, "/api/v1/models")[1]) == 15  # type: ignore[arg-type]
        status, body = get(port, "/api/v1/health", {"Host": f"evil.example:{port}"})
        assert status == 403 and body["error"]["code"] == "E_FORBIDDEN"  # type: ignore[index]
        status, body = get(port, "/api/v1/health", {"X-WeLe-Token": "not-the-token"})
        assert status == 401 and body["error"]["code"] == "E_UNAUTHORIZED"  # type: ignore[index]

        # bound to 127.0.0.1 only: the PC's own network address is not listening
        lan = socket.gethostbyname(socket.gethostname())
        if not lan.startswith("127."):
            with closing(socket.socket()) as probe:
                probe.settimeout(1.0)
                assert probe.connect_ex((lan, port)) != 0

    log = (tmp_path / "local-storage" / "logs" / "api.log").read_text(encoding="utf-8")
    assert f"WeLe API 0.1.0 on http://127.0.0.1:{port}" in log
    assert "Offline guard self-test passed" in log


def test_wele_api_stops_with_a_clear_message_on_a_bad_value(tmp_path: Path) -> None:
    done = subprocess.run(
        script("wele-api"), env=clean_env(tmp_path, WELE_API_PORT="99999"), capture_output=True, text=True,
        encoding="utf-8", timeout=60, check=False,
    )
    assert done.returncode == 2
    assert "Invalid WeLe configuration" in done.stderr and "WELE_API_PORT" in done.stderr
    assert "Traceback" not in done.stderr
    assert not (tmp_path / "local-storage").exists(), "nothing is created when the configuration is invalid"


def test_wele_api_refuses_a_data_root_inside_onedrive(tmp_path: Path) -> None:
    env = clean_env(tmp_path)
    env["WELE_DATA_ROOT"] = str(tmp_path / "OneDrive" / "local-storage")
    done = subprocess.run(script("wele-api"), env=env, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert done.returncode == 2 and "OneDrive" in done.stderr and "Traceback" not in done.stderr


def _db_rows(path: Path, sql: str, *params: object) -> list[sqlite3.Row]:
    conn = connect(path, read_only=True)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def test_wele_worker_idles_sends_heartbeats_and_stops_gracefully(tmp_path: Path) -> None:
    # A queued ingest job and no stages built yet: with the dev flag every stage is skipped with a warning.
    env = clean_env(tmp_path, WELE_DEV_ALLOW_MISSING_STAGES="1", WELE_JOB_HEARTBEAT_S="1", WELE_JOB_LEASE_TTL_S="3",
                    WELE_WORKER_POLL_INTERVAL_S="0.2")
    settings = load_settings(env_file=None, data_root=tmp_path / "local-storage")
    resolver = prepare_storage(settings).resolver
    video_id, job_id = str(uuid.uuid4()), str(uuid.uuid4())
    conn = connect(resolver.db_path)
    conn.execute(
        "INSERT INTO videos (video_id, sha256, source_type, original_filename, title, size_bytes, original_path)"
        " VALUES (?, ?, 'upload', 'lecture.mp4', 'lecture', 1, ?)",
        (video_id, "ab" * 32, f"local-storage/videos/{video_id}/source.mp4"),
    )
    # Start at chaptering, the last ingest stage. The video has no records, so it only warns and succeeds.
    conn.execute("INSERT INTO jobs (job_id, job_type, video_id, from_stage) VALUES (?, 'rerun_stage', ?, 'chaptering')", (job_id, video_id))
    conn.close()
    (resolver.tmp_dir / "stale.part").write_bytes(b"left by a crashed run")

    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    proc = subprocess.Popen(script("wele-worker"), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", creationflags=flags)
    log_file = tmp_path / "local-storage" / "logs" / "worker.log"
    try:
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                pytest.fail(f"wele-worker exited early with {proc.returncode}: {proc.stdout.read() if proc.stdout else ''}")
            done = _db_rows(resolver.db_path, "SELECT status FROM jobs WHERE job_id = ?", job_id)[0]["status"]
            if done == "succeeded" and log_file.exists() and log_file.read_text("utf-8").count("Worker heartbeat: idle") >= 2:
                break
            time.sleep(0.25)
        else:
            pytest.fail("the worker did not finish the job and send two heartbeats in time")
        proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        assert proc.wait(timeout=20) == 0, "a graceful stop exits with code 0"
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate()

    stages = _db_rows(resolver.db_path, "SELECT stage, status FROM job_stages WHERE job_id = ? ORDER BY rowid", job_id)
    assert INGEST_STAGES[-1] == "chaptering"  # every ingest stage is built now
    assert [(r["stage"], r["status"]) for r in stages] == [("chaptering", "succeeded")]
    warnings = _db_rows(resolver.db_path, "SELECT stage, data FROM job_events WHERE job_id = ? AND level = 'warning'", job_id)
    assert [(r["stage"], json.loads(r["data"])["code"]) for r in warnings] == [("chaptering", "W_CHAPTERS_FAILED")]
    assert not (resolver.tmp_dir / "stale.part").exists(), "the worker emptied tmp/ when it started"
    log = log_file.read_text(encoding="utf-8")
    assert "ready" in log and "heartbeat every 1 s" in log and "Worker heartbeat: idle" in log
    assert "Received SIG" in log and "stopped" in log


def test_the_wele_command_runs_as_a_process(tmp_path: Path) -> None:
    env = clean_env(tmp_path)
    exe = script("wele")

    migrate = subprocess.run([*exe, "migrate"], env=env, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert migrate.returncode == 0, migrate.stderr
    assert "Applied: 0001_initial" in migrate.stdout and (tmp_path / "local-storage" / "db" / "wele.sqlite3").is_file()

    doctor = subprocess.run([*exe, "doctor", "--json"], env=env, capture_output=True, text=True, encoding="utf-8", timeout=120, check=False)
    assert doctor.returncode in (0, 1), doctor.stderr  # 1 when something is missing, which is expected on a bare PC
    report = json.loads(doctor.stdout)
    assert [r["check"] for r in report["checks"]][:3] == ["Python", "uv", "Node.js"]
    assert len(report["models"]) == 15
    assert all(r["status"] in ("ok", "warn", "fail") and (r["fix"] or r["status"] != "fail") for r in report["checks"] + report["models"])

    no_qdrant = {**env, "WELE_QDRANT_URL": "http://127.0.0.1:1"}  # never the developer's own Qdrant
    audit = subprocess.run([*exe, "audit"], env=no_qdrant, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert audit.returncode == 2 and "Qdrant is not reachable" in audit.stderr and "Traceback" not in audit.stderr

    bad = subprocess.run([*exe, "migrate"], env={**env, "WELE_API_PORT": "0"}, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    assert bad.returncode == 2 and "WELE_API_PORT" in bad.stderr and "Traceback" not in bad.stderr
