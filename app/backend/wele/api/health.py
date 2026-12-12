"""``GET /api/v1/health``: what is running, the offline guard, free disk (REST_API "System and settings")."""

from __future__ import annotations

import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from wele import PIPELINE_VERSION, __version__
from wele.api.state import ApiState
from wele.contracts import api
from wele.storage.migrate import current_version
from wele.system import find_executable, probe_http, read_gpu_info

# Short on purpose: a closed loopback port can take Windows about 2 s to refuse, and /health is polled.
_PROBE_TIMEOUT_S = 0.75


def _state(ok: bool, detail: str | None = None) -> api.ServiceState:
    return api.ServiceState(status="ok" if ok else "unavailable", detail=detail)


def _sqlite(state: ApiState) -> api.ServiceState:
    try:
        with state.db() as conn:
            conn.execute("SELECT 1").fetchone()
            return _state(True, f"schema version {current_version(conn)}")
    except (sqlite3.Error, OSError) as error:
        return _state(False, str(error)[:200])


def _service(state: ApiState, component: str, base_url: str, path: str) -> api.ServiceState:
    probe = probe_http(state.client(component), base_url, path, timeout=_PROBE_TIMEOUT_S)
    return _state(probe.ok, probe.detail)


def _ffmpeg(state: ApiState) -> api.ServiceState:
    exe = find_executable("ffmpeg", state.settings.ffmpeg_path)
    if exe is None:
        return _state(False, "ffmpeg not found; add its bin folder to PATH or set WELE_FFMPEG_PATH")
    return _state(True, str(exe))


def _gpu() -> api.ServiceState:
    info = read_gpu_info()
    if info is None:
        return _state(False, "no NVIDIA GPU or driver found (nvidia-smi)")
    return _state(True, f"{info.name}, driver {info.driver_version}")


def _free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def build_health(state: ApiState) -> api.Health:
    # The slow looks (two HTTP probes, nvidia-smi) run side by side.
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="health") as pool:
        qdrant = pool.submit(_service, state, "qdrant", state.settings.qdrant_url, "/readyz")
        ollama = pool.submit(_service, state, "ollama", state.settings.ollama_url, "/api/version")
        gpu = pool.submit(_gpu)
        services = api.Services(
            sqlite=_sqlite(state),
            qdrant=qdrant.result(),
            ollama=ollama.result(),
            ffmpeg=_ffmpeg(state),
            gpu=gpu.result(),
        )
    guard = state.guard
    self_test = guard.last_self_test
    guard_ok = (not guard.enabled) or (self_test is not None and self_test.passed)
    states = [services.sqlite, services.qdrant, services.ollama, services.ffmpeg, services.gpu]
    overall: Literal["ok", "degraded", "down"]
    if services.sqlite.status != "ok":
        overall = "down"
    elif all(s.status == "ok" for s in states) and guard_ok:
        overall = "ok"
    else:
        overall = "degraded"
    return api.Health(
        status=overall,
        version=__version__,
        pipeline_version=PIPELINE_VERSION,
        services=services,
        offline_guard=api.OfflineGuard(
            enabled=guard.enabled,
            # The time of the last self-test that passed; null if it never ran or failed.
            last_self_test_at=self_test.ran_at if self_test is not None and self_test.passed and guard.enabled else None,
            blocked_last_24h=guard.blocked_last_24h(),
        ),
        disk_free_bytes=_free_bytes(state.resolver.data_root),
        loaded_cpu_models=state.cpu_models.loaded(),
    )
