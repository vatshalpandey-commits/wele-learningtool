"""What the routes share: settings, the path resolver, the offline guard and guarded HTTP clients."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from sqlite3 import Connection
from typing import Any

import httpx
from fastapi import Request

from wele.auth import NonceStore
from wele.config import Settings
from wele.cpu_models import CpuModelRegistry
from wele.offline_guard import OfflineGuard
from wele.storage.db import open_db
from wele.storage.intakes import IntakeService
from wele.storage.paths import PathResolver
from wele.timeutil import utc_now
from wele.worker.telemetry import GpuSampler, NvmlSampler


@dataclass
class ApiState:
    settings: Settings
    resolver: PathResolver
    guard: OfflineGuard
    intakes: IntakeService | None = None
    session_token: str = ""  # this installation's token (wele.auth); set by create_app
    nonces: NonceStore = field(default_factory=NonceStore)  # single-use sign-in codes for browsers
    started_at: datetime = field(default_factory=utc_now)
    sse_heartbeat_s: float = 15.0  # a comment line this often on every event stream
    sse_poll_s: float = 0.1  # how often the one event poller checks the database (ADR-0024)
    broadcaster: Any = None  # the event poller (wele.api.broadcaster.EventBroadcaster), created on first use
    sampler: GpuSampler | None = None  # NVML; created on first use, tests put a fake here
    qa_backends: Any = None  # the answering backends (wele.qa.backends); created on first use, tests put fakes here
    qa: Any = None  # the answering service (wele.qa.service.QaService), created on first use
    voice: Any = None  # the voice transcriber (wele.asr.voice.VoiceTranscriber), created on first use
    voice_backends: Any = None  # tests put fake ASR backends here
    cpu_models: CpuModelRegistry = field(default_factory=CpuModelRegistry)  # what /health lists as loaded
    setup: Any = None  # the model_setup jobs (wele.operations.setup.ModelSetupJobs), created on first use; tests put a fake runner in
    setup_cache: Any = None  # the cached SetupStatus (wele.operations.setup.StatusCache)
    warm_models: bool = False  # load the question models ahead (ADR-0034); on for the real API (create_app background=True)
    _clients: dict[str, httpx.Client] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @contextmanager
    def db(self) -> Iterator[Connection]:
        """A connection for this request, opened and closed in the same thread. SQLite connections
        must not cross threads, so routes open their own instead of sharing one."""
        with open_db(self.resolver.db_path) as conn:
            yield conn

    def event_broadcaster(self) -> Any:
        """The one event poller of this process (ADR-0024)."""
        with self._lock:
            if self.broadcaster is None:
                from wele.api.broadcaster import EventBroadcaster

                self.broadcaster = EventBroadcaster(self.resolver.db_path, poll_s=self.sse_poll_s)
            return self.broadcaster

    def gpu_sampler(self) -> GpuSampler:
        with self._lock:
            if self.sampler is None:
                self.sampler = NvmlSampler()
            return self.sampler

    def client(self, component: str) -> httpx.Client:
        """A guarded HTTP client for ``component`` (``qdrant``, ``ollama``); created once, loopback only."""
        with self._lock:
            if component not in self._clients:
                self._clients[component] = self.guard.http_client(component)
            return self._clients[component]

    def qa_service(self) -> Any:
        """The answering service: one thread, a bounded queue, one question at a time."""
        with self._lock:
            if self.qa is None:
                from wele.qa.backends import DefaultQaBackends
                from wele.qa.service import QaService

                def backends() -> Any:
                    return self.qa_backends if self.qa_backends is not None else DefaultQaBackends(self.settings, self.guard, self.cpu_models)

                self.qa = QaService(self.settings, self.resolver, backends)
            return self.qa

    def warm_question_models(self) -> None:
        """ADR-0034: when the API starts and when a lecture opens, load the question models in the background."""
        if self.warm_models:
            self.qa_service().warm()

    def voice_transcriber(self) -> Any:
        """Voice questions on the CPU: its models load on first use and unload after 10 minutes idle."""
        with self._lock:
            if self.voice is None:
                from wele.asr.voice import VoiceTranscriber
                from wele.system import find_executable

                ffmpeg = find_executable("ffmpeg", self.settings.ffmpeg_path)
                self.voice = VoiceTranscriber(self.settings, self.voice_backends, ffmpeg=ffmpeg, registry=self.cpu_models)
            return self.voice

    def setup_status(self) -> Any:
        with self._lock:
            if self.setup_cache is None:
                from wele.operations.setup import StatusCache

                self.setup_cache = StatusCache(self.settings)
            return self.setup_cache

    def setup_jobs(self) -> Any:
        """Model downloads started by the first-run wizard (I21). They run in this process, which holds the token."""
        cache = self.setup_status()
        with self._lock:
            if self.setup is None:
                from wele.operations.setup import ModelSetupJobs

                self.setup = ModelSetupJobs(self.settings, self.resolver.db_path, self.guard, on_finish=cache.invalidate)
            return self.setup

    def close(self) -> None:
        if self.broadcaster is not None:
            self.broadcaster.stop()
        if self.qa is not None:
            self.qa.stop()
        if self.voice is not None:
            self.voice.close()
        with self._lock:
            for client in self._clients.values():
                client.close()
            self._clients.clear()


def get_state(request: Request) -> ApiState:
    state: ApiState = request.app.state.wele
    return state
