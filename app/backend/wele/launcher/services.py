"""The launcher's supervisor (I21, runbook section 7): starts and stops the WeLe stack in order.

Start:  Qdrant (from its own folder, so it finds ``config/config.yaml``; wait for ``/readyz``)
        → Ollama (checked only: never started or stopped, it is the user's app)
        → ``wele-worker`` → ``wele-api`` (wait for ``/api/v1/health``) → open http://localhost:<port>
Stop:   API, then the worker (it stops at its next batch boundary), then Qdrant. Only what this launcher started is
        stopped: a Qdrant or API that was already running is left alone.

Everything that touches the operating system goes through :class:`ProcessRunner` and the probe functions, so the
tests drive the order with fakes.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Literal, Protocol

import httpx

log = logging.getLogger("wele.launcher")

State = Literal["running", "starting", "stopped", "failed"]
SERVICES = ("qdrant", "ollama", "worker", "api")
LABELS = {"qdrant": "Qdrant", "ollama": "Ollama", "worker": "Worker", "api": "API"}

QDRANT_READY_S = 60.0
API_READY_S = 120.0
API_STOP_S = 20.0
WORKER_STOP_S = 900.0  # a worker finishes its current batch first; a long ASR batch can take minutes
QDRANT_STOP_S = 30.0


class Proc(Protocol):
    pid: int

    def poll(self) -> int | None: ...
    def request_stop(self) -> None: ...  # ask politely (Ctrl+Break)
    def kill(self) -> None: ...
    def wait(self, timeout: float) -> bool: ...  # True if it exited


class ProcessRunner(Protocol):
    def start(self, name: str, argv: list[str], *, cwd: Path, log_file: Path | None, env: dict[str, str] | None) -> Proc: ...


@dataclass
class ServiceStatus:
    state: State = "stopped"
    detail: str = ""
    external: bool = False  # running, but not started by this launcher


@dataclass
class Probes:
    """``qdrant_ready``, ``ollama_up`` and ``api_healthy`` answer True/False; tests replace them."""

    qdrant_ready: Callable[[], bool]
    ollama_up: Callable[[], bool]
    api_healthy: Callable[[], bool]


def http_probes(qdrant_url: str, ollama_url: str, api_port: int, token: Callable[[], str | None] = lambda: None) -> Probes:
    """``token`` gives this installation's session token: the API's health route answers only to a caller that holds it."""
    from wele import auth
    from wele.offline_guard import OfflineGuard

    client = OfflineGuard(enabled=True).http_client("launcher", timeout=2.0)

    def ok(url: str, *, signed: bool = False) -> bool:
        try:
            held = token() if signed else None
            return client.get(url, headers={auth.HEADER: held} if held else None).status_code == 200
        except httpx.HTTPError:
            return False

    return Probes(
        qdrant_ready=lambda: ok(qdrant_url.rstrip("/") + "/readyz"),
        ollama_up=lambda: ok(ollama_url.rstrip("/") + "/api/version"),
        api_healthy=lambda: ok(f"http://127.0.0.1:{api_port}/api/v1/health", signed=True),
    )


@dataclass
class StackConfig:
    qdrant_exe: Path
    api_port: int
    logs_dir: Path
    python: Path = field(default_factory=lambda: python_executable())
    repo_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[4])

    token_file: Path | None = None  # where the session token is (wele.auth.token_path)

    @property
    def url(self) -> str:
        return f"http://localhost:{self.api_port}"

    def browser_url(self) -> str:
        """The address to open: a single-use sign-in link when the API gives one, else the plain address."""
        from wele import auth

        if self.token_file is None:
            return self.url
        return auth.browser_url(self.api_port, auth.read_token(self.token_file))


def python_executable() -> Path:
    """``python.exe`` next to the interpreter running the launcher (the launcher itself may run under ``pythonw.exe``)."""
    current = Path(sys.executable)
    console = current.with_name("python.exe" if os.name == "nt" else "python")
    return console if console.is_file() else current


class Stack:
    def __init__(self, config: StackConfig, runner: ProcessRunner, probes: Probes, *,
                 open_browser: Callable[[str], Any] = webbrowser.open, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic, on_change: Callable[[], None] | None = None) -> None:
        self.config, self.runner, self.probes = config, runner, probes
        self.open_browser, self.sleep, self.clock = open_browser, sleep, clock
        self.on_change = on_change or (lambda: None)
        self.status: dict[str, ServiceStatus] = {name: ServiceStatus() for name in SERVICES}
        self.procs: dict[str, Proc] = {}
        self._lock = threading.RLock()
        self.busy = False

    # Status ---------------------------------------------------------------------------------------------------
    def _set(self, name: str, state: State, detail: str = "", *, external: bool = False) -> None:
        self.status[name] = ServiceStatus(state, detail, external)
        log.info("%s: %s%s", LABELS[name], state, f" ({detail})" if detail else "")
        self.on_change()

    def refresh(self) -> dict[str, ServiceStatus]:
        """Re-check what can change on its own: a crashed process, Ollama started or stopped by the user."""
        with self._lock:
            if self.busy:
                return self.status
            for name in ("qdrant", "worker", "api"):
                proc = self.procs.get(name)
                if proc is not None and proc.poll() is not None and self.status[name].state == "running":
                    self._set(name, "failed", f"exited with code {proc.poll()}; see local-storage/logs/{name}.log")
                    self.procs.pop(name, None)
            ollama = self.probes.ollama_up()
            if ollama and self.status["ollama"].state != "running":
                self._set("ollama", "running", "", external=True)
            elif not ollama and self.status["ollama"].state == "running":
                self._set("ollama", "stopped", "Ollama is not running: start the Ollama app")
        return self.status

    def overall(self) -> State:
        states = [s.state for s in self.status.values()]
        if any(s == "failed" for s in states):
            return "failed"
        if any(s == "starting" for s in states) or self.busy:
            return "starting"
        if all(s == "running" for s in states):
            return "running"
        return "stopped" if all(s == "stopped" for k, s in zip(self.status, states) if k != "ollama") else "failed"

    # Start ----------------------------------------------------------------------------------------------------
    def start(self, *, open_browser: bool = True) -> bool:
        """Start whatever is not running, in order. Returns True when the API is healthy."""
        with self._lock:
            self.busy = True
            try:
                return self._start(open_browser)
            finally:
                self.busy = False
                self.on_change()

    def _start(self, open_browser: bool) -> bool:
        cfg = self.config
        # 1. Qdrant
        if self.probes.qdrant_ready():
            self._set("qdrant", "running", "already running", external="qdrant" not in self.procs)
        else:
            if not cfg.qdrant_exe.is_file():
                self._set("qdrant", "failed", f"{cfg.qdrant_exe} not found: set WELE_QDRANT_EXE in .env")
                return False
            self._set("qdrant", "starting")
            self.procs["qdrant"] = self.runner.start("qdrant", [str(cfg.qdrant_exe)], cwd=cfg.qdrant_exe.parent,
                                                     log_file=cfg.logs_dir / "qdrant.log", env=None)
            if not self._wait(self.probes.qdrant_ready, QDRANT_READY_S, self.procs["qdrant"]):
                self._set("qdrant", "failed", "did not become ready; see local-storage/logs/qdrant.log")
                return False
            self._set("qdrant", "running")
        # 2. Ollama: checked, never started
        if self.probes.ollama_up():
            self._set("ollama", "running", external=True)
        else:
            self._set("ollama", "stopped", "Ollama is not running: start the Ollama app")
        # 3. Worker
        if "worker" not in self.procs or self.procs["worker"].poll() is not None:
            self.procs["worker"] = self.runner.start("worker", [str(cfg.python), "-m", "wele.worker.main"], cwd=cfg.repo_root,
                                                     log_file=None, env=None)
        self._set("worker", "running")
        # 4. API
        if self.probes.api_healthy():
            self._set("api", "running", "already running", external="api" not in self.procs)
        else:
            self._set("api", "starting")
            self.procs["api"] = self.runner.start("api", [str(cfg.python), "-m", "wele.api.main"], cwd=cfg.repo_root,
                                                  log_file=None, env=None)
            if not self._wait(self.probes.api_healthy, API_READY_S, self.procs["api"]):
                self._set("api", "failed", "did not answer /api/v1/health; see local-storage/logs/api.log")
                return False
            self._set("api", "running")
        # 5. Browser
        if open_browser:
            self.open_browser(cfg.browser_url())
        return True

    def _wait(self, ready: Callable[[], bool], timeout_s: float, proc: Proc | None) -> bool:
        deadline = self.clock() + timeout_s
        while self.clock() < deadline:
            if ready():
                return True
            if proc is not None and proc.poll() is not None:
                return False
            self.sleep(0.5)
        return ready()

    # Stop -----------------------------------------------------------------------------------------------------
    def stop(self) -> None:
        """API, then the worker (waits for its batch boundary), then Qdrant. Leaves alone what it did not start."""
        with self._lock:
            self.busy = True
            try:
                for name, timeout in (("api", API_STOP_S), ("worker", WORKER_STOP_S), ("qdrant", QDRANT_STOP_S)):
                    self._stop_one(name, timeout)
            finally:
                self.busy = False
                self.on_change()

    def _stop_one(self, name: str, timeout_s: float) -> None:
        proc = self.procs.pop(name, None)
        if proc is None:
            if self.status[name].external:
                log.info("%s was already running when the launcher started it; leaving it running", LABELS[name])
            else:
                self._set(name, "stopped")
            return
        if proc.poll() is None:
            self._set(name, "starting", "stopping")
            proc.request_stop()
            if not proc.wait(timeout_s):
                log.warning("%s did not stop within %.0f s; ending it", LABELS[name], timeout_s)
                proc.kill()
                proc.wait(10.0)
        self._set(name, "stopped")

    def restart(self) -> bool:
        self.stop()
        return self.start(open_browser=False)


# The real processes ---------------------------------------------------------------------------------------------

class WindowsProc:
    """A child process in its own process group, so Ctrl+Break reaches it (and only it)."""

    def __init__(self, popen: subprocess.Popen[bytes], log_handle: IO[bytes] | None) -> None:
        self.popen, self._log = popen, log_handle
        self.pid = popen.pid

    def poll(self) -> int | None:
        return self.popen.poll()

    def request_stop(self) -> None:
        try:
            if os.name == "nt":
                self.popen.send_signal(__import__("signal").CTRL_BREAK_EVENT)
            else:  # pragma: no cover
                self.popen.terminate()
        except (OSError, ValueError) as error:
            log.warning("Could not send Ctrl+Break to %d (%s); ending it", self.pid, error)
            self.popen.terminate()

    def kill(self) -> None:
        self.popen.kill()

    def wait(self, timeout: float) -> bool:
        try:
            self.popen.wait(timeout)
        except subprocess.TimeoutExpired:
            return False
        if self._log is not None:
            self._log.close()
            self._log = None
        return True


class SubprocessRunner:
    def start(self, name: str, argv: list[str], *, cwd: Path, log_file: Path | None, env: dict[str, str] | None) -> Proc:
        handle: IO[bytes] | None = None
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handle = log_file.open("ab")
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        log.info("Starting %s: %s (in %s)", name, " ".join(argv), cwd)
        popen = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                 stdout=handle or subprocess.DEVNULL, stderr=subprocess.STDOUT if handle else subprocess.DEVNULL,
                                 creationflags=flags)
        return WindowsProc(popen, handle)
