"""First-run setup from the API (I21): ``GET /setup/status`` and the ``model_setup`` job behind ``POST /setup/models``.

The job runs inside the API process, in a background thread, because that is where the Hugging Face token is:
it arrives in the request body, is passed to :func:`wele.setup_models.run_setup` as an argument, and is dropped
when the thread ends. It is never written to the job's params, an event, a log line or the database, and the
API never echoes it back. The worker never takes a ``model_setup`` job (it could not run it without the token);
one left ``running`` or ``queued`` by an API that stopped is failed when the API starts again.

The offline guard opens for this job only: :func:`run_setup` lifts the offline flags of the model libraries
while it runs and puts them back afterwards, and the Hugging Face hosts are recorded as ``allowed`` in
``network_events`` with the reason ``model_setup`` for the duration of the job.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from wele.config import Settings
from wele.errors import WeleError
from wele.storage.db import connect, transaction
from wele.timeutil import iso_after, utc_now_iso
from wele.worker.events import emit_event

log = logging.getLogger("wele.setup")

HF_HOSTS = ("huggingface.co", "*.huggingface.co", "*.hf.co")
LEASE_OWNER = "api-model-setup"
STATUS_TTL_S = 20.0  # while setup is not complete: the wizard's "Check again" sees changes quickly
COMPLETE_TTL_S = 600.0  # once complete: every page load asks, and the checks probe the GPU and run FFmpeg


# Status ---------------------------------------------------------------------------------------------------------

def _dir_bytes(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            pass
    return total


def _hf_snapshot_bytes(model_id: str, revision: str | None) -> int | None:
    """The size of a cached Hugging Face snapshot (the files, followed through links), or None."""
    try:
        from huggingface_hub import constants
    except ImportError:  # pragma: no cover
        return None
    folder = Path(constants.HF_HUB_CACHE) / ("models--" + model_id.replace("/", "--")) / "snapshots"
    if not folder.is_dir():
        return None
    candidates = [folder / revision] if revision and (folder / revision).is_dir() else sorted(folder.iterdir())
    return _dir_bytes(candidates[-1]) if candidates else None


def build_status(settings: Settings, *, checks: list[Any] | None = None, model_checks: list[Any] | None = None,
                 ollama_sizes: dict[str, int] | None = None) -> dict[str, Any]:
    """``SetupStatus``: the doctor checks, one row per registry model, and ``setup_complete``.

    ``setup_complete`` is true when no system check fails and every required (non-optional) model is present."""
    from wele.doctor import _recorded_revisions, run_checks, run_model_checks
    from wele.registry import REGISTRY, effective_model_id

    system = checks if checks is not None else run_checks(settings)
    models = model_checks if model_checks is not None else run_model_checks(settings, system)
    by_name = {row.check: row for row in models}
    revisions = _recorded_revisions(settings)
    sizes = ollama_sizes if ollama_sizes is not None else _ollama_sizes(settings)
    rows: list[dict[str, Any]] = []
    for spec in REGISTRY:
        check = by_name.get(f"Model {spec.model_key}")
        present = check is not None and check.status == "ok"
        model_id = effective_model_id(spec, settings)
        size: int | None = None
        if present and spec.source == "huggingface":
            size = _hf_snapshot_bytes(model_id, revisions.get(spec.model_key))
        elif spec.source == "ollama":
            size = sizes.get(model_id)
        if size is None:
            size = spec.approx_size_bytes
        rows.append({"model_key": spec.model_key, "role": spec.role, "present": present, "size_bytes": size,
                     "gated": spec.gated})
    required_missing = [r for r, spec in zip(rows, REGISTRY) if not spec.optional and not r["present"]]
    complete = not required_missing and not any(row.status == "fail" for row in system)
    return {
        "setup_complete": complete,
        "checks": [row.as_dict() for row in [*system, *models]],
        "models": rows,
    }


def _ollama_sizes(settings: Settings) -> dict[str, int]:
    from wele.offline_guard import OfflineGuard

    try:
        with OfflineGuard(enabled=True).http_client("setup") as client:
            response = client.get(settings.ollama_url.rstrip("/") + "/api/tags", timeout=3.0)
            response.raise_for_status()
            return {m["name"]: int(m.get("size") or 0) for m in response.json().get("models", [])}
    except Exception:  # noqa: BLE001  (Ollama down: sizes come from the registry)
        return {}


class StatusCache:
    """``build_status`` runs every doctor check (a few seconds); the wizard and the app shell ask often."""

    def __init__(self, settings: Settings, ttl_s: float = STATUS_TTL_S,
                 builder: Callable[[Settings], dict[str, Any]] | None = None, complete_ttl_s: float = COMPLETE_TTL_S) -> None:
        self.settings, self.ttl_s, self.complete_ttl_s = settings, ttl_s, complete_ttl_s
        self._builder = builder or (lambda s: build_status(s))
        self._lock = threading.Lock()
        self._value: dict[str, Any] | None = None
        self._at = 0.0

    def get(self) -> dict[str, Any]:
        with self._lock:
            ttl = self.complete_ttl_s if self._value is not None and self._value.get("setup_complete") else self.ttl_s
            if self._value is None or time.monotonic() - self._at > ttl:
                self._value = self._builder(self.settings)
                self._at = time.monotonic()
            return self._value

    def warm(self) -> None:
        """Build the first answer in the background (at API start)."""
        def work() -> None:
            try:
                self.get()
            except Exception:  # noqa: BLE001  (the route builds it again and reports the error)
                log.exception("Could not prepare the setup status")

        threading.Thread(target=work, name="setup-status", daemon=True).start()

    def invalidate(self) -> None:
        with self._lock:
            self._value = None


# The job --------------------------------------------------------------------------------------------------------

def redact(text: str, token: str | None) -> str:
    return text.replace(token, "***") if token else text


class SetupStopped(BaseException):
    """The user stopped the download (ADR-0033). A ``BaseException``, so the per-model ``except Exception`` handlers of
    the download code let it through and the whole run ends."""


STOP_CHECK_S = 0.5


class ModelSetupJobs:
    """Starts and runs ``model_setup`` jobs in the API process (at most one at a time)."""

    def __init__(self, settings: Settings, db_path: Path, guard: Any, *,
                 runner: Callable[..., Any] | None = None, on_finish: Callable[[], None] | None = None) -> None:
        self.settings, self.db_path, self.guard = settings, db_path, guard
        self._runner = runner  # tests pass a fake ``run_setup``
        self._on_finish = on_finish or (lambda: None)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def recover(self) -> int:
        """Fail ``model_setup`` jobs that no thread of this process runs (the API stopped during setup)."""
        with closing(connect(self.db_path)) as conn, transaction(conn):
            rows = conn.execute("SELECT job_id, status FROM jobs WHERE job_type = 'model_setup' AND status IN ('queued', 'running')").fetchall()
            for row in rows:
                conn.execute("UPDATE jobs SET status = 'failed', error_code = 'E_MODEL_DOWNLOAD', error_message = ?, finished_at = ?,"
                             " lease_owner = NULL, lease_expires_at = NULL, heartbeat_at = NULL WHERE job_id = ?",
                             ("WeLe stopped while the models were downloading. Run the download again; it resumes where it stopped.",
                              utc_now_iso(), row["job_id"]))
                conn.execute("UPDATE job_stages SET status = 'failed', error_code = 'E_MODEL_DOWNLOAD', finished_at = ?"
                             " WHERE job_id = ? AND status = 'running'", (utc_now_iso(), row["job_id"]))
                emit_event(conn, "status_changed", "Model setup failed (interrupted)", job_id=row["job_id"],
                           data={"scope": "job", "old": row["status"], "new": "failed", "job_type": "model_setup"})
        return len(rows)

    def start(self, token: str | None) -> str:
        """Create the job and start downloading. Raises ``WeleError(E_CONFLICT)`` if one is running."""
        token = (token or "").strip() or None
        with self._lock:
            if self.running:
                raise WeleError("E_CONFLICT", "Model setup is already running.")
            self.recover()
            job_id = str(uuid.uuid4())
            now = utc_now_iso()
            with closing(connect(self.db_path)) as conn, transaction(conn):
                # No token in params: only whether one was given.
                conn.execute(
                    "INSERT INTO jobs (job_id, job_type, status, from_stage, current_stage, params, lease_owner, lease_expires_at,"
                    " heartbeat_at, created_at, started_at, max_auto_attempts) VALUES (?, 'model_setup', 'running', 'model_download',"
                    " 'model_download', ?, ?, ?, ?, ?, ?, 1)",
                    (job_id, json.dumps({"token_given": token is not None}), f"{LEASE_OWNER}-{os.getpid()}", iso_after(7 * 86400),
                     now, now, now))
                conn.execute("INSERT INTO job_stages (stage_run_id, job_id, stage, attempt, status, started_at) VALUES (?, ?, 'model_download', 1, 'running', ?)",
                             (str(uuid.uuid4()), job_id, now))
                emit_event(conn, "status_changed", "Model setup running", job_id=job_id,
                           data={"scope": "job", "old": "queued", "new": "running", "job_type": "model_setup"})
                emit_event(conn, "stage_started", "Stage model_download started", job_id=job_id, stage="model_download",
                           data={"stage": "model_download", "attempt": 1})
            self._thread = threading.Thread(target=self._run, args=(job_id, token), name="model-setup", daemon=True)
            del token  # the thread holds the only reference now
            self._thread.start()
            return job_id

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # Running --------------------------------------------------------------------------------------------------
    def _run(self, job_id: str, token: str | None) -> None:
        from wele.registry import REGISTRY

        started = time.monotonic()
        total = sum(1 for spec in REGISTRY if not spec.optional)
        state = {"done": 0, "last": 0.0, "checked": 0.0}

        def check_stopped(force: bool) -> None:
            """Raise ``SetupStopped`` once the user stopped this job (ADR-0033); read at most every 0.5 s."""
            now = time.monotonic()
            if not force and now - state["checked"] < STOP_CHECK_S:
                return
            state["checked"] = now
            try:
                with closing(connect(self.db_path)) as conn:
                    row = conn.execute("SELECT status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            except Exception as error:  # noqa: BLE001  (a busy database must not end the download)
                log.warning("Could not check whether setup was stopped: %s", error)
                return
            if row is not None and row["status"] == "cancelled":
                raise SetupStopped

        def on_progress(event: Any) -> None:
            check_stopped(force=event.phase != "downloading")
            if event.phase == "done":
                state["done"] = min(total, state["done"] + 1)
            now = time.monotonic()
            if event.phase != "done" and now - state["last"] < 1.0:
                return
            state["last"] = now
            data = {"stage": "model_download", "items_done": state["done"], "items_total": total, "eta_s": None,
                    "model_key": event.model_key, "phase": event.phase, "done_bytes": event.done_bytes,
                    "total_bytes": event.total_bytes}
            try:
                with closing(connect(self.db_path)) as conn:
                    conn.execute("UPDATE job_stages SET items_done = ?, items_total = ? WHERE job_id = ? AND stage = 'model_download'",
                                 (state["done"], total, job_id))
                    emit_event(conn, "stage_progress", f"model_download: {event.model_key} {event.phase}", job_id=job_id,
                               stage="model_download", data=data)
            except Exception as error:  # noqa: BLE001  (progress is best effort)
                log.warning("Could not record setup progress: %s", error)

        code: str | None = None
        message = ""
        stopped = False
        try:
            from wele.setup_models import run_setup

            runner = self._runner if self._runner is not None else run_setup
            with self.guard.open_for_job(HF_HOSTS, component="model_setup", reason="model_setup", job_id=job_id):
                report = runner(self.settings, token=token, progress=on_progress)
            if not report.ok:
                code = "E_MODEL_DOWNLOAD"
                message = summarize_failure(report, token)
        except SetupStopped:
            stopped = True
            log.info("Model setup stopped by the user")
        except Exception as error:  # noqa: BLE001
            code = "E_MODEL_DOWNLOAD"
            fix = getattr(error, "fix", None)
            text = getattr(error, "message", None) or f"{type(error).__name__}: {error}"
            message = redact(f"{text}" + (f" Fix: {fix}" if fix else ""), token)
        finally:
            token = None  # noqa: F841  (drop the token as soon as the download is over)
        if stopped:
            self._finish_stopped(job_id, started)
        else:
            self._finish(job_id, started, code, message)
        self._on_finish()

    def _finish(self, job_id: str, started: float, code: str | None, message: str) -> None:
        now = utc_now_iso()
        duration_ms = int((time.monotonic() - started) * 1000)
        status = "failed" if code else "succeeded"
        with closing(connect(self.db_path)) as conn, transaction(conn):
            current = conn.execute("SELECT status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if current is not None and current["status"] != "running":  # stopped meanwhile: it stays stopped (ADR-0033)
                self._close_stage_as_stopped(conn, job_id, duration_ms)
                return
            conn.execute("UPDATE job_stages SET status = ?, finished_at = ?, duration_ms = ?, error_code = ?, error_message = ?"
                         " WHERE job_id = ? AND stage = 'model_download'", (status, now, duration_ms, code, message[:2000] or None, job_id))
            conn.execute("UPDATE jobs SET status = ?, finished_at = ?, error_code = ?, error_message = ?, lease_owner = NULL,"
                         " lease_expires_at = NULL, heartbeat_at = NULL WHERE job_id = ?", (status, now, code, message[:2000] or None, job_id))
            emit_event(conn, "stage_finished", f"Stage model_download {status}", level="error" if code else "info", job_id=job_id,
                       stage="model_download", data={"stage": "model_download", "attempt": 1, "status": status,
                                                     "duration_ms": duration_ms, "reused": False})
            if code:
                emit_event(conn, "error", message, level="error", job_id=job_id, stage="model_download",
                           data={"code": code, "message": message, "stage": "model_download", "retryable": False})
            emit_event(conn, "status_changed", f"Model setup {status}", job_id=job_id,
                       data={"scope": "job", "old": "running", "new": status, "job_type": "model_setup",
                             "progress": 1.0 if status == "succeeded" else None})
        if code:
            log.error("Model setup failed: %s", message)
        else:
            log.info("Model setup finished in %.0f s", duration_ms / 1000)


    def _finish_stopped(self, job_id: str, started: float) -> None:
        with closing(connect(self.db_path)) as conn, transaction(conn):
            self._close_stage_as_stopped(conn, job_id, int((time.monotonic() - started) * 1000))

    @staticmethod
    def _close_stage_as_stopped(conn: Any, job_id: str, duration_ms: int) -> None:
        """The job row is already ``cancelled`` (``jobs.cancel_job``); close its stage the way the worker does."""
        conn.execute("UPDATE job_stages SET status = 'failed', error_code = 'E_CANCELLED', error_message = 'Stopped',"
                     " finished_at = ?, duration_ms = ? WHERE job_id = ? AND stage = 'model_download' AND status = 'running'",
                     (utc_now_iso(), duration_ms, job_id))
        emit_event(conn, "stage_finished", "Stage model_download stopped", job_id=job_id, stage="model_download",
                   data={"stage": "model_download", "attempt": 1, "status": "failed", "duration_ms": duration_ms, "reused": False})


def summarize_failure(report: Any, token: str | None) -> str:
    """One message for ``E_MODEL_DOWNLOAD``, with the fix (the token is never part of it)."""
    parts: list[str] = []
    for problem, fix in report.preflight_problems:
        parts.append(problem + (f" Fix: {fix}" if fix else ""))
    for result in report.results:
        if result.status == "failed":
            parts.append(f"{result.model_key}: {result.message}" + (f" Fix: {result.fix}" if result.fix else ""))
    return redact(" | ".join(parts) or "A model could not be downloaded.", token)
