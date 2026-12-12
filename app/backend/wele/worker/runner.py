"""The worker and its job orchestrator: one process, one job at a time (AD-01, AD-03, WF-06).

    startup      empty tmp/, put jobs whose lease ran out back in the queue, unload GPU models
    loop         re-queue failed jobs whose back-off is over; take the highest-priority, oldest queued job and
                 its lease (60 s, renewed by a heartbeat every 10 s); run its stages in order
    stages       reuse a finished stage when its artifact is current; record progress, telemetry and events;
                 update the video's status and progress (WF-06 section 5 weights)
    failure      a retryable error (30 s, 2 min, 10 min back-off) is retried from the failed stage; an
                 out-of-memory error halves that stage's batch size; anything else fails the job and the video
    cancel       the API marks the job cancelled; the worker stops at the next boundary and discards partial output
    shutdown     stop at the next boundary: the job goes back in the queue and resumes at the next stage
"""

from __future__ import annotations

import json
import logging
import os
import socket
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from wele import jobs as job_states
from wele import library
from wele.config import Settings
from wele.offline_guard import OfflineGuard
from wele.registry import REGISTRY, effective_model_id
from wele.storage import app_settings
from wele.storage.db import connect, transaction
from wele.storage.paths import PathResolver
from wele.timeutil import from_iso, to_iso, utc_now
from wele.worker.errors import retries_automatically
from wele.worker.events import emit_event
from wele.worker.foreign_models import ForeignModels
from wele.worker.gpu_lease import GpuLease, LeaseLost, LeaseTimeout
from wele.worker.progress import eta_seconds, job_progress, video_status_for
from wele.worker.stages import (
    DEFAULT_REGISTRY,
    AwaitingInput,
    JobCancelled,
    JobLeaseLost,
    StageContext,
    StageError,
    StageRegistry,
    StopRequested,
    pipeline_for,
    release_gpu_cache,
)
from wele.worker.telemetry import GpuSampler, NvmlSampler, StageTelemetry

log = logging.getLogger("wele.worker")


def default_worker_id() -> str:
    return f"worker-{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"


@dataclass(frozen=True)
class StartupReport:
    tmp_entries_removed: int
    jobs_requeued: int


class _JobHeartbeat:
    """Renews the job lease every ``job_heartbeat_s`` seconds while a job runs (background thread)."""

    def __init__(self, worker: Worker, job_id: str) -> None:
        self._worker, self._job_id = worker, job_id
        self._stop = threading.Event()
        self.lost = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"job-heartbeat-{job_id[:8]}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        worker = self._worker
        while not self._stop.wait(worker.settings.job_heartbeat_s):
            try:
                now = worker.clock()
                with closing(connect(worker.resolver.db_path)) as conn:
                    renewed = conn.execute(
                        "UPDATE jobs SET heartbeat_at = ?, lease_expires_at = ?"
                        " WHERE job_id = ? AND lease_owner = ? AND status = 'running'",
                        (to_iso(now), to_iso(now + timedelta(seconds=worker.settings.job_lease_ttl_s)),
                         self._job_id, worker.worker_id),
                    ).rowcount
            except sqlite3.OperationalError as error:  # busy; the lease has 60 s, so try again next tick
                log.warning("Job heartbeat for %s could not write: %s", self._job_id, error)
                continue
            if renewed != 1:
                self.lost.set()
                log.warning("The lease of job %s is gone (cancelled, or another worker owns it)", self._job_id)
                return
            log.debug("Job heartbeat %s", self._job_id)


class Worker:
    def __init__(
        self,
        settings: Settings,
        resolver: PathResolver,
        *,
        registry: StageRegistry = DEFAULT_REGISTRY,
        worker_id: str | None = None,
        clock: Callable[[], datetime] = utc_now,
        guard: OfflineGuard | None = None,
        sampler: GpuSampler | None | str = "nvml",
        telemetry_interval_s: float = 2.0,
    ) -> None:
        self.settings = settings
        self.resolver = resolver
        self.registry = registry
        self.worker_id = worker_id or default_worker_id()
        self.clock = clock
        self.guard = guard
        self.sampler: GpuSampler | None = NvmlSampler() if sampler == "nvml" else sampler  # type: ignore[assignment]
        self.telemetry_interval_s = telemetry_interval_s
        self.gpu = GpuLease(resolver.db_path, kind="worker", holder_id=self.worker_id,
                            ttl_s=float(settings.gpu_lease_ttl_s), clock=clock)
        self.foreign: ForeignModels | None = None
        self.jobs_done = 0
        self._stop = threading.Event()
        self._unload_hooks: list[Callable[[], None]] = []
        self._heartbeat: _JobHeartbeat | None = None
        self._prepared: set[str] = set()  # jobs whose foreign Ollama models were dealt with
        self.ytdlp_runner: Any = None  # tests put a fake yt-dlp here; None runs the real one

    # Stopping -------------------------------------------------------------------------------------------
    @property
    def stop_requested(self) -> bool:
        return self._stop.is_set()

    def request_stop(self) -> None:
        """Ask the worker to stop at the next boundary (a signal handler calls this)."""
        self._stop.set()

    def add_unload_hook(self, hook: Callable[[], None]) -> None:
        """Register a function that unloads GPU models. Called at startup (WF-06 section 2, step 1)."""
        self._unload_hooks.append(hook)

    # Database helpers -----------------------------------------------------------------------------------
    def _conn(self) -> closing[sqlite3.Connection]:
        return closing(connect(self.resolver.db_path))

    def emit(
        self,
        job: dict[str, Any],
        event_type: str,
        message: str,
        *,
        level: str = "info",
        stage: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        with self._conn() as conn:
            emit_event(conn, event_type, message, level=level, job_id=job["job_id"], video_id=job["video_id"],
                       intake_id=job.get("intake_id"), stage=stage, data=data)

    def update_video(self, job: dict[str, Any], **columns: Any) -> None:
        with self._conn() as conn:
            job_states.set_video(conn, job["video_id"], **columns)

    def _sync_video(self, job: dict[str, Any], stage: str | None = None, *, conn: sqlite3.Connection | None = None) -> float | None:
        """Ingest jobs mirror their state onto the video: status from the stage group, progress from the weights.
        Emits ``status_changed`` for the video when the status moves. Returns the new progress."""
        if job["job_type"] != "ingest" or not job["video_id"]:
            return None
        own = conn is None
        conn = conn or connect(self.resolver.db_path)
        try:
            video = conn.execute("SELECT status, progress FROM videos WHERE video_id = ?", (job["video_id"],)).fetchone()
            if video is None:
                return None
            progress = job_progress("ingest", job["from_stage"], library.stage_states(conn, job["job_id"]))
            status = video_status_for(stage) if stage else None
            changes: dict[str, Any] = {}
            if progress != video["progress"]:
                changes["progress"] = progress
            if status and status != video["status"] and video["status"] != "ready":
                changes["status"] = status
            if changes:
                job_states.set_video(conn, job["video_id"], **changes)
                if "status" in changes:
                    emit_event(conn, "status_changed", f"Video {changes['status']}", job_id=job["job_id"], video_id=job["video_id"],
                               stage=stage, data={"scope": "video", "old": video["status"], "new": changes["status"],
                                                  "progress": progress, "job_type": "ingest"})
            return progress
        finally:
            if own:
                conn.close()

    # Start ----------------------------------------------------------------------------------------------
    def startup(self) -> StartupReport:
        """WF-06 section 2, step 1."""
        removed = self.resolver.empty_tmp()
        from wele.storage.deletion import sweep_deleted

        sweep_deleted(self.resolver)  # files of deleted videos that were still open when they were deleted (CODE-08)
        requeued = self.requeue_expired_jobs("worker restart")
        for hook in self._unload_hooks:
            hook()
        log.info("Worker %s started: emptied tmp/ (%d entries), re-queued %d job(s) whose lease had expired",
                 self.worker_id, removed, requeued)
        return StartupReport(removed, requeued)

    def requeue_expired_jobs(self, reason: str) -> int:
        """Put every ``running`` job whose lease expired back in the queue, at the stage it was in.

        The attempt number does not change; a ``retry_scheduled`` event records why. A job whose lease is
        still valid is left alone, because another worker (or this one) is running it."""
        now = to_iso(self.clock())
        with self._conn() as conn, transaction(conn):
            rows = conn.execute(
                "SELECT job_id, video_id, intake_id, attempt, current_stage FROM jobs"
                " WHERE status = 'running' AND job_type != 'model_setup' AND (lease_expires_at IS NULL OR lease_expires_at < ?)",
                (now,),
            ).fetchall()
            for row in rows:
                conn.execute(
                    "UPDATE jobs SET status = 'queued', lease_owner = NULL, lease_expires_at = NULL,"
                    " heartbeat_at = NULL, from_stage = COALESCE(current_stage, from_stage) WHERE job_id = ?",
                    (row["job_id"],),
                )
                emit_event(
                    conn, "retry_scheduled", f"Job re-queued: {reason}", job_id=row["job_id"], video_id=row["video_id"],
                    intake_id=row["intake_id"], stage=row["current_stage"],
                    data={"delay_s": 0, "attempt": row["attempt"], "reason": reason},
                )
        for row in rows:
            log.warning("Re-queued job %s (%s): its lease had expired", row["job_id"], reason)
        return len(rows)

    def backoff_s(self, attempt: int) -> int:
        delays = self.settings.retry_backoff_s
        return int(delays[min(max(attempt, 1) - 1, len(delays) - 1)])

    def requeue_due_retries(self) -> int:
        """Automatic retries: a failed job whose error retries by itself and whose back-off has passed goes back in
        the queue, at the stage that failed (WF-06 section 3)."""
        now = self.clock()
        count = 0
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM jobs WHERE status = 'failed' AND error_code IS NOT NULL AND attempt < max_auto_attempts"
                                " AND finished_at IS NOT NULL").fetchall()
            for row in rows:
                if not retries_automatically(row["error_code"], row["attempt"]):
                    continue
                if from_iso(row["finished_at"]) + timedelta(seconds=self.backoff_s(row["attempt"])) > now:
                    continue
                try:
                    with transaction(conn):
                        job_states.requeue_for_retry(conn, row, manual=False)
                    count += 1
                    log.info("Retrying job %s from stage %s (attempt %d)", row["job_id"], row["current_stage"], row["attempt"] + 1)
                except sqlite3.IntegrityError:
                    log.info("Job %s cannot be retried yet: its video has another active job", row["job_id"])
        return count

    # The loop -------------------------------------------------------------------------------------------
    def run(self) -> None:
        """Poll for jobs until :meth:`request_stop`. Idle workers log a heartbeat every ``job_heartbeat_s``."""
        log.info(
            "Worker %s ready: polling every %.1f s, heartbeat every %d s, job lease %d s, stages registered: %s%s",
            self.worker_id, self.settings.worker_poll_interval_s, self.settings.job_heartbeat_s,
            self.settings.job_lease_ttl_s, ", ".join(self.registry.names()) or "none",
            " (WELE_DEV_ALLOW_MISSING_STAGES=1: missing stages are skipped)" if self.settings.dev_allow_missing_stages else "",
        )
        last_beat = time.monotonic()
        from wele.storage.maintenance import Maintenance

        maintenance = Maintenance(self)  # the daily scan: usage, expired bundles, old staging folders, storage warnings
        from wele.operations.backup_jobs import BackupScheduler

        backups = BackupScheduler(self)  # I22: queues the nightly backup at backup_time
        while not self._stop.is_set():
            maintenance.tick()
            backups.tick()
            if self.poll_once():
                last_beat = time.monotonic()
                continue
            if time.monotonic() - last_beat >= self.settings.job_heartbeat_s:
                last_beat = time.monotonic()
                log.info("Worker heartbeat: idle, %d job(s) done since start", self.jobs_done)
            self._stop.wait(min(self.settings.worker_poll_interval_s, 0.5))
        log.info("Worker %s stopped (%d job(s) done)", self.worker_id, self.jobs_done)

    def poll_once(self) -> bool:
        """One pass: recover expired jobs, retry what is due, take the next job and run it. True if a job ran."""
        self.requeue_expired_jobs("job lease expired")
        self.requeue_due_retries()
        job = self.lease_next_job()
        if job is None:
            return False
        self.run_job(job)
        return True

    def lease_next_job(self) -> dict[str, Any] | None:
        """Take the highest-priority, then oldest, queued job and its lease. Jobs in ``awaiting_input`` are
        not ``queued``, so they are skipped."""
        now = self.clock()
        with self._conn() as conn, transaction(conn):
            from wele.vectordb.rebuild import rebuild_in_progress

            # WF-08 section 2: while an index rebuild runs, jobs that write the index wait.
            # model_setup jobs run inside the API process, which holds the token in memory (I21); the worker never takes them.
            held_back = "('model_setup', 'ingest', 'rerun_stage', 'reindex', 'bundle_import')" if rebuild_in_progress(conn) else "('model_setup')"
            row = conn.execute(
                f"SELECT * FROM jobs WHERE status = 'queued' AND job_type NOT IN {held_back}"
                " ORDER BY priority DESC, created_at ASC, rowid ASC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE jobs SET status = 'running', lease_owner = ?, lease_expires_at = ?, heartbeat_at = ?,"
                " started_at = COALESCE(started_at, ?) WHERE job_id = ?",
                (self.worker_id, to_iso(now + timedelta(seconds=self.settings.job_lease_ttl_s)), to_iso(now),
                 to_iso(now), row["job_id"]),
            )
            job = dict(conn.execute("SELECT * FROM jobs WHERE job_id = ?", (row["job_id"],)).fetchone())
            emit_event(conn, "status_changed", f"Job {job['job_type']} running", job_id=job["job_id"],
                       video_id=job["video_id"], intake_id=job["intake_id"],
                       data={"scope": "job", "old": "queued", "new": "running", "job_type": job["job_type"]})
        log.info("Took job %s (%s, priority %d, attempt %d)", job["job_id"], job["job_type"], job["priority"], job["attempt"])
        return job

    def check_job_lease(self, job_id: str) -> None:
        """Raises :class:`JobCancelled` if the user cancelled the job, :class:`JobLeaseLost` if it is no longer ours.
        Stages call this at every batch boundary."""
        with self._conn() as conn:
            row = conn.execute("SELECT lease_owner, status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is not None and row["status"] == "cancelled":
            raise JobCancelled(f"Job {job_id} was cancelled")
        if (self._heartbeat is not None and self._heartbeat.lost.is_set()) or row is None \
                or row["lease_owner"] != self.worker_id or row["status"] != "running":
            raise JobLeaseLost(f"Lost the lease of job {job_id}")

    # Running a job --------------------------------------------------------------------------------------
    def run_job(self, job: dict[str, Any]) -> str:
        """Run the job's stages. Returns the outcome: ``succeeded``, ``failed``, ``requeued``, ``cancelled`` or ``lost``."""
        attempt = job["attempt"]
        try:
            stages = pipeline_for(job["job_type"], job["from_stage"])
        except ValueError as error:
            try:
                self._fail_job(job, None, "E_INTERNAL", str(error), retryable=False)
            except JobLeaseLost:
                return "lost"
            return "failed"
        heartbeat = _JobHeartbeat(self, job["job_id"])
        self._heartbeat = heartbeat
        heartbeat.start()
        try:
            if job["job_type"] == "storage_reclaim":  # no stage in the contract: the whole job is one action (I12)
                from wele.storage.maintenance import run_reclaim_job

                try:
                    run_reclaim_job(self, job)
                except StageError as error:
                    self._fail_job(job, None, error.code, error.message, retryable=False)
                    return "failed"
            for name in stages:
                if heartbeat.lost.is_set():
                    self.check_job_lease(job["job_id"])
                    raise JobLeaseLost(job["job_id"])
                if self.stop_requested:  # a boundary: the previous stage finished, the next has not started
                    self._requeue_job(job, name, "worker stopping")
                    return "requeued"
                outcome = self._run_stage(job, name, attempt)
                if outcome == "failed":
                    return "failed"
                if outcome == "awaiting_input":
                    return "awaiting_input"
                if outcome == "requeued":
                    self._requeue_job(job, name, "worker stopping")
                    return "requeued"
            self._complete_job(job)
            return "succeeded"
        except JobCancelled:
            log.info("Job %s was cancelled; stopped at a boundary", job["job_id"])
            self._after_cancel(job)
            return "cancelled"
        except JobLeaseLost:
            with self._conn() as conn:
                row = conn.execute("SELECT status FROM jobs WHERE job_id = ?", (job["job_id"],)).fetchone()
            if row is not None and row["status"] == "cancelled":
                self._after_cancel(job)
                return "cancelled"
            log.error("Job %s was taken over by another worker; leaving it alone", job["job_id"])
            return "lost"
        finally:
            heartbeat.stop()
            self._heartbeat = None
            self._prepared.discard(job["job_id"])
            self.jobs_done += 1

    def _run_stage(self, job: dict[str, Any], name: str, attempt: int) -> str:
        registered = self.registry.get(name)
        if registered is None:
            if self.settings.dev_allow_missing_stages:
                self._skip_stage(job, name, attempt)
                return "skipped"
            self._fail_job(
                job, name, "E_INTERNAL",
                f"Stage '{name}' is not implemented yet. Set WELE_DEV_ALLOW_MISSING_STAGES=1 to skip stages "
                "that are not built yet.", retryable=False,
            )
            return "failed"

        ctx = StageContext(self.settings, self.resolver, job, name, attempt, self)
        forced = job["job_type"] == "rerun_stage" and name == job["from_stage"]  # the user asked for this stage
        if registered.reuse is not None and not forced:
            self.check_job_lease(job["job_id"])
            try:
                reusable = registered.reuse(ctx)
            except Exception:
                log.exception("Reuse check of stage %s failed; running the stage", name)
                reusable = None
            if reusable:
                self._reuse_stage(job, name, attempt, reusable if isinstance(reusable, str) else None)
                return "skipped"

        self.check_job_lease(job["job_id"])  # a cancel that arrived between stages stops here
        stage_run_id = self._begin_stage(job, name, attempt)
        started = time.monotonic()
        telemetry: StageTelemetry | None = None
        try:
            if registered.gpu:
                self._prepare_gpu(job, name)
                telemetry = StageTelemetry(self.sampler, interval_s=self.telemetry_interval_s,
                                           on_throttle_warning=lambda: self.emit(
                                               job, "error", "GPU is thermal-throttling; plug in or switch to performance mode",
                                               level="warning", stage=name, data={"code": "W_GPU_THROTTLED", "message": "GPU is thermal-throttling; plug in or switch to performance mode", "stage": name, "retryable": False}))
                telemetry.__enter__()
            try:
                registered.run(ctx)
            finally:
                if telemetry is not None:
                    telemetry.__exit__(None, None, None)
        except StopRequested:
            self._cleanup_tmp(ctx)
            self._finish_stage(job, stage_run_id, name, attempt, "pending", started, telemetry=telemetry)
            return "requeued"
        except AwaitingInput as pause:  # I9: the stage finished; the job waits for the user
            self._finish_stage(job, stage_run_id, name, attempt, "succeeded", started, telemetry=telemetry)
            self._pause_job(job, pause)
            return "awaiting_input"
        except JobLeaseLost:  # includes JobCancelled
            self._cleanup_tmp(ctx)
            self._finish_stage(job, stage_run_id, name, attempt, "failed", started, "E_CANCELLED", "Stopped", telemetry=telemetry)
            raise
        except StageError as error:
            self._cleanup_tmp(ctx)
            self._finish_stage(job, stage_run_id, name, attempt, "failed", started, error.code, error.message, telemetry=telemetry)
            self._fail_job(job, name, error.code, error.message, retryable=error.retryable, ctx=ctx)
            return "failed"
        except (LeaseTimeout, LeaseLost) as error:
            self._cleanup_tmp(ctx)
            message = f"{type(error).__name__}: {error}"
            self._finish_stage(job, stage_run_id, name, attempt, "failed", started, "E_LEASE_TIMEOUT", message, telemetry=telemetry)
            self._fail_job(job, name, "E_LEASE_TIMEOUT", str(error), retryable=True)
            return "failed"
        except Exception as error:  # a bug in a stage: record it, keep the worker alive
            log.exception("Stage %s of job %s crashed", name, job["job_id"])
            self._cleanup_tmp(ctx)
            message = f"{type(error).__name__}: {error}"[:500]
            self._finish_stage(job, stage_run_id, name, attempt, "failed", started, "E_INTERNAL", message, telemetry=telemetry)
            self._fail_job(job, name, "E_INTERNAL", message, retryable=None)
            return "failed"
        self._finish_stage(job, stage_run_id, name, attempt, "succeeded", started, telemetry=telemetry)
        return "succeeded"

    def _cleanup_tmp(self, ctx: StageContext) -> None:
        for path in ctx._tmp_paths:  # partial output is discarded
            try:
                if path.is_dir():
                    import shutil

                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)
            except OSError:
                pass

    # Foreign Ollama models and the GPU -----------------------------------------------------------------
    def _own_ollama_models(self) -> set[str]:
        return {effective_model_id(spec, self.settings) for spec in REGISTRY if spec.provider == "ollama" and spec.role == "vlm" and not spec.optional}

    def _prepare_gpu(self, job: dict[str, Any], stage: str) -> None:
        """Before a job's first GPU stage: deal with Ollama models WeLe did not load (``foreign_models_policy``)."""
        if job["job_id"] in self._prepared or self.guard is None:
            return
        self._prepared.add(job["job_id"])
        if self.foreign is None:
            self.foreign = ForeignModels(
                self.guard.http_client("ollama"), self.settings.ollama_url, own_models=self._own_ollama_models,
                policy=self._policy, sampler=self.sampler, timeout_s=float(self.settings.gpu_lease_timeout_worker_s))
        started = time.monotonic()
        waited = {"yes": False}

        def on_waiting(names: list[str]) -> None:
            waited["yes"] = True
            self.emit(job, "lease_waiting", f"Waiting for other Ollama models to free the GPU ({', '.join(names)})",
                      stage=stage, data={"purpose": "foreign_models", "waited_ms": 0, "holder_title": None})

        try:
            self.foreign.prepare(on_waiting)
        except TimeoutError as error:
            raise StageError("E_LEASE_TIMEOUT", str(error), retryable=True) from None
        if waited["yes"]:
            self.emit(job, "lease_acquired", "The GPU is free again", stage=stage,
                      data={"purpose": "foreign_models", "waited_ms": int((time.monotonic() - started) * 1000), "holder_title": None})

    def _policy(self) -> str:
        with self._conn() as conn:
            return str(app_settings.get_value(conn, "foreign_models_policy"))

    # job_stages -----------------------------------------------------------------------------------------
    def _begin_stage(self, job: dict[str, Any], name: str, attempt: int) -> str:
        stage_run_id = str(uuid.uuid4())
        now = to_iso(self.clock())
        with self._conn() as conn, transaction(conn):
            conn.execute(
                "INSERT INTO job_stages (stage_run_id, job_id, video_id, stage, attempt, status, started_at)"
                " VALUES (?, ?, ?, ?, ?, 'running', ?)"
                " ON CONFLICT (job_id, stage, attempt) DO UPDATE SET status = 'running', started_at = excluded.started_at,"
                " finished_at = NULL, duration_ms = NULL, error_code = NULL, error_message = NULL",
                (stage_run_id, job["job_id"], job["video_id"], name, attempt, now),
            )
            stage_run_id = conn.execute(
                "SELECT stage_run_id FROM job_stages WHERE job_id = ? AND stage = ? AND attempt = ?",
                (job["job_id"], name, attempt),
            ).fetchone()[0]
            conn.execute("UPDATE jobs SET current_stage = ? WHERE job_id = ?", (name, job["job_id"]))
            emit_event(conn, "stage_started", f"Stage {name} started", job_id=job["job_id"], video_id=job["video_id"],
                       intake_id=job["intake_id"], stage=name, data={"stage": name, "attempt": attempt})
            self._sync_video(job, name, conn=conn)
        return str(stage_run_id)

    def _finish_stage(
        self, job: dict[str, Any], stage_run_id: str, name: str, attempt: int, status: str, started: float,
        error_code: str | None = None, error_message: str | None = None, *, telemetry: StageTelemetry | None = None,
    ) -> None:
        duration_ms = int((time.monotonic() - started) * 1000)
        summary = telemetry.summary if telemetry is not None else None
        with self._conn() as conn, transaction(conn):
            conn.execute(
                "UPDATE job_stages SET status = ?, finished_at = ?, duration_ms = ?, error_code = ?, error_message = ?,"
                " peak_vram_mb = ?, gpu_temp_max_c = ?, gpu_throttled = ?, throttle_reasons = ? WHERE stage_run_id = ?",
                (status, to_iso(self.clock()), duration_ms, error_code, error_message,
                 summary.peak_vram_mb if summary else None, summary.temp_max_c if summary else None,
                 1 if summary and summary.throttled else 0, summary.reasons_text if summary else None, stage_run_id),
            )
            if status in ("succeeded", "failed"):
                emit_event(
                    conn, "stage_finished", f"Stage {name} {status}", level="error" if status == "failed" else "info",
                    job_id=job["job_id"], video_id=job["video_id"], intake_id=job["intake_id"], stage=name,
                    data={"stage": name, "attempt": attempt, "status": status, "duration_ms": duration_ms, "reused": False},
                )
            if status == "succeeded":
                self._sync_video(job, conn=conn)
        if status == "succeeded" and job["video_id"]:
            self._record_usage(job["video_id"])

    def _record_usage(self, video_id: str) -> None:
        """I12: disk use per class is recorded after every stage. Accounting never fails a stage."""
        from wele.storage import usage

        try:
            with self._conn() as conn:
                usage.record_video(conn, self.resolver, video_id)
        except Exception:  # noqa: BLE001
            log.exception("Could not record the storage use of %s", video_id)

    def _skip_stage(self, job: dict[str, Any], name: str, attempt: int) -> None:
        """WELE_DEV_ALLOW_MISSING_STAGES=1: record the stage as skipped and warn."""
        now = to_iso(self.clock())
        message = (f"Stage '{name}' is not implemented yet; recorded as skipped "
                   "(WELE_DEV_ALLOW_MISSING_STAGES=1)")
        with self._conn() as conn, transaction(conn):
            conn.execute(
                "INSERT INTO job_stages (stage_run_id, job_id, video_id, stage, attempt, status, started_at, finished_at,"
                " duration_ms, error_message) VALUES (?, ?, ?, ?, ?, 'skipped', ?, ?, 0, 'not_implemented')"  # marks a dev skip: not "reused"
                " ON CONFLICT (job_id, stage, attempt) DO UPDATE SET status = 'skipped', finished_at = excluded.finished_at,"
                " duration_ms = 0, error_code = NULL, error_message = 'not_implemented'",
                (str(uuid.uuid4()), job["job_id"], job["video_id"], name, attempt, now, now),
            )
            conn.execute("UPDATE jobs SET current_stage = ? WHERE job_id = ?", (name, job["job_id"]))
            emit_event(
                conn, "stage_finished", message, level="warning", job_id=job["job_id"], video_id=job["video_id"],
                intake_id=job["intake_id"], stage=name,
                data={"stage": name, "attempt": attempt, "status": "skipped", "duration_ms": 0, "reused": False,
                      "reason": "not_implemented"},
            )
            self._sync_video(job, name, conn=conn)
        log.warning("Job %s: %s", job["job_id"], message)

    def _reuse_stage(self, job: dict[str, Any], name: str, attempt: int, artifact_id: str | None) -> None:
        """WF-06 section 2 step 3.1: the stage's artifact is current and not stale, so the stage is skipped (reused)."""
        now = to_iso(self.clock())
        with self._conn() as conn, transaction(conn):
            conn.execute(
                "INSERT INTO job_stages (stage_run_id, job_id, video_id, stage, attempt, status, artifact_id, started_at, finished_at,"
                " duration_ms) VALUES (?, ?, ?, ?, ?, 'skipped', ?, ?, ?, 0)"
                " ON CONFLICT (job_id, stage, attempt) DO UPDATE SET status = 'skipped', artifact_id = excluded.artifact_id,"
                " finished_at = excluded.finished_at, duration_ms = 0, error_code = NULL, error_message = NULL",
                (str(uuid.uuid4()), job["job_id"], job["video_id"], name, attempt, artifact_id, now, now),
            )
            conn.execute("UPDATE jobs SET current_stage = ? WHERE job_id = ?", (name, job["job_id"]))
            emit_event(conn, "stage_finished", f"Stage {name} reused", job_id=job["job_id"], video_id=job["video_id"],
                       intake_id=job["intake_id"], stage=name,
                       data={"stage": name, "attempt": attempt, "status": "skipped", "duration_ms": 0, "reused": True})
            self._sync_video(job, name, conn=conn)

    def record_progress(self, ctx: StageContext, done: int, total: int) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE job_stages SET items_done = ?, items_total = ? WHERE job_id = ? AND stage = ? AND attempt = ?",
                (done, total, ctx.job_id, ctx.stage, ctx.attempt),
            )
            now = time.monotonic()
            if now - ctx._last_progress >= 1.0 or done >= total:  # at most once a second per job
                ctx._last_progress = now
                progress = self._sync_video(ctx.job, conn=conn)
                states = library.stage_states(conn, ctx.job_id)
                video = conn.execute("SELECT duration_s FROM videos WHERE video_id = ?", (ctx.video_id,)).fetchone() if ctx.video_id else None
                eta = eta_seconds(conn, ctx.job["job_type"], ctx.job["from_stage"], states, video["duration_s"] if video else None)
                emit_event(conn, "stage_progress", f"{ctx.stage}: {done}/{total}", job_id=ctx.job_id,
                           video_id=ctx.video_id, intake_id=ctx.job.get("intake_id"), stage=ctx.stage,
                           data={"stage": ctx.stage, "items_done": done, "items_total": total, "eta_s": eta, "progress": progress})

    def add_lease_wait(self, ctx: StageContext, waited_ms: int) -> None:
        if waited_ms <= 0:
            return
        with self._conn() as conn:
            conn.execute(
                "UPDATE job_stages SET lease_wait_ms = lease_wait_ms + ? WHERE job_id = ? AND stage = ? AND attempt = ?",
                (waited_ms, ctx.job_id, ctx.stage, ctx.attempt),
            )

    # Ending a job ---------------------------------------------------------------------------------------
    def _end_job(self, job: dict[str, Any], status: str, **columns: Any) -> bool:
        """Set the final state, but only while this worker still owns the job. False if it does not."""
        assignments = ", ".join(f"{name} = ?" for name in columns)
        with self._conn() as conn, transaction(conn):
            changed = conn.execute(
                f"UPDATE jobs SET status = ?, lease_owner = NULL, lease_expires_at = NULL, heartbeat_at = NULL"
                f"{', ' + assignments if assignments else ''}"
                " WHERE job_id = ? AND lease_owner = ? AND status = 'running'",
                (status, *columns.values(), job["job_id"], self.worker_id),
            ).rowcount
        return changed == 1

    def _complete_job(self, job: dict[str, Any]) -> None:
        if not self._end_job(job, "succeeded", finished_at=to_iso(self.clock())):
            self.check_job_lease(job["job_id"])
            raise JobLeaseLost(job["job_id"])
        with self._conn() as conn:
            if job["job_type"] == "ingest" and job["video_id"]:
                # The video is Ready only when vector_upsert says so. Here it keeps the last group it reached.
                job_states.set_video(conn, job["video_id"], progress=job_progress("ingest", job["from_stage"], library.stage_states(conn, job["job_id"])))
            emit_event(conn, "status_changed", f"Job {job['job_type']} succeeded", job_id=job["job_id"],
                       video_id=job["video_id"], intake_id=job["intake_id"],
                       data={"scope": "job", "old": "running", "new": "succeeded", "progress": 1.0,
                             "job_type": job["job_type"]})
        log.info("Job %s succeeded", job["job_id"])

    def _fail_job(self, job: dict[str, Any], stage: str | None, code: str, message: str, *, retryable: bool | None,
                  ctx: StageContext | None = None) -> None:
        """Fail the job. A retryable error is scheduled for another attempt after its back-off; an out-of-memory
        error also halves the stage's batch size for that attempt."""
        automatic = retries_automatically(code, job["attempt"]) if retryable is None else retryable
        will_retry = automatic and job["attempt"] < job["max_auto_attempts"]
        params = json.loads(job.get("params") or "{}")
        if code == "E_GPU_OOM":
            release_gpu_cache()  # whatever the failed stage left cached must not starve the next job
        if code == "E_GPU_OOM" and stage:
            used = (ctx._batch_used if ctx is not None else None) or params.get("batch_sizes", {}).get(stage)
            if used:
                params.setdefault("batch_sizes", {})[stage] = max(1, int(used) // 2)
        columns: dict[str, Any] = {"finished_at": to_iso(self.clock()), "error_code": code, "error_message": message[:2000], "params": json.dumps(params)}
        if not self._end_job(job, "failed", **columns):
            self.check_job_lease(job["job_id"])
            raise JobLeaseLost(job["job_id"])
        with self._conn() as conn, transaction(conn):
            if job["job_type"] == "ingest":
                job_states.set_video(conn, job["video_id"], status="failed", last_error_code=code, last_error_message=message[:2000])
            if job["job_type"] == "youtube_fetch" and job["intake_id"] and not will_retry:
                conn.execute("UPDATE intakes SET state = 'failed', error_message = ?, updated_at = ? WHERE intake_id = ?",
                             (f"{code}: {message}"[:500], to_iso(self.clock()), job["intake_id"]))
            emit_event(conn, "error", message, level="error", job_id=job["job_id"], video_id=job["video_id"],
                       intake_id=job["intake_id"], stage=stage,
                       data={"code": code, "message": message, "stage": stage, "retryable": automatic})
            emit_event(conn, "status_changed", f"Job {job['job_type']} failed", job_id=job["job_id"],
                       video_id=job["video_id"], intake_id=job["intake_id"],
                       data={"scope": "job", "old": "running", "new": "failed", "job_type": job["job_type"]})
            if will_retry:
                delay = self.backoff_s(job["attempt"])
                emit_event(conn, "retry_scheduled", f"Retrying in {delay} s", level="info", job_id=job["job_id"], video_id=job["video_id"],
                           intake_id=job["intake_id"], stage=stage,
                           data={"delay_s": delay, "attempt": job["attempt"] + 1, "reason": code})
        log.error("Job %s failed at %s: %s %s%s", job["job_id"], stage, code, message, " (will retry)" if will_retry else "")

    def _after_cancel(self, job: dict[str, Any]) -> None:
        """The API already marked the job and the video; clean up what the worker left half done."""
        with self._conn() as conn, transaction(conn):
            conn.execute("UPDATE job_stages SET status = 'failed', error_code = 'E_CANCELLED', error_message = 'Cancelled',"
                         " finished_at = ? WHERE job_id = ? AND status IN ('running', 'pending')", (to_iso(self.clock()), job["job_id"]))

    def _pause_job(self, job: dict[str, Any], pause: AwaitingInput) -> None:
        """I9: the job releases its lease and waits in ``awaiting_input``; the API's decision re-queues it."""
        params = {**json.loads(job.get("params") or "{}"), **pause.params}
        if not self._end_job(job, "awaiting_input", from_stage=pause.next_stage, current_stage=pause.next_stage, params=json.dumps(params)):
            self.check_job_lease(job["job_id"])
            raise JobLeaseLost(job["job_id"])
        with self._conn() as conn, transaction(conn):
            for event_type, message, data in pause.events:
                emit_event(conn, event_type, message, job_id=job["job_id"], video_id=job["video_id"], intake_id=job["intake_id"],
                           data=data)
            emit_event(conn, "status_changed", f"Job {job['job_type']} is waiting for input", job_id=job["job_id"],
                       video_id=job["video_id"], intake_id=job["intake_id"],
                       data={"scope": "job", "old": "running", "new": "awaiting_input", "job_type": job["job_type"]})
        log.info("Job %s waits for input before %s: %s", job["job_id"], pause.next_stage, pause.message)

    def _requeue_job(self, job: dict[str, Any], next_stage: str, reason: str) -> None:
        """Graceful stop: the job goes back in the queue and resumes at ``next_stage``."""
        if not self._end_job(job, "queued", from_stage=next_stage, current_stage=next_stage):
            raise JobLeaseLost(job["job_id"])
        with self._conn() as conn:
            emit_event(conn, "status_changed", f"Job {job['job_type']} re-queued: {reason}", job_id=job["job_id"],
                       video_id=job["video_id"], intake_id=job["intake_id"], stage=next_stage,
                       data={"scope": "job", "old": "running", "new": "queued", "job_type": job["job_type"]})
        log.info("Job %s re-queued at stage %s (%s)", job["job_id"], next_stage, reason)
