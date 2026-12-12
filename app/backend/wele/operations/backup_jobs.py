"""Backups in the worker and the API (I22): the ``backup`` stage, ``backup_runs`` rows, the daily scheduler and
queueing a run.

The scheduler runs in the worker loop. When ``backup_time`` (local time, ``HH:MM``) and ``backup_folder`` are set,
it queues one ``backup`` job per day, once that time has passed and no backup job was created since. The worker
runs one job at a time, so a backup that comes due while another job runs waits until that job ends.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
import uuid
from collections.abc import Callable
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from wele.errors import WeleError
from wele.operations import backup as engine
from wele.storage import app_settings
from wele.storage.db import connect, transaction
from wele.timeutil import from_iso, to_iso, utc_now_iso
from wele.worker.events import emit_event

if TYPE_CHECKING:
    from wele.worker.runner import Worker
    from wele.worker.stages import StageContext, StageRegistry

log = logging.getLogger("wele.backup")

ACTIVE = ("queued", "running")


# Queueing -------------------------------------------------------------------------------------------------------

def active_backup(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute(  # type: ignore[no-any-return]
        "SELECT * FROM jobs WHERE job_type = 'backup' AND status IN ('queued', 'running') ORDER BY created_at LIMIT 1").fetchone()


def queue_backup(conn: sqlite3.Connection, *, reason: str) -> str:
    """Insert a queued ``backup`` job. Raises ``WeleError(E_CONFLICT)`` when no folder is set or one is active.
    Call inside a transaction."""
    if not app_settings.get_value(conn, "backup_folder"):
        raise WeleError("E_CONFLICT", "No backup folder is set. Choose one in Settings → Backups first.")
    if active_backup(conn) is not None:
        raise WeleError("E_CONFLICT", "A backup is already queued or running.")
    job_id = str(uuid.uuid4())
    conn.execute("INSERT INTO jobs (job_id, job_type, status, params, created_at) VALUES (?, 'backup', 'queued', ?, ?)",
                 (job_id, json.dumps({"reason": reason}), utc_now_iso()))
    emit_event(conn, "status_changed", "Backup queued", job_id=job_id,
               data={"scope": "job", "old": None, "new": "queued", "job_type": "backup"})
    return job_id


# backup_runs -----------------------------------------------------------------------------------------------------

def list_runs(conn: sqlite3.Connection, limit: int = 100) -> list[dict[str, Any]]:
    """``BackupRun[]``, newest first."""
    rows = conn.execute(
        "SELECT r.*, j.error_message FROM backup_runs r LEFT JOIN jobs j ON j.job_id = r.job_id"
        " ORDER BY r.started_at DESC, r.rowid DESC LIMIT ?", (limit,)).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        error = None
        if row["error_code"]:
            error = {"code": row["error_code"], "message": row["error_message"] or row["error_code"]}
        out.append({
            "run_id": row["run_id"], "job_id": row["job_id"], "status": row["status"], "started_at": row["started_at"],
            "finished_at": row["finished_at"], "set_name": row["set_name"], "files_total": row["files_total"],
            "bytes_new": row["bytes_new"], "bytes_total": row["bytes_total"], "error": error,
        })
    return out


def _start_run(db_path: Any, job_id: str, folder: str) -> str:
    run_id = str(uuid.uuid4())
    with closing(connect(db_path)) as conn, transaction(conn):
        conn.execute("INSERT INTO backup_runs (run_id, job_id, status, backup_folder, started_at) VALUES (?, ?, 'running', ?, ?)",
                     (run_id, job_id, folder, utc_now_iso()))
    return run_id


def _finish_run(db_path: Any, run_id: str, *, result: engine.BackupResult | None = None, error_code: str | None = None) -> None:
    with closing(connect(db_path)) as conn, transaction(conn):
        if result is not None:
            conn.execute("UPDATE backup_runs SET status = 'succeeded', set_name = ?, files_total = ?, bytes_new = ?, bytes_total = ?,"
                         " finished_at = ? WHERE run_id = ?",
                         (result.set_name, result.files_total, result.bytes_new, result.bytes_total, utc_now_iso(), run_id))
        else:
            conn.execute("UPDATE backup_runs SET status = 'failed', error_code = ?, finished_at = ? WHERE run_id = ?",
                         (error_code, utc_now_iso(), run_id))


def fail_orphaned_runs(db_path: Any) -> int:
    """Runs left ``running`` by a worker that stopped: their job is re-queued and starts a new run."""
    with closing(connect(db_path)) as conn, transaction(conn):
        return conn.execute(
            "UPDATE backup_runs SET status = 'failed', error_code = 'E_INTERNAL', finished_at = ? WHERE status = 'running'"
            " AND job_id NOT IN (SELECT job_id FROM jobs WHERE status = 'running')", (utc_now_iso(),)).rowcount


# The stage ------------------------------------------------------------------------------------------------------

def backup_stage(ctx: StageContext) -> None:
    from wele.worker.stages import StageError, StopRequested

    with closing(connect(ctx.resolver.db_path)) as conn:
        folder = app_settings.get_value(conn, "backup_folder")
        keep = int(app_settings.get_value(conn, "backup_keep") or 7)
        include_media = bool(app_settings.get_value(conn, "backup_include_media"))  # ADR-0026
    fail_orphaned_runs(ctx.resolver.db_path)
    run_id = _start_run(ctx.resolver.db_path, ctx.job_id, str(folder or ""))
    snapshot = _snapshot_source(ctx)
    try:
        result = engine.run_backup(ctx.resolver, str(folder or ""), keep, snapshot=snapshot, progress=ctx.progress,
                                   should_stop=ctx.should_stop, include_media=include_media)
    except InterruptedError:
        _finish_run(ctx.resolver.db_path, run_id, error_code="E_CANCELLED")
        raise StopRequested() from None
    except engine.BackupTargetUnavailable as error:
        _finish_run(ctx.resolver.db_path, run_id, error_code=error.code)
        raise StageError(error.code, error.message, retryable=True) from None
    except OSError as error:
        code = "E_DISK_FULL" if getattr(error, "errno", None) == 28 or getattr(error, "winerror", None) in (39, 112) else "E_BACKUP_TARGET_UNAVAILABLE"
        _finish_run(ctx.resolver.db_path, run_id, error_code=code)
        raise StageError(code, f"The backup could not be written: {error}"[:500], retryable=code != "E_DISK_FULL") from None
    except Exception as error:
        _finish_run(ctx.resolver.db_path, run_id, error_code="E_INTERNAL")
        raise StageError("E_INTERNAL", f"{type(error).__name__}: {error}"[:500]) from None
    finally:
        if snapshot is not None:
            snapshot.client.close()
    _finish_run(ctx.resolver.db_path, run_id, result=result)
    for warning in result.warnings:
        ctx.emit("error", warning, level="warning",
                 data={"code": "W_BACKUP", "message": warning, "stage": "backup", "retryable": False})
    ctx.emit("status_changed", f"Backup set {result.set_name}: {result.files_total} files, {result.bytes_new} bytes new",
             data={"scope": "job", "old": "running", "new": "running", "job_type": "backup", "set_name": result.set_name,
                   "files_total": result.files_total, "bytes_new": result.bytes_new, "bytes_total": result.bytes_total})


def _snapshot_source(ctx: StageContext) -> engine.SnapshotSource | None:
    factory = getattr(ctx.worker, "qdrant_factory", None)  # tests put a client factory here
    try:
        if factory is not None:
            return engine.SnapshotSource(factory())
        from wele.vectordb.qdrant import QdrantClient

        guard = ctx.worker.guard
        if guard is None:
            from wele.offline_guard import OfflineGuard

            guard = OfflineGuard(enabled=True)
        return engine.SnapshotSource(QdrantClient.from_settings(ctx.settings, guard))
    except Exception as error:  # noqa: BLE001
        log.warning("No Qdrant client for the backup snapshot: %s", error)
        return None


def register_backup(registry: StageRegistry) -> None:
    registry.register("backup", backup_stage, gpu=False)


# The daily scheduler --------------------------------------------------------------------------------------------

class BackupScheduler:
    """Queues the nightly backup. The worker calls :meth:`tick` on every poll; it checks at most every ``check_s``."""

    def __init__(self, worker: Worker, *, check_s: float = 30.0, now: Callable[[], datetime] | None = None) -> None:
        self.worker, self.check_s = worker, check_s
        self._now = now or (lambda: datetime.now().astimezone())
        self._last_check: float | None = None

    def tick(self, monotonic: float | None = None) -> str | None:
        moment = monotonic if monotonic is not None else time.monotonic()
        if self._last_check is not None and moment - self._last_check < self.check_s:
            return None
        self._last_check = moment
        try:
            return self.check()
        except Exception:  # noqa: BLE001  (scheduling must never stop the worker)
            log.exception("The backup scheduler failed")
            return None

    def check(self) -> str | None:
        """Queue a backup if one is due. Returns the new job's ID, or None."""
        with closing(connect(self.worker.resolver.db_path)) as conn, transaction(conn):
            values = app_settings.get_all(conn)
            due = due_since(values.get("backup_time"), self._now())
            if due is None or not values.get("backup_folder"):
                return None
            changed = conn.execute("SELECT updated_at FROM app_settings WHERE key = 'backup_time'").fetchone()
            if changed is not None and changed["updated_at"] and from_iso(changed["updated_at"]) > due:
                return None  # the time was set after that slot: the first backup is at the next one
            last = conn.execute("SELECT MAX(created_at) AS t FROM jobs WHERE job_type = 'backup'").fetchone()["t"]
            if last is not None and from_iso(last) >= due:
                return None
            if active_backup(conn) is not None:
                return None
            job_id = queue_backup(conn, reason="scheduled")
        log.info("Queued the nightly backup (due at %s)", to_iso(due))
        return job_id


def due_since(backup_time: str | None, now: datetime) -> datetime | None:
    """The most recent scheduled moment (UTC) at or before ``now`` for a daily local ``HH:MM``, or None when it is off."""
    if not backup_time:
        return None
    hour, minute = (int(part) for part in str(backup_time).split(":"))
    local = now if now.tzinfo is not None else now.astimezone()
    slot = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if slot > local:
        slot -= timedelta(days=1)
    return slot.astimezone(timezone.utc)
