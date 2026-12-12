"""Library maintenance in the worker: the ``bundle_export`` and ``bundle_import`` stages, the ``storage_reclaim`` job,
and the daily scan (usage, expired bundles and staging folders, storage warnings)."""

from __future__ import annotations

import json
import logging
import time
from contextlib import closing
from typing import TYPE_CHECKING, Any

from wele.errors import WeleError
from wele.storage import bundles, reclaim, usage
from wele.storage.db import connect
from wele.worker.events import emit_event
from wele.worker.stages import StageContext, StageError, StageRegistry

if TYPE_CHECKING:
    from wele.worker.runner import Worker

log = logging.getLogger("wele.storage")

DAILY_S = 24 * 3600.0
STAGING_MAX_AGE_S = 24 * 3600.0


def _stage_error(error: Exception) -> StageError:
    if isinstance(error, bundles.BundleInvalid):
        return StageError("E_BUNDLE_INVALID", f"The bundle is not valid ({error.check}): {error.detail}", retryable=False)
    if isinstance(error, WeleError):
        return StageError(error.code, error.message, retryable=False)
    return StageError("E_INTERNAL", f"{type(error).__name__}: {error}"[:500], retryable=None)


def bundle_export_stage(ctx: StageContext) -> None:
    params = json.loads(ctx.job["params"] or "{}")
    try:
        bundles.export_bundle(ctx.resolver, params["bundle_id"], list(params["video_ids"]), bool(params["include_originals"]),
                              progress=ctx.progress, should_stop=ctx.should_stop, include_notes=bool(params.get("include_notes")))
    except InterruptedError:
        ctx.check_job_lease()
        from wele.worker.stages import StopRequested

        raise StopRequested() from None
    except (WeleError, bundles.BundleInvalid, OSError) as error:
        raise _stage_error(error) from None
    with closing(connect(ctx.resolver.db_path)) as conn:
        usage.check_warning(conn, ctx.resolver)  # the bundle file counts against the disk, not the library budget


def bundle_import_stage(ctx: StageContext) -> None:
    params = json.loads(ctx.job["params"] or "{}")
    intake_id = params["intake_id"]
    with closing(connect(ctx.resolver.db_path)) as conn:
        intake = conn.execute("SELECT * FROM intakes WHERE intake_id = ?", (intake_id,)).fetchone()
    if intake is None:
        raise StageError("E_INTERNAL", "The upload of this bundle no longer exists", retryable=False)
    path = ctx.resolver.physical(intake["staging_path"])
    if not path.is_file():
        raise StageError("E_BUNDLE_INVALID", "The uploaded bundle file is missing", retryable=False)
    try:
        report = bundles.import_bundle(ctx.resolver, path, progress=ctx.progress, job_id=ctx.job_id, should_stop=ctx.should_stop)
    except InterruptedError:
        from wele.worker.stages import StopRequested

        raise StopRequested() from None
    except (WeleError, bundles.BundleInvalid, OSError) as error:
        _mark_intake(ctx, intake_id, "failed", None, str(error))
        raise _stage_error(error) from None
    first: str | None = (report.imported or report.skipped or [None])[0]  # type: ignore[list-item]
    _mark_intake(ctx, intake_id, "registered", first, None)
    path.unlink(missing_ok=True)
    if path.parent.is_dir() and not any(path.parent.iterdir()):
        path.parent.rmdir()
    ctx.emit("status_changed", f"Imported {len(report.imported)} video(s); {len(report.skipped)} already in the library",
             data={"scope": "job", "old": "running", "new": "running", "job_type": "bundle_import", "imported": report.imported,
                   "skipped": report.skipped})
    if report.older_pipeline:
        ctx.emit("error", f"The bundle was made by an older pipeline ({', '.join(report.older_pipeline)}); its results were imported as they are. "
                 "Re-run a stage to refresh them.", level="warning",
                 data={"code": "W_OLDER_PIPELINE", "message": "older pipeline version", "stage": "bundle_import", "retryable": False})
    with closing(connect(ctx.resolver.db_path)) as conn:
        for video_id in report.imported:
            usage.record_video(conn, ctx.resolver, video_id)
        usage.check_warning(conn, ctx.resolver)


def _mark_intake(ctx: StageContext, intake_id: str, state: str, video_id: str | None, message: str | None) -> None:
    from wele.timeutil import utc_now_iso

    with closing(connect(ctx.resolver.db_path)) as conn:
        conn.execute("UPDATE intakes SET state = ?, video_id = ?, error_message = ?, updated_at = ? WHERE intake_id = ?",
                     (state, video_id, message[:500] if message else None, utc_now_iso(), intake_id))
        conn.commit()


def run_reclaim_job(worker: Worker, job: dict[str, Any]) -> None:
    """The whole ``storage_reclaim`` job (it has no stage in the contract). Raises :class:`StageError` on failure."""
    params = json.loads(job["params"] or "{}")
    with closing(connect(worker.resolver.db_path)) as conn:
        try:
            result = reclaim.run_action(conn, worker.resolver, params["action"], params.get("video_ids") or None)
        except WeleError as error:
            raise StageError(error.code, error.message, retryable=False) from None
        except OSError as error:
            raise StageError("E_INTERNAL", f"{type(error).__name__}: {error}"[:500], retryable=False) from None
        params["result"] = {"freed_bytes": result.freed_bytes, "files": result.files, "video_ids": result.video_ids}
        conn.execute("UPDATE jobs SET params = ? WHERE job_id = ?", (json.dumps(params), job["job_id"]))
        emit_event(conn, "status_changed", f"Freed {result.freed_bytes} bytes ({params['action']})", job_id=job["job_id"],
                   data={"scope": "job", "old": "running", "new": "running", "job_type": "storage_reclaim",
                         "freed_bytes": result.freed_bytes})
        conn.commit()


class Maintenance:
    """The daily scan. The worker calls :meth:`tick` on every poll; it does its work at most once a day (and once at start)."""

    def __init__(self, worker: Worker, interval_s: float = DAILY_S) -> None:
        self.worker, self.interval_s = worker, interval_s
        self._last: float | None = None

    def tick(self, now: float | None = None) -> bool:
        now = now if now is not None else time.monotonic()
        if self._last is not None and now - self._last < self.interval_s:
            return False
        self._last = now
        try:
            self.run()
        except Exception:  # noqa: BLE001  (maintenance must never stop the worker)
            log.exception("The daily library scan failed")
        return True

    def run(self) -> dict[str, int]:
        resolver = self.worker.resolver
        with closing(connect(resolver.db_path)) as conn:
            measured = usage.scan_all(conn, resolver)
            expired = bundles.delete_expired(conn, resolver)
            stale = self._expire_staging(conn)
            usage.check_warning(conn, resolver)
        from wele.operations import diagnostics

        old_diagnostics = diagnostics.delete_expired(resolver)  # I23: bundles are kept 7 days
        log.info("Daily scan: %d videos measured, %d expired bundle(s), %d diagnostics bundle(s) and %d old staging folder(s) removed",
                 measured, expired, old_diagnostics, stale)
        return {"videos": measured, "bundles": expired, "staging": stale, "diagnostics": old_diagnostics}

    def _expire_staging(self, conn: Any) -> int:
        """Staging folders of intakes that finished or were abandoned a day ago."""
        removed = 0
        staging = self.worker.resolver.physical("local-storage/staging")
        if not staging.is_dir():
            return 0
        import shutil

        active = {self.worker.resolver.physical(r["staging_path"]).parent
                  for r in conn.execute("SELECT staging_path FROM intakes WHERE state IN ('receiving', 'downloading', 'verifying')")}
        for folder in staging.iterdir():
            if folder.is_dir() and folder not in active and time.time() - folder.stat().st_mtime > STAGING_MAX_AGE_S:
                shutil.rmtree(folder, ignore_errors=True)
                removed += 1
        return removed


def register_maintenance(registry: StageRegistry) -> None:
    registry.register("bundle_export", bundle_export_stage, gpu=False)
    registry.register("bundle_import", bundle_import_stage, gpu=False)
