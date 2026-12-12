"""Job state transitions shared by the API and the worker (WF-06 sections 1 and 3).

    queued -> running -> succeeded | failed | cancelled | awaiting_input
    failed -> queued       automatic retry (30 s, 2 min, 10 min back-off) or a manual retry
    queued | running | awaiting_input -> cancelled      the user cancels

A running job is cancelled by changing its row: the worker notices at its next batch boundary (its
heartbeat and ``check_job_lease`` see the new status) and stops. Nothing is killed from outside.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from wele.errors import WeleError
from wele.timeutil import utc_now_iso
from wele.worker.events import emit_event

ACTIVE = ("queued", "running", "awaiting_input")


def get_job(conn: sqlite3.Connection, job_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    if row is None:
        raise WeleError("E_NOT_FOUND", f"No job {job_id}")
    return row  # type: ignore[no-any-return]


def set_video(conn: sqlite3.Connection, video_id: str | None, **columns: Any) -> None:
    if video_id is None:
        return
    columns["updated_at"] = utc_now_iso()
    names = ", ".join(f"{k} = ?" for k in columns)
    conn.execute(f"UPDATE videos SET {names} WHERE video_id = ?", (*columns.values(), video_id))


def cancel_job(conn: sqlite3.Connection, job_id: str) -> sqlite3.Row:
    """Cancel a queued, running or paused job. The video is marked failed with ``E_CANCELLED``; the user is
    offered Retry or Delete. Must run inside a transaction."""
    job = get_job(conn, job_id)
    if job["status"] not in ACTIVE:
        raise WeleError("E_CONFLICT", f"The job is {job['status']} and cannot be cancelled")
    now = utc_now_iso()
    conn.execute(
        "UPDATE jobs SET status = 'cancelled', error_code = 'E_CANCELLED', error_message = 'Cancelled by the user', finished_at = ?,"
        " lease_owner = NULL, lease_expires_at = NULL, heartbeat_at = NULL WHERE job_id = ?", (now, job_id))
    if job["job_type"] == "ingest":
        set_video(conn, job["video_id"], status="failed", last_error_code="E_CANCELLED", last_error_message="Cancelled by the user")
    if job["job_type"] == "youtube_fetch" and job["intake_id"]:
        conn.execute("UPDATE intakes SET state = 'failed', error_message = 'E_CANCELLED: Cancelled by the user', updated_at = ? WHERE intake_id = ?",
                     (now, job["intake_id"]))
    emit_event(conn, "status_changed", f"Job {job['job_type']} cancelled", job_id=job_id, video_id=job["video_id"], intake_id=job["intake_id"],
               data={"scope": "job", "old": job["status"], "new": "cancelled", "job_type": job["job_type"]})
    return get_job(conn, job_id)


def requeue_for_retry(conn: sqlite3.Connection, job: sqlite3.Row, *, manual: bool) -> sqlite3.Row:
    """Start the next attempt of a failed or cancelled job at the stage where it stopped. A manual retry always
    works and gets a fresh allowance of automatic retries; the automatic one keeps counting. Raises
    ``sqlite3.IntegrityError`` if the video already has another active processing job."""
    attempt = job["attempt"] + 1
    max_attempts = attempt + 2 if manual else job["max_auto_attempts"]
    conn.execute(
        "UPDATE jobs SET status = 'queued', attempt = ?, max_auto_attempts = ?, from_stage = COALESCE(current_stage, from_stage),"
        " error_code = NULL, error_message = NULL, finished_at = NULL, lease_owner = NULL, lease_expires_at = NULL, heartbeat_at = NULL"
        " WHERE job_id = ? AND status IN ('failed', 'cancelled')", (attempt, max_attempts, job["job_id"]))
    if job["job_type"] == "ingest":
        set_video(conn, job["video_id"], status="queued", last_error_code=None, last_error_message=None)
    emit_event(conn, "status_changed", f"Job {job['job_type']} queued for attempt {attempt}", job_id=job["job_id"], video_id=job["video_id"],
               intake_id=job["intake_id"], stage=job["current_stage"],
               data={"scope": "job", "old": job["status"], "new": "queued", "job_type": job["job_type"], "attempt": attempt})
    return get_job(conn, job["job_id"])


def create_rerun(conn: sqlite3.Connection, video_id: str, from_stage: str, params: dict[str, Any] | None = None) -> str:
    """Queue a ``rerun_stage`` job (I5). ``params`` may carry a ``scope`` (WF-01 section 7: the segment IDs of a
    partial re-index). Raises ``sqlite3.IntegrityError`` if one is already active for the video."""
    import uuid

    job_id = str(uuid.uuid4())
    conn.execute("INSERT INTO jobs (job_id, job_type, video_id, status, from_stage, params, created_at)"
                 " VALUES (?, 'rerun_stage', ?, 'queued', ?, ?, ?)",
                 (job_id, video_id, from_stage, json.dumps(params or {}), utc_now_iso()))
    return job_id
