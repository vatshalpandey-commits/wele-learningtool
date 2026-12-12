"""Reading the library and jobs for the API: ``VideoSummary``, ``VideoDetail``, ``Job``, ``JobDetail`` (api.schema.json).

Everything here is a plain function over a SQLite connection, so the routes stay thin and the tests can call
them directly.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from wele.storage.paths import PathResolver
from wele.worker.errors import retries_automatically
from wele.worker.progress import StageState, eta_seconds, job_progress

ACTIVE_JOB_STATUSES = ("queued", "running", "awaiting_input")


def error_info(code: str, message: str | None, stage: str | None, attempt: int = 1) -> dict[str, Any]:
    return {"code": code, "message": message or code, "stage": stage, "retryable": retries_automatically(code, attempt), "details": {}}


def stage_states(conn: sqlite3.Connection, job_id: str, attempt: int | None = None) -> dict[str, StageState]:
    """The latest attempt of every stage of a job."""
    rows = conn.execute("SELECT stage, status, items_done, items_total, attempt FROM job_stages WHERE job_id = ? ORDER BY attempt, rowid",
                        (job_id,)).fetchall()
    return {r["stage"]: StageState(r["status"], r["items_done"], r["items_total"]) for r in rows}


def job_dict(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    states = stage_states(conn, row["job_id"])
    done = row["status"] == "succeeded"
    progress = 1.0 if done else job_progress(row["job_type"], row["from_stage"], states)
    eta = None
    if row["status"] in ("queued", "running"):
        duration = None
        if row["video_id"]:
            video = conn.execute("SELECT duration_s FROM videos WHERE video_id = ?", (row["video_id"],)).fetchone()
            duration = video["duration_s"] if video else None
        eta = eta_seconds(conn, row["job_type"], row["from_stage"], states, duration)
    error = error_info(row["error_code"], row["error_message"], row["current_stage"], row["attempt"]) if row["error_code"] else None
    return {
        "job_id": row["job_id"], "job_type": row["job_type"], "video_id": row["video_id"], "intake_id": row["intake_id"],
        "status": row["status"], "priority": row["priority"], "attempt": row["attempt"], "current_stage": row["current_stage"],
        "progress": progress, "eta_s": eta, "error": error, "created_at": row["created_at"], "started_at": row["started_at"],
        "finished_at": row["finished_at"],
    }


def job_detail(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    stages = []
    for s in conn.execute("SELECT * FROM job_stages WHERE job_id = ? ORDER BY started_at, rowid", (row["job_id"],)):
        stages.append({
            "stage": s["stage"], "attempt": s["attempt"], "status": s["status"], "items_done": s["items_done"],
            "items_total": s["items_total"], "duration_ms": s["duration_ms"], "lease_wait_ms": s["lease_wait_ms"],
            "peak_vram_mb": s["peak_vram_mb"], "gpu_temp_max_c": s["gpu_temp_max_c"], "gpu_throttled": bool(s["gpu_throttled"]),
            "reused": s["status"] == "skipped" and not s["error_message"],  # a dev skip carries "not_implemented"
            "error": error_info(s["error_code"], s["error_message"], s["stage"], s["attempt"]) if s["error_code"] else None,
        })
    return {"job": job_dict(conn, row), "stages": stages}


def waiting_for_gpu(conn: sqlite3.Connection, job_id: str) -> bool:
    last = conn.execute("SELECT event_type FROM job_events WHERE job_id = ? AND event_type IN ('lease_waiting', 'lease_acquired')"
                        " ORDER BY event_id DESC LIMIT 1", (job_id,)).fetchone()
    return bool(last and last["event_type"] == "lease_waiting")


def active_job(conn: sqlite3.Connection, video_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM jobs WHERE video_id = ? AND status IN ('queued', 'running', 'awaiting_input') ORDER BY created_at DESC LIMIT 1",
        (video_id,)).fetchone()


def video_summary(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    video_id = row["video_id"]
    shares = json.loads(row["language_shares"]) if row["language_shares"] else {}
    languages = [lang for lang, share in sorted(shares.items(), key=lambda kv: -kv[1]) if share > 0 and lang in ("en", "hi", "ta", "ml")]
    job = active_job(conn, video_id)
    active = needs_input = None
    if job is not None:
        d = job_dict(conn, job)
        active = {"job_id": d["job_id"], "job_type": d["job_type"], "status": d["status"], "current_stage": d["current_stage"],
                  "progress": d["progress"], "eta_s": d["eta_s"], "waiting_for_gpu": waiting_for_gpu(conn, job["job_id"])}
        if job["status"] == "awaiting_input":
            near = (json.loads(job["params"]) if job["params"] else {}).get("near_duplicate")
            if near:
                needs_input = {"matched_video_id": near["matched_video_id"], "matched_title": near["matched_title"], "similarity": near["similarity"]}
    last_error = None
    if row["status"] == "failed" and row["last_error_code"]:
        failed = conn.execute("SELECT current_stage, attempt FROM jobs WHERE video_id = ? AND status IN ('failed', 'cancelled')"
                              " ORDER BY created_at DESC LIMIT 1", (video_id,)).fetchone()
        last_error = error_info(row["last_error_code"], row["last_error_message"], failed["current_stage"] if failed else None,
                                failed["attempt"] if failed else 1)
    chapters = conn.execute("SELECT 1 FROM stage_artifacts WHERE video_id = ? AND artifact_type = 'chapters' AND variant = '' AND is_current = 1",
                            (video_id,)).fetchone()
    return {
        "video_id": video_id, "title": row["title"], "status": row["status"], "progress": row["progress"],
        "duration_s": row["duration_s"], "primary_language": row["primary_language"], "languages": languages,
        "source_type": row["source_type"], "poster_url": f"/media/videos/{video_id}/poster" if row["poster_path"] else None,
        "created_at": row["created_at"], "ready_at": row["ready_at"], "chapters_ready": chapters is not None,
        "needs_input": needs_input, "active_job": active, "last_error": last_error,
        "resume_s": row["resume_s"] if "resume_s" in row.keys() else None,  # ADR-0025
        "resume_at": row["resume_at"] if "resume_at" in row.keys() else None,
    }


def dir_size(path: Path) -> int:
    total = 0
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        for item in path.rglob("*"):
            try:
                if item.is_file():
                    total += item.stat().st_size
            except OSError:
                continue
    return total


def storage_bytes(resolver: PathResolver, row: sqlite3.Row) -> int:
    video_id = row["video_id"]
    total = dir_size(resolver.data_root / "audio" / video_id) + dir_size(resolver.data_root / "frames" / video_id)
    total += dir_size(resolver.data_root / "artifacts" / video_id)
    folder = resolver.data_root / "videos" / video_id
    total += dir_size(folder)  # source, playback, poster (an archived original is not counted: it is elsewhere)
    return total


def video_detail(conn: sqlite3.Connection, resolver: PathResolver, row: sqlite3.Row) -> dict[str, Any]:
    video_id = row["video_id"]
    return {
        "video": video_summary(conn, row),
        "media": {
            "original_filename": row["original_filename"], "size_bytes": row["size_bytes"], "container": row["container"],
            "video_codec": row["video_codec"], "audio_codec": row["audio_codec"], "width": row["width"], "height": row["height"],
            "fps": row["fps"], "has_audio": None if row["has_audio"] is None else bool(row["has_audio"]),
            "playback_strategy": row["playback_strategy"],
            "play_url": f"/media/videos/{video_id}/play" if row["playback_strategy"] else None,
            "original_location": row["original_location"],
        },
        "counts": {"segments": row["segment_count"], "frames": row["frame_count"], "records": row["record_count"]},
        "storage_bytes": storage_bytes(resolver, row), "pipeline_version": row["pipeline_version"],
    }
