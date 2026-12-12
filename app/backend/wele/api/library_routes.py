"""Library and job routes (REST_API "Videos", "Jobs", ``GET /system/gpu``)."""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Literal

from fastapi import APIRouter, Query, Request, Response
from starlette.concurrency import run_in_threadpool

from wele import jobs as job_states
from wele import library
from wele.api.body import validated
from wele.api.errors import ApiError
from wele.api.security import JsonRoute
from wele.api.state import ApiState, get_state
from wele.errors import WeleError
from wele.ids import is_uuid
from wele.storage.db import transaction
from wele.storage.deletion import delete_video
from wele.storage.intakes import decode_cursor, encode_cursor
from wele.system import read_gpu_info
from wele.timeutil import utc_now_iso
from wele.worker.events import emit_event
from wele.worker.gpu_lease import GpuLease
from wele.worker.stages import INGEST_STAGES

router = APIRouter(prefix="/api/v1", route_class=JsonRoute, tags=["library"])

VideoStatus = Literal["queued", "extracting", "transcribing", "analyzing_frames", "indexing", "ready", "failed"]
Language = Literal["en", "hi", "ta", "ml", "mixed"]
Sort = Literal["created_desc", "title", "duration"]
JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled", "awaiting_input"]
Limit = Query(default=50, ge=1, le=100)


def _video_row(conn: sqlite3.Connection, video_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone() if is_uuid(video_id) else None
    if row is None:
        raise ApiError("E_NOT_FOUND", f"No video {video_id}")
    return row  # type: ignore[no-any-return]


def _job_row(conn: sqlite3.Connection, job_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone() if is_uuid(job_id) else None
    if row is None:
        raise ApiError("E_NOT_FOUND", f"No job {job_id}")
    return row  # type: ignore[no-any-return]


# Library list ---------------------------------------------------------------------------------------------

def _like(text: str) -> str:
    return "%" + text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def list_videos(state: ApiState, *, status: str | None, language: str | None, q: str | None, sort: str, limit: int, cursor: str | None) -> dict[str, Any]:
    where: list[str] = []
    params: list[Any] = []
    if status:
        where.append("status = ?")
        params.append(status)
    if language == "mixed":
        where.append("primary_language = 'mixed'")
    elif language:
        where.append("(primary_language = ? OR COALESCE(json_extract(language_shares, '$.' || ?), 0) > 0)")
        params += [language, language]
    if q and q.strip():
        where.append("title LIKE ? ESCAPE '\\'")
        params.append(_like(q.strip()))
    after = decode_cursor(cursor)
    if sort == "title":
        key, order, compare = "lower(title)", "lower(title) ASC, video_id ASC", ">"
    elif sort == "duration":
        key, order, compare = "COALESCE(duration_s, -1)", "COALESCE(duration_s, -1) DESC, video_id DESC", "<"
    else:
        key, order, compare = "created_at", "created_at DESC, video_id DESC", "<"
    if after:
        value: Any = after[0]
        if sort == "duration":
            try:
                value = float(value)
            except ValueError:
                raise WeleError("E_VALIDATION", "cursor is not valid", details={"errors": [{"loc": ["cursor"], "msg": "not a valid cursor"}]}) from None
        where.append(f"({key} {compare} ? OR ({key} = ? AND video_id {compare} ?))")
        params += [value, value, after[1]]
    sql = "SELECT *, " + key + " AS sort_key FROM videos" + (" WHERE " + " AND ".join(where) if where else "") + f" ORDER BY {order} LIMIT ?"
    with state.db() as conn:
        rows = conn.execute(sql, (*params, limit + 1)).fetchall()
        page = rows[:limit]
        items = [library.video_summary(conn, row) for row in page]
    next_cursor = encode_cursor(str(page[-1]["sort_key"]), page[-1]["video_id"]) if len(rows) > limit else None
    return {"items": items, "next_cursor": next_cursor}


@router.get("/videos")
async def get_videos(
    request: Request, status: VideoStatus | None = None, language: Language | None = None, q: str | None = Query(default=None, max_length=200),
    sort: Sort = "created_desc", limit: int = Limit, cursor: str | None = None,
) -> dict[str, Any]:
    return await run_in_threadpool(list_videos, get_state(request), status=status, language=language, q=q, sort=sort, limit=limit, cursor=cursor)


@router.get("/videos/{video_id}")
async def get_video(request: Request, video_id: str) -> dict[str, Any]:
    state = get_state(request)

    def read() -> dict[str, Any]:
        with state.db() as conn:
            detail = library.video_detail(conn, state.resolver, _video_row(conn, video_id))
        state.warm_question_models()  # ADR-0034: a lecture opened is a question coming; load its models now
        return detail

    return await run_in_threadpool(read)


@router.patch("/videos/{video_id}")
async def rename_video(request: Request, video_id: str) -> dict[str, Any]:
    body = await validated(request, "VideoPatch")
    title = " ".join(body["title"].split())
    if not title:
        raise ApiError("E_VALIDATION", "title must not be empty", details={"errors": [{"loc": ["body", "title"], "msg": "must not be empty"}]})
    state = get_state(request)

    def write() -> dict[str, Any]:
        with state.db() as conn:
            _video_row(conn, video_id)
            with transaction(conn):
                job_states.set_video(conn, video_id, title=title)
            from wele.storage.artifacts import ArtifactStore

            ArtifactStore(state.resolver).write_manifest(video_id, conn)
            return library.video_detail(conn, state.resolver, _video_row(conn, video_id))

    return await run_in_threadpool(write)


@router.delete("/videos/{video_id}", status_code=204)
async def remove_video(request: Request, video_id: str) -> Response:
    state = get_state(request)
    if not is_uuid(video_id):
        raise ApiError("E_NOT_FOUND", f"No video {video_id}")
    await run_in_threadpool(delete_video, state.resolver, video_id)
    return Response(status_code=204)


# Video actions --------------------------------------------------------------------------------------------

def _active(conn: sqlite3.Connection, video_id: str) -> sqlite3.Row | None:
    return library.active_job(conn, video_id)


def retry_video(state: ApiState, video_id: str) -> dict[str, Any]:
    with state.db() as conn:
        video = _video_row(conn, video_id)
        if video["status"] != "failed":
            raise ApiError("E_CONFLICT", f"The video is {video['status']}; only a failed video can be retried")
        job = conn.execute("SELECT * FROM jobs WHERE video_id = ? AND status IN ('failed', 'cancelled') ORDER BY created_at DESC, rowid DESC LIMIT 1",
                           (video_id,)).fetchone()
        if job is None:
            raise ApiError("E_CONFLICT", "There is no failed job to retry")
        try:
            with transaction(conn):
                row = job_states.requeue_for_retry(conn, job, manual=True)
        except sqlite3.IntegrityError:
            raise ApiError("E_CONFLICT", "The video already has an active job") from None
        return library.job_dict(conn, row)


def cancel_video(state: ApiState, video_id: str) -> dict[str, Any]:
    with state.db() as conn:
        _video_row(conn, video_id)
        job = _active(conn, video_id)
        if job is None:
            raise ApiError("E_CONFLICT", "The video has no active job to cancel")
        with transaction(conn):
            row = job_states.cancel_job(conn, job["job_id"])
        return library.job_dict(conn, row)


def reprocess_video(state: ApiState, video_id: str, from_stage: str) -> dict[str, Any]:
    if from_stage not in INGEST_STAGES:
        raise ApiError("E_VALIDATION", f"from_stage must be one of the ingest stages: {', '.join(INGEST_STAGES)}",
                       details={"errors": [{"loc": ["body", "from_stage"], "msg": "not an ingest stage"}]})
    with state.db() as conn:
        video = _video_row(conn, video_id)
        if video["status"] not in ("ready", "failed"):
            raise ApiError("E_CONFLICT", f"The video is {video['status']}; wait for it to finish first")
        if _active(conn, video_id) is not None:
            raise ApiError("E_CONFLICT", "The video already has an active job")
        try:
            with transaction(conn):
                job_id = job_states.create_rerun(conn, video_id, from_stage)
                emit_event(conn, "status_changed", "Job rerun_stage queued", job_id=job_id, video_id=video_id, stage=from_stage,
                           data={"scope": "job", "old": None, "new": "queued", "job_type": "rerun_stage"})
        except sqlite3.IntegrityError:
            raise ApiError("E_CONFLICT", "The video already has an active job") from None
        return library.job_dict(conn, job_states.get_job(conn, job_id))


@router.post("/videos/{video_id}/retry", status_code=202)
async def post_retry(request: Request, video_id: str) -> dict[str, Any]:
    return await run_in_threadpool(retry_video, get_state(request), video_id)


@router.post("/videos/{video_id}/cancel", status_code=202)
async def post_cancel(request: Request, video_id: str) -> dict[str, Any]:
    return await run_in_threadpool(cancel_video, get_state(request), video_id)


@router.post("/videos/{video_id}/reprocess", status_code=202)
async def post_reprocess(request: Request, video_id: str) -> dict[str, Any]:
    body = await validated(request, "ReprocessRequest")
    return await run_in_threadpool(reprocess_video, get_state(request), video_id, body["from_stage"])


def decide_near_duplicate(state: ApiState, video_id: str, decision: str) -> dict[str, Any] | None:
    """I9: the job waits in ``awaiting_input`` (``frame_candidates`` puts it there). Keep both: it resumes at
    ``frame_gating``. Skip: the video is removed and its intake is linked to the matching video."""
    with state.db() as conn:
        _video_row(conn, video_id)
        job = conn.execute("SELECT * FROM jobs WHERE video_id = ? AND status = 'awaiting_input'", (video_id,)).fetchone()
        if job is None:
            raise ApiError("E_CONFLICT", "The video is not waiting for a decision")
        if decision == "skip":
            matched = (json.loads(job["params"] or "{}").get("near_duplicate") or {}).get("matched_video_id")
            intakes = [r["intake_id"] for r in conn.execute("SELECT intake_id FROM intakes WHERE video_id = ?", (video_id,))]
            with transaction(conn):
                emit_event(conn, "input_received", "Skipped as a near-duplicate", job_id=job["job_id"], video_id=video_id, data={"decision": "skip"})
            delete_video(state.resolver, video_id)
            if matched and intakes:
                with transaction(conn):
                    marks = ",".join("?" for _ in intakes)
                    conn.execute(f"UPDATE intakes SET state = 'duplicate', video_id = ?, updated_at = ? WHERE intake_id IN ({marks})"
                                 " AND EXISTS (SELECT 1 FROM videos WHERE video_id = ?)", (matched, utc_now_iso(), *intakes, matched))
            return None
        params = json.loads(job["params"] or "{}")
        params["near_duplicate_decision"] = "keep_both"
        with transaction(conn):
            conn.execute("UPDATE jobs SET status = 'queued', params = ? WHERE job_id = ?", (json.dumps(params), job["job_id"]))
            emit_event(conn, "input_received", "Keeping both videos", job_id=job["job_id"], video_id=video_id, data={"decision": "keep_both"})
        return library.video_summary(conn, _video_row(conn, video_id))


@router.post("/videos/{video_id}/near-duplicate")
async def post_near_duplicate(request: Request, video_id: str) -> Response:
    from fastapi.responses import JSONResponse

    body = await validated(request, "NearDuplicateDecision")
    result = await run_in_threadpool(decide_near_duplicate, get_state(request), video_id, body["decision"])
    return Response(status_code=204) if result is None else JSONResponse(result)


# Jobs -----------------------------------------------------------------------------------------------------

def list_jobs(state: ApiState, *, status: str | None, video_id: str | None, limit: int, cursor: str | None) -> dict[str, Any]:
    where: list[str] = []
    params: list[Any] = []
    if status:
        where.append("status = ?")
        params.append(status)
    if video_id:
        where.append("video_id = ?")
        params.append(video_id)
    after = decode_cursor(cursor)
    if after:
        where.append("(created_at < ? OR (created_at = ? AND job_id < ?))")
        params += [after[0], after[0], after[1]]
    sql = "SELECT * FROM jobs" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY created_at DESC, job_id DESC LIMIT ?"
    with state.db() as conn:
        rows = conn.execute(sql, (*params, limit + 1)).fetchall()
        page = rows[:limit]
        items = [library.job_dict(conn, row) for row in page]
    return {"items": items, "next_cursor": encode_cursor(page[-1]["created_at"], page[-1]["job_id"]) if len(rows) > limit else None}


@router.get("/jobs")
async def get_jobs(request: Request, status: JobStatus | None = None, video_id: str | None = None, limit: int = Limit, cursor: str | None = None) -> dict[str, Any]:
    if video_id is not None and not is_uuid(video_id):
        raise ApiError("E_VALIDATION", "video_id must be a UUID", details={"errors": [{"loc": ["query", "video_id"], "msg": "not a UUID"}]})
    return await run_in_threadpool(list_jobs, get_state(request), status=status, video_id=video_id, limit=limit, cursor=cursor)


@router.get("/jobs/{job_id}")
async def get_job(request: Request, job_id: str) -> dict[str, Any]:
    state = get_state(request)

    def read() -> dict[str, Any]:
        with state.db() as conn:
            return library.job_detail(conn, _job_row(conn, job_id))

    return await run_in_threadpool(read)


@router.post("/jobs/{job_id}/cancel", status_code=202)
async def post_cancel_job(request: Request, job_id: str) -> dict[str, Any]:
    state = get_state(request)

    def write() -> dict[str, Any]:
        with state.db() as conn:
            _job_row(conn, job_id)
            with transaction(conn):
                row = job_states.cancel_job(conn, job_id)
            return library.job_dict(conn, row)

    return await run_in_threadpool(write)


# GPU ------------------------------------------------------------------------------------------------------

def gpu_status(state: ApiState) -> dict[str, Any]:
    sample = state.gpu_sampler().sample()
    info = read_gpu_info()
    if sample is None and info is None:
        raise ApiError("E_SERVICE_UNAVAILABLE", "No NVIDIA GPU could be read", details={"service": "gpu"})
    lease = GpuLease(state.resolver.db_path, kind="api", holder_id="api-status").state()
    return {
        "name": info.name if info else "NVIDIA GPU",
        "vram_total_mb": sample.vram_total_mb if sample else (info.memory_total_mb if info else 0),
        "vram_used_mb": sample.vram_used_mb if sample else 0,
        "temperature_c": sample.temperature_c if sample else None,
        "throttled": bool(sample and sample.throttled),
        "throttle_reasons": list(sample.throttle_reasons) if sample else [],
        "lease": {"holder_kind": lease.holder_kind, "purpose": lease.purpose, "since": lease.acquired_at, "waiting": lease.waiting},
    }


@router.get("/system/gpu")
async def get_gpu(request: Request) -> dict[str, Any]:
    return await run_in_threadpool(gpu_status, get_state(request))


_ = utc_now_iso  # imported for callers that patch timestamps in tests
