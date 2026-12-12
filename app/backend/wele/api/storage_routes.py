"""Storage (I12) and bundle (I11) routes (REST_API "Storage (I12) and bundles (I11)"), plus ``GET /media/bundles/{bundle_id}``."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request, Response
from starlette.concurrency import run_in_threadpool

from wele import library
from wele.api.body import validated
from wele.api.errors import ApiError
from wele.api.media import serve_file
from wele.api.security import JsonRoute
from wele.api.settings_validation import register_setting_validator
from wele.api.state import ApiState, get_state
from wele.errors import WeleError
from wele.ids import is_uuid
from wele.storage import app_settings, bundles, reclaim, usage
from wele.storage.db import transaction
from wele.storage.paths import PathError, PathResolver
from wele.timeutil import utc_now_iso

router = APIRouter(prefix="/api/v1", route_class=JsonRoute, tags=["storage"])
media_router = APIRouter(tags=["media"])


def validate_archive_root(value: Any, state: ApiState) -> None:
    """The archive folder must exist, be writable, and not be inside (or contain) the data root."""
    if value is None:
        return
    folder = Path(str(value))
    if not folder.is_absolute():
        raise ValueError("Give the full path of a folder, such as E:\\WeLe-archive")
    if not folder.is_dir():
        raise ValueError("That folder does not exist or is not connected")
    probe = folder / f".wele-write-test-{uuid.uuid4().hex[:8]}"
    try:
        probe.write_bytes(b"x")
        probe.unlink()
    except OSError:
        raise ValueError("That folder is not writable") from None
    try:
        PathResolver(state.resolver.data_root, folder)
    except PathError as error:
        raise ValueError(str(error)) from None


def register_validators() -> None:
    """Called by ``create_app`` (the registry can be cleared in between by tests)."""
    register_setting_validator("archive_root", validate_archive_root)


def _job(state: ApiState, job_id: str) -> dict[str, Any]:
    from wele import jobs

    with state.db() as conn:
        return library.job_dict(conn, jobs.get_job(conn, job_id))


# Storage --------------------------------------------------------------------------------------------------------

@router.get("/storage")
async def get_storage(request: Request) -> dict[str, Any]:
    def work(state: ApiState) -> dict[str, Any]:
        with state.db() as conn:
            return usage.summary(conn, state.resolver)

    return await run_in_threadpool(work, get_state(request))


@router.get("/storage/reclaim-suggestions")
async def get_suggestions(request: Request) -> list[dict[str, Any]]:
    def work(state: ApiState) -> list[dict[str, Any]]:
        with state.db() as conn:
            return reclaim.suggestions(conn, state.resolver)

    return await run_in_threadpool(work, get_state(request))


def start_reclaim(state: ApiState, body: dict[str, Any]) -> dict[str, Any]:
    with state.db() as conn:
        if body["action"] == "archive_originals" and not app_settings.get_value(conn, "archive_root"):
            raise ApiError("E_CONFLICT", "No archive folder is set. Choose one in Storage first.")
        job_id = str(uuid.uuid4())
        with transaction(conn):
            conn.execute("INSERT INTO jobs (job_id, job_type, status, params, created_at) VALUES (?, 'storage_reclaim', 'queued', ?, ?)",
                         (job_id, json.dumps({"action": body["action"], "video_ids": body.get("video_ids") or []}), utc_now_iso()))
    return _job(state, job_id)


@router.post("/storage/reclaim", status_code=202)
async def post_reclaim(request: Request) -> dict[str, Any]:
    body = await validated(request, "ReclaimRequest")
    return await run_in_threadpool(start_reclaim, get_state(request), body)


# Bundles --------------------------------------------------------------------------------------------------------

def start_export(state: ApiState, body: dict[str, Any]) -> dict[str, Any]:
    with state.db() as conn:
        for video_id in body["video_ids"]:
            row = conn.execute("SELECT status, title FROM videos WHERE video_id = ?", (video_id,)).fetchone()
            if row is None:
                raise ApiError("E_NOT_FOUND", f"No video {video_id}")
            if row["status"] != "ready":
                raise ApiError("E_CONFLICT", f"{row['title']!r} is not Ready yet", details={"video_id": video_id, "status": row["status"]})
        bundle_id, job_id = bundles.new_bundle_id(), str(uuid.uuid4())
        with transaction(conn):
            conn.execute("INSERT INTO jobs (job_id, job_type, status, params, created_at) VALUES (?, 'bundle_export', 'queued', ?, ?)",
                         (job_id, json.dumps({"bundle_id": bundle_id, "video_ids": body["video_ids"],
                                              "include_originals": body["include_originals"],
                                              "include_notes": bool(body.get("include_notes", False))}), utc_now_iso()))
        return bundles.export_row(conn, state.resolver, conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone())


@router.post("/bundles/exports", status_code=202)
async def post_export(request: Request) -> dict[str, Any]:
    body = await validated(request, "BundleExportCreate")
    return await run_in_threadpool(start_export, get_state(request), body)


@router.get("/bundles/exports")
async def get_exports(request: Request) -> list[dict[str, Any]]:
    def work(state: ApiState) -> list[dict[str, Any]]:
        with state.db() as conn:
            return bundles.list_exports(conn, state.resolver)

    return await run_in_threadpool(work, get_state(request))


@router.delete("/bundles/exports/{bundle_id}", status_code=204)
async def delete_export(request: Request, bundle_id: str) -> Response:
    def work(state: ApiState) -> bool:
        with state.db() as conn:
            try:
                return bundles.delete_export(conn, state.resolver, bundle_id)
            except WeleError as error:
                raise ApiError(error.code, error.message) from None

    if not await run_in_threadpool(work, get_state(request)):
        raise ApiError("E_NOT_FOUND", f"No export {bundle_id}")
    return Response(status_code=204)


@media_router.api_route("/media/bundles/{bundle_id}", methods=["GET", "HEAD"], include_in_schema=False)
def download(request: Request, bundle_id: str) -> Response:
    state = get_state(request)
    if not is_uuid(bundle_id):
        raise ApiError("E_NOT_FOUND", f"No bundle {bundle_id}")
    with state.db() as conn:
        exports = {e["bundle_id"]: e for e in bundles.list_exports(conn, state.resolver)}
    export = exports.get(bundle_id)
    if export is None or export["status"] != "ready":
        raise ApiError("E_NOT_FOUND", "This bundle is not available (it may have expired)")
    path = state.resolver.physical(bundles.logical_bundle(bundle_id))
    response = serve_file(request, path, "application/zip")
    response.headers["Content-Disposition"] = f'attachment; filename="wele-{bundle_id[:8]}.welepack"'
    return response

