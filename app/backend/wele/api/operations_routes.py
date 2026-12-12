"""Operations routes (REST_API "Operations (I21–I23)"): setup status and model download, backups, diagnostics,
plus ``GET /media/diagnostics/{diagnostics_id}`` and the ``backup_folder`` setting check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request, Response
from starlette.concurrency import run_in_threadpool

from wele import library
from wele.api.body import read_limited
from wele.api.errors import ApiError
from wele.api.media import serve_file
from wele.api.security import JsonRoute
from wele.api.settings_validation import register_setting_validator
from wele.api.state import ApiState, get_state
from wele.errors import WeleError
from wele.ids import is_uuid
from wele.operations import backup as backup_engine
from wele.operations import backup_jobs, diagnostics
from wele.storage.db import transaction

router = APIRouter(prefix="/api/v1", route_class=JsonRoute, tags=["operations"])
media_router = APIRouter(tags=["media"])

TOKEN_MAX = 200


# Settings check ---------------------------------------------------------------------------------------------------

def validate_backup_folder(value: Any, state: ApiState) -> None:
    """The backup folder must exist, be writable and sit outside the data root (OneDrive is allowed, with a warning
    on the Settings screen and on every run)."""
    if value is None:
        return
    try:
        backup_engine.check_target(str(value), state.resolver)
    except backup_engine.BackupTargetUnavailable as error:
        raise ValueError(error.message) from None


def register_validators() -> None:
    register_setting_validator("backup_folder", validate_backup_folder)


def _job(state: ApiState, job_id: str) -> dict[str, Any]:
    from wele import jobs

    with state.db() as conn:
        return library.job_dict(conn, jobs.get_job(conn, job_id))


# Setup (I21) ------------------------------------------------------------------------------------------------------

@router.get("/setup/status")
async def setup_status(request: Request) -> dict[str, Any]:
    """``SetupStatus``: the doctor checks, every model with its size, and ``setup_complete``."""
    state = get_state(request)
    return await run_in_threadpool(state.setup_status().get)


def _read_token(raw: bytes) -> str | None:
    """``ModelSetupRequest``, checked by hand so that no error message can ever contain the token."""
    if not raw.strip():
        return None
    try:
        body = json.loads(raw)
    except ValueError:
        raise ApiError("E_VALIDATION", "The request body is not valid JSON") from None
    if not isinstance(body, dict):
        raise ApiError("E_VALIDATION", "body: must be an object", details={"errors": [{"loc": [], "msg": "must be an object"}]})
    unknown = sorted(set(body) - {"hf_token"})
    if unknown:
        msg = "unknown field(s): " + ", ".join(k[:40] for k in unknown)
        raise ApiError("E_VALIDATION", f"body: {msg}", details={"errors": [{"loc": [], "msg": msg}]})
    token = body.get("hf_token")
    if token is not None and not isinstance(token, str):
        raise ApiError("E_VALIDATION", "hf_token: must be a string or null", details={"errors": [{"loc": ["hf_token"], "msg": "must be a string or null"}]})
    if token is not None and len(token) > TOKEN_MAX:
        raise ApiError("E_VALIDATION", f"hf_token: longer than {TOKEN_MAX} characters",
                       details={"errors": [{"loc": ["hf_token"], "msg": f"longer than {TOKEN_MAX} characters"}]})
    return token or None


@router.post("/setup/models", status_code=202)
async def setup_models(request: Request) -> dict[str, Any]:
    """Start a ``model_setup`` job. The token is used for this job only; it is never stored, logged or echoed."""
    state = get_state(request)
    token = _read_token(await read_limited(request, 4096))

    def work() -> dict[str, Any]:
        try:
            job_id = state.setup_jobs().start(token)
        except WeleError as error:
            raise ApiError(error.code, error.message) from None
        return _job(state, job_id)

    return await run_in_threadpool(work)


# Backups (I22) ----------------------------------------------------------------------------------------------------

@router.get("/backups")
async def get_backups(request: Request) -> list[dict[str, Any]]:
    def work(state: ApiState) -> list[dict[str, Any]]:
        with state.db() as conn:
            return backup_jobs.list_runs(conn)

    return await run_in_threadpool(work, get_state(request))


@router.post("/backups", status_code=202)
async def post_backup(request: Request) -> dict[str, Any]:
    """Run a backup now: queue a ``backup`` job for the worker. 409 when no folder is set or a backup is active."""

    def work(state: ApiState) -> dict[str, Any]:
        with state.db() as conn:
            try:
                with transaction(conn):
                    job_id = backup_jobs.queue_backup(conn, reason="manual")
            except WeleError as error:
                raise ApiError(error.code, error.message) from None
        return _job(state, job_id)

    return await run_in_threadpool(work, get_state(request))


# Diagnostics (I23) ------------------------------------------------------------------------------------------------

@router.post("/diagnostics", status_code=201)
async def post_diagnostics(request: Request) -> dict[str, Any]:
    """Build a diagnostics bundle (``DiagnosticsResult``)."""
    state = get_state(request)

    def work() -> dict[str, Any]:
        result = diagnostics.build_bundle(state.settings, state.resolver, guard=state.guard)
        return result.as_api()

    return await run_in_threadpool(work)


@media_router.api_route("/media/diagnostics/{diagnostics_id}", methods=["GET", "HEAD"], include_in_schema=False)
def download_diagnostics(request: Request, diagnostics_id: str) -> Response:
    state = get_state(request)
    if not is_uuid(diagnostics_id):
        raise ApiError("E_NOT_FOUND", f"No diagnostics bundle {diagnostics_id}")
    path: Path = state.resolver.physical(diagnostics.logical_path(diagnostics_id))
    if not path.is_file() or diagnostics.is_expired(path):
        raise ApiError("E_NOT_FOUND", "This diagnostics bundle is not available (it may have expired)")
    response = serve_file(request, path, "application/zip")
    response.headers["Content-Disposition"] = f'attachment; filename="wele-diagnostics-{diagnostics_id[:8]}.zip"'
    response.headers["Cache-Control"] = "no-store"
    return response
