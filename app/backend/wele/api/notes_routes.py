"""Notes and resume positions (ADR-0025, REST_API "Notes").

* ``GET /notes``: every note of the library (the browser syncs its copy with one call at startup).
* ``GET /videos/{video_id}/notes``, ``POST /videos/{video_id}/notes`` (201 created, 200 when that ``note_id`` exists).
* ``PATCH`` and ``DELETE /videos/{video_id}/notes/{note_id}``.
* ``PUT /videos/{video_id}/resume``: where the learner stopped; 204.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from wele.api.body import validated
from wele.api.errors import ApiError
from wele.api.security import JsonRoute
from wele.api.state import ApiState, get_state
from wele.ids import is_uuid
from wele.storage import notes
from wele.storage.db import transaction

router = APIRouter(prefix="/api/v1", route_class=JsonRoute)


def _video_id(video_id: str) -> str:
    if not is_uuid(video_id):
        raise ApiError("E_NOT_FOUND", f"No video {video_id}")
    return video_id


def _all(state: ApiState, video_id: str | None) -> dict[str, Any]:
    with state.db() as conn:
        return {"items": notes.list_notes(conn, video_id)}


@router.get("/notes", tags=["notes"])
async def get_all_notes(request: Request) -> dict[str, Any]:
    """Every note in the library, ordered by lecture and time."""
    return await run_in_threadpool(_all, get_state(request), None)


@router.get("/videos/{video_id}/notes", tags=["notes"])
async def get_notes(request: Request, video_id: str) -> dict[str, Any]:
    return await run_in_threadpool(_all, get_state(request), _video_id(video_id))


def _create(state: ApiState, video_id: str, body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    with state.db() as conn, transaction(conn):
        return notes.create_note(conn, video_id, body)


@router.post("/videos/{video_id}/notes", status_code=201, tags=["notes"])
async def post_note(request: Request, video_id: str) -> JSONResponse:
    """Add a note. Sending a ``note_id`` that this video already has returns that note with 200 and changes nothing."""
    body = await validated(request, "VideoNoteCreate")
    note, created = await run_in_threadpool(_create, get_state(request), _video_id(video_id), body)
    return JSONResponse(note, status_code=201 if created else 200)


def _update(state: ApiState, video_id: str, note_id: str, body: dict[str, Any]) -> dict[str, Any]:
    with state.db() as conn, transaction(conn):
        return notes.update_note(conn, video_id, note_id, body)


@router.patch("/videos/{video_id}/notes/{note_id}", tags=["notes"])
async def patch_note(request: Request, video_id: str, note_id: str) -> dict[str, Any]:
    body = await validated(request, "VideoNotePatch")
    return await run_in_threadpool(_update, get_state(request), _video_id(video_id), note_id, body)


def _delete(state: ApiState, video_id: str, note_id: str) -> None:
    with state.db() as conn, transaction(conn):
        if not notes.delete_note(conn, video_id, note_id):
            raise ApiError("E_NOT_FOUND", f"No note {note_id}")


@router.delete("/videos/{video_id}/notes/{note_id}", status_code=204, tags=["notes"])
async def remove_note(request: Request, video_id: str, note_id: str) -> Response:
    await run_in_threadpool(_delete, get_state(request), _video_id(video_id), note_id)
    return Response(status_code=204)


def _resume(state: ApiState, video_id: str, resume_s: float) -> None:
    with state.db() as conn, transaction(conn):
        notes.save_resume(conn, video_id, resume_s)


@router.put("/videos/{video_id}/resume", status_code=204, tags=["notes"])
async def put_resume(request: Request, video_id: str) -> Response:
    """Where the learner stopped in this lecture."""
    body = await validated(request, "ResumeUpdate")
    await run_in_threadpool(_resume, get_state(request), _video_id(video_id), float(body["resume_s"]))
    return Response(status_code=204)
