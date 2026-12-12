"""Questions and answers, and chapters (REST_API "Questions and answers", "Transcript, frames and chapters").

* ``POST /qa/turns`` stores the turn as ``queued``, queues it for the answering thread and returns 202 ``QaTurn``.
  Progress, streamed sentences and the result arrive as SSE ``qa_*`` events carrying the ``turn_id``.
* ``GET /qa/turns`` (newest first), ``GET /qa/turns/{turn_id}``, ``DELETE /qa/turns/{turn_id}``.
* ``GET /videos/{video_id}/chapters?lang=`` returns the chapters (I15), translated on the CPU the first time for
  ``hi``/``ta``/``ml`` and cached. No chapters yet: 409 with ``details.chapters_status`` (``pending`` or ``failed``).
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from wele.api.body import validated
from wele.api.errors import ApiError
from wele.api.security import JsonRoute
from wele.api.state import ApiState, get_state
from wele.ids import is_uuid
from wele.qa.chapters import api_chapters, chapters_in, chapters_status
from wele.qa.service import QueueFull, create_turn, turn_dict
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import transaction
from wele.storage.intakes import decode_cursor, encode_cursor

router = APIRouter(prefix="/api/v1", route_class=JsonRoute)

Lang = Literal["en", "hi", "ta", "ml"]
Limit = Query(default=50, ge=1, le=100)


def _ready_video(state: ApiState, video_id: str) -> dict[str, Any]:
    with state.db() as conn:
        row = conn.execute("SELECT video_id, status FROM videos WHERE video_id = ?", (video_id,)).fetchone() if is_uuid(video_id) else None
    if row is None:
        raise ApiError("E_NOT_FOUND", f"No video {video_id}")
    if row["status"] != "ready":
        raise ApiError("E_NOT_READY", f"The video is {row['status']}; questions can be asked once it is ready",
                       details={"status": row["status"]})
    return dict(row)


def ask(state: ApiState, body: dict[str, Any]) -> dict[str, Any]:
    if body["scope"] == "video":
        _ready_video(state, body["video_id"])
    service = state.qa_service()
    with state.db() as conn:
        with transaction(conn):
            turn_id = create_turn(conn, body)
        row = conn.execute("SELECT * FROM qa_turns WHERE turn_id = ?", (turn_id,)).fetchone()
        turn = turn_dict(conn, row)
    try:
        service.submit(turn_id)
    except QueueFull as error:
        with state.db() as conn, transaction(conn):
            conn.execute("DELETE FROM qa_turns WHERE turn_id = ?", (turn_id,))
        raise ApiError("E_SERVICE_UNAVAILABLE", str(error), details={"service": "qa"}) from None
    return turn


@router.post("/qa/turns", status_code=202, tags=["qa"])
async def post_turn(request: Request) -> JSONResponse:
    """Ask a question. The answer arrives through SSE (``qa_progress``, ``qa_partial``, ``qa_completed``)."""
    body = await validated(request, "QaTurnCreate")
    turn = await run_in_threadpool(ask, get_state(request), body)
    return JSONResponse(turn, status_code=202)


def _turn(state: ApiState, turn_id: str) -> dict[str, Any]:
    with state.db() as conn:
        row = conn.execute("SELECT * FROM qa_turns WHERE turn_id = ?", (turn_id,)).fetchone() if is_uuid(turn_id) else None
        if row is None:
            raise ApiError("E_NOT_FOUND", f"No question {turn_id}")
        return turn_dict(conn, row)


@router.get("/qa/turns/{turn_id}", tags=["qa"])
async def get_turn(request: Request, turn_id: str) -> dict[str, Any]:
    return await run_in_threadpool(_turn, get_state(request), turn_id)


def list_turns(state: ApiState, *, video_id: str | None, scope: str | None, limit: int, cursor: str | None) -> dict[str, Any]:
    where, args = [], []
    if video_id:
        where.append("video_id = ?")
        args.append(video_id)
    if scope:
        where.append("scope = ?")
        args.append(scope)
    after = decode_cursor(cursor)
    if after:
        where.append("(created_at < ? OR (created_at = ? AND turn_id < ?))")
        args += [after[0], after[0], after[1]]
    sql = "SELECT * FROM qa_turns" + (" WHERE " + " AND ".join(where) if where else "") + \
        " ORDER BY created_at DESC, turn_id DESC LIMIT ?"
    with state.db() as conn:
        rows = conn.execute(sql, (*args, limit + 1)).fetchall()
        page = rows[:limit]
        items = [turn_dict(conn, r) for r in page]
    next_cursor = encode_cursor(page[-1]["created_at"], page[-1]["turn_id"]) if len(rows) > limit else None
    return {"items": items, "next_cursor": next_cursor}


@router.get("/qa/turns", tags=["qa"])
async def get_turns(request: Request, video_id: str | None = None, scope: Literal["video", "library"] | None = None,
                    limit: int = Limit, cursor: str | None = None) -> dict[str, Any]:
    """Question history, newest first."""
    return await run_in_threadpool(list_turns, get_state(request), video_id=video_id, scope=scope, limit=limit, cursor=cursor)


def delete_turn(state: ApiState, turn_id: str) -> None:
    with state.db() as conn, transaction(conn):
        found = conn.execute("DELETE FROM qa_turns WHERE turn_id = ?", (turn_id,)).rowcount if is_uuid(turn_id) else 0
    if not found:
        raise ApiError("E_NOT_FOUND", f"No question {turn_id}")


@router.delete("/qa/turns/{turn_id}", status_code=204, tags=["qa"])
async def remove_turn(request: Request, turn_id: str) -> Response:
    await run_in_threadpool(delete_turn, get_state(request), turn_id)
    return Response(status_code=204)


def cancel_turn(state: ApiState, turn_id: str) -> dict[str, Any]:
    """Stop a queued or streaming answer (ADR-0020)."""
    outcome = state.qa_service().cancel(turn_id) if is_uuid(turn_id) else "missing"
    if outcome == "missing":
        raise ApiError("E_NOT_FOUND", f"No question {turn_id}")
    if outcome == "finished":
        raise ApiError("E_CONFLICT", "This answer has already finished")
    return _turn(state, turn_id)


@router.post("/qa/turns/{turn_id}/cancel", status_code=202, tags=["qa"])
async def post_cancel(request: Request, turn_id: str) -> JSONResponse:
    """Stop a queued or streaming answer. The turn ends ``failed`` with ``E_CANCELLED``."""
    turn = await run_in_threadpool(cancel_turn, get_state(request), turn_id)
    return JSONResponse(turn, status_code=202)


# Chapters (I15) ----------------------------------------------------------------------------------------------

def read_chapters(state: ApiState, video_id: str, lang: str) -> dict[str, Any]:
    _ready_video(state, video_id)
    store = ArtifactStore(state.resolver)
    translate = state.qa_service().backends.translate if lang != "en" else (lambda s, a, b: list(s))
    data = chapters_in(store, video_id, lang, translate)
    if data is None:
        status = chapters_status(state.resolver.db_path, video_id)
        raise ApiError("E_NOT_READY", "The chapters are not ready yet" if status == "pending" else "Chapters could not be made",
                       details={"chapters_status": status})
    return api_chapters(video_id, data)


@router.get("/videos/{video_id}/chapters", tags=["transcript"])
async def get_chapters(request: Request, video_id: str, lang: Lang = "en") -> dict[str, Any]:
    return await run_in_threadpool(read_chapters, get_state(request), video_id, lang)
