"""``GET /api/v1/events``: the server-sent events stream (SSE_EVENTS.md).

Streams wait on the one event poller of the process (:mod:`wele.api.broadcaster`, ADR-0024) instead of each
polling SQLite.

Every event is a row of ``job_events``. A client that reconnects sends ``Last-Event-ID`` (or ``?last_event_id=``) and
first gets the stored events after that ID, then the live ones. A client that connects without an ID gets live events
only. A comment line goes out every 15 s so proxies and the browser keep the connection open; ``retry: 3000`` tells
``EventSource`` to reconnect after 3 s.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any, get_args

from fastapi import APIRouter, Query, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from wele.api.errors import ApiError
from wele.api.state import ApiState, get_state
from wele.contracts._generated import api_schema
from wele.ids import is_uuid

router = APIRouter(prefix="/api/v1", tags=["events"])

EVENT_TYPES = frozenset(get_args(api_schema.SseEventType.__value__))
BATCH = 200


def _where(filters: dict[str, str | None], types: list[str] | None, after: int) -> tuple[str, list[Any]]:
    clauses: list[str] = ["event_id > ?"]
    params: list[Any] = [after]
    for column, value in filters.items():
        if value is not None:
            clauses.append(f"{column} = ?")
            params.append(value)
    if types:
        clauses.append(f"event_type IN ({','.join('?' for _ in types)})")
        params += types
    return " AND ".join(clauses), params


def event_body(row: Any) -> dict[str, Any]:
    """A ``job_events`` row as an ``SseEvent``."""
    return {
        "id": row["event_id"], "type": row["event_type"], "created_at": row["created_at"], "video_id": row["video_id"],
        "job_id": row["job_id"], "intake_id": row["intake_id"], "turn_id": row["turn_id"], "data": json.loads(row["data"] or "{}"),
    }


def format_event(row: Any) -> str:
    body = event_body(row)
    return f"id: {body['id']}\nevent: {body['type']}\ndata: {json.dumps(body, ensure_ascii=False)}\n\n"


def _fetch(state: ApiState, where: str, params: list[Any]) -> list[Any]:
    with state.db() as conn:
        return conn.execute(f"SELECT * FROM job_events WHERE {where} ORDER BY event_id LIMIT {BATCH}", params).fetchall()


def _latest(state: ApiState) -> int:
    with state.db() as conn:
        return int(conn.execute("SELECT COALESCE(MAX(event_id), 0) FROM job_events").fetchone()[0])


async def stream(request: Request, state: ApiState, filters: dict[str, str | None], types: list[str] | None, after: int | None) -> AsyncIterator[str]:
    # The starting point is fixed before anything is sent, so no event can fall between "connected" and "listening".
    cursor = after if after is not None else await run_in_threadpool(_latest, state)
    broadcaster = state.event_broadcaster()
    yield "retry: 3000\n\n"
    last_write = time.monotonic()
    pending = after is not None  # a replay reads the stored events once, before waiting
    while True:
        if pending or broadcaster.latest > cursor:
            seen = broadcaster.latest  # every event up to here is committed, so the query below sees it
            where, params = _where(filters, types, cursor)
            rows = await run_in_threadpool(_fetch, state, where, params)
            for row in rows:
                yield format_event(row)
                cursor = row["event_id"]
            if rows:
                last_write = time.monotonic()
            if len(rows) == BATCH:
                continue
            cursor = max(cursor, seen)  # events after the cursor that the filters leave out are not read again
            pending = False
        elif time.monotonic() - last_write >= state.sse_heartbeat_s:
            yield ": heartbeat\n\n"
            last_write = time.monotonic()
        if await request.is_disconnected():
            return
        quiet = state.sse_heartbeat_s - (time.monotonic() - last_write)
        await broadcaster.wait(cursor, timeout=max(0.05, min(1.0, quiet)))  # wakes on a new event; checks the client each second


@router.get("/events")
async def events(
    request: Request,
    video_id: str | None = None,
    job_id: str | None = None,
    intake_id: str | None = None,
    turn_id: str | None = None,
    types: str | None = None,
    last_event_id: int | None = Query(default=None, ge=0),
) -> StreamingResponse:
    filters = {"video_id": video_id, "job_id": job_id, "intake_id": intake_id, "turn_id": turn_id}
    for name, value in filters.items():
        if value is not None and not is_uuid(value):
            raise ApiError("E_VALIDATION", f"{name} must be a UUID", details={"errors": [{"loc": ["query", name], "msg": "not a UUID"}]})
    wanted = [t for t in (types or "").split(",") if t] or None
    unknown = [t for t in wanted or [] if t not in EVENT_TYPES]
    if unknown:
        raise ApiError("E_VALIDATION", f"Unknown event type: {unknown[0]}", details={"errors": [{"loc": ["query", "types"], "msg": f"unknown type {unknown[0]}"}]})
    after = last_event_id
    header = request.headers.get("last-event-id")
    if after is None and header and header.strip().isdigit():
        after = int(header.strip())
    return StreamingResponse(
        stream(request, get_state(request), filters, wanted, after), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
