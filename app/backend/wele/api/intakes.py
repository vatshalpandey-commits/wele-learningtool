"""Intake routes (REST_API "Intakes"): chunked uploads, YouTube links, completion, abort."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from wele import library
from wele.api.body import validated
from wele.api.errors import ApiError
from wele.api.security import JsonRoute, media_type
from wele.api.state import ApiState, get_state
from wele.ids import is_uuid
from wele.storage.intakes import CHUNK_SIZE, Completion, IntakeService

json_router = APIRouter(prefix="/api/v1", route_class=JsonRoute, tags=["intakes"])
upload_router = APIRouter(prefix="/api/v1", tags=["intakes"])  # raw bytes, not JSON

IntakeState = Literal["receiving", "downloading", "verifying", "registered", "duplicate", "aborted", "expired", "failed"]


def _service(request: Request) -> IntakeService:
    service = get_state(request).intakes
    assert service is not None
    return service


def _intake_id(value: str) -> str:
    if not is_uuid(value):
        raise ApiError("E_NOT_FOUND", f"No intake {value}")
    return value


def completion_body(state: ApiState, done: Completion) -> dict[str, Any]:
    duplicate_of = None
    video_id = done.registered.video_id if done.registered else None
    if done.registered and done.registered.duplicate_of:
        with state.db() as conn:
            row = conn.execute("SELECT * FROM videos WHERE video_id = ?", (done.registered.duplicate_of,)).fetchone()
            duplicate_of = library.video_summary(conn, row) if row else None
    return {"intake_id": done.intake_id, "state": done.state, "video_id": video_id, "job_id": done.job_id, "duplicate_of": duplicate_of}


@json_router.post("/intakes", status_code=201)
async def create_intake(request: Request) -> dict[str, Any]:
    body = await validated(request, "IntakeCreate")
    return await run_in_threadpool(_service(request).create, source_type=body["source_type"], filename=body["filename"],
                                   size_bytes=body["size_bytes"], mime_type=body.get("mime_type"))


@json_router.post("/intakes/youtube")
async def add_youtube(request: Request) -> Response:
    body = await validated(request, "YoutubeIntakeCreate")
    kind, result = await run_in_threadpool(_service(request).create_youtube, body["url"])
    if kind == "duplicate":
        return JSONResponse(await run_in_threadpool(completion_body, get_state(request), result), status_code=200)  # type: ignore[arg-type]
    return JSONResponse(result, status_code=202)


@json_router.get("/intakes")
def list_intakes(request: Request, state: IntakeState | None = None, limit: int = Query(50, ge=1, le=100), cursor: str | None = None) -> dict[str, Any]:
    return _service(request).list(state=state, limit=limit, cursor=cursor)


@json_router.get("/intakes/{intake_id}")
def get_intake(request: Request, intake_id: str) -> dict[str, Any]:
    return _service(request).get(_intake_id(intake_id))


@json_router.post("/intakes/{intake_id}/complete")
def complete_intake(request: Request, intake_id: str) -> dict[str, Any]:
    return completion_body(get_state(request), _service(request).complete(_intake_id(intake_id)))


@json_router.delete("/intakes/{intake_id}", status_code=204)
def abort_intake(request: Request, intake_id: str) -> Response:
    _service(request).abort(_intake_id(intake_id))
    return Response(status_code=204)


@upload_router.put("/intakes/{intake_id}/chunks")
async def put_chunk(request: Request, intake_id: str, offset: int = Query(ge=0)) -> dict[str, int]:
    """Append one chunk (``application/octet-stream``, at most 16 MiB) at ``offset``."""
    _intake_id(intake_id)
    got = media_type(request.headers.get("content-type", ""))
    if got != "application/octet-stream":
        raise ApiError("E_UNSUPPORTED_FILE", "Chunks are sent as application/octet-stream",
                       details={"expected": "application/octet-stream", "got": got or None})
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > CHUNK_SIZE:
        raise ApiError("E_PAYLOAD_TOO_LARGE", "The chunk is larger than chunk_size_bytes", details={"chunk_size_bytes": CHUNK_SIZE})
    data = bytearray()
    async for part in request.stream():
        data += part
        if len(data) > CHUNK_SIZE:
            raise ApiError("E_PAYLOAD_TOO_LARGE", "The chunk is larger than chunk_size_bytes", details={"chunk_size_bytes": CHUNK_SIZE})
    received = await run_in_threadpool(_service(request).append_chunk, intake_id, offset, bytes(data))
    return {"bytes_received": received}
