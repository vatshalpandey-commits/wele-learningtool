"""Reading and validating JSON request bodies against api.schema.json."""

from __future__ import annotations

import json
from typing import Any

from fastapi import Request

from wele.api.errors import ApiError, validation_details
from wele.contracts.validate import violations

MAX_JSON_BYTES = 1024 * 1024  # the largest real body (200 video IDs for an export) is a few kilobytes


async def read_limited(request: Request, limit: int = MAX_JSON_BYTES) -> bytes:
    """The request body, refused with 413 as soon as it passes ``limit`` (a missing or false Content-Length included)."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise ApiError("E_PAYLOAD_TOO_LARGE", f"The request body must be at most {limit} bytes", details={"max_bytes": limit})
    raw = bytearray()
    async for part in request.stream():
        raw += part
        if len(raw) > limit:
            raise ApiError("E_PAYLOAD_TOO_LARGE", f"The request body must be at most {limit} bytes", details={"max_bytes": limit})
    return bytes(raw)


async def read_json(request: Request) -> Any:
    raw = await read_limited(request)
    if not raw.strip():
        raise ApiError("E_VALIDATION", "A JSON body is required")
    try:
        return json.loads(raw)
    except ValueError:
        raise ApiError("E_VALIDATION", "The request body is not valid JSON") from None


def check(definition: str, body: Any) -> Any:
    """Validate ``body`` against ``#/$defs/<definition>`` of api.schema.json; E_VALIDATION lists every problem."""
    found = [v.as_dict() for v in violations("api.schema.json", definition, body)]
    if found:
        first = found[0]
        where = ".".join(first["loc"]) or "body"
        raise ApiError("E_VALIDATION", f"{where}: {first['msg']}", details=validation_details(found))
    return body


async def validated(request: Request, definition: str) -> Any:
    return check(definition, await read_json(request))
