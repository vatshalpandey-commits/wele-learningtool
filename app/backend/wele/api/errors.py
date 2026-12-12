"""Errors: every error body is the ``Error`` envelope ``{"error": {"code", "message", "details"}}``
(REST_API "Conventions" and "API error codes"). Pipeline errors such as ``E_PROBE_FAILED`` are never
HTTP errors; they appear inside job, video and question ``error`` fields."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from wele.errors import WeleError

log = logging.getLogger("wele.api")

# API error codes and their HTTP status (REST_API "API error codes").
HTTP_STATUS: dict[str, int] = {
    "E_VALIDATION": 422,
    "E_NOT_FOUND": 404,
    "E_UNAUTHORIZED": 401,  # no session token (ADR-0017)
    "E_FORBIDDEN": 403,  # a refused Host or Origin header (ADR-0013)
    "E_CONFLICT": 409,
    "E_NOT_READY": 409,
    "E_OFFSET_MISMATCH": 409,
    "E_UPLOAD_INCOMPLETE": 409,
    "E_UNSUPPORTED_FILE": 415,
    "E_PAYLOAD_TOO_LARGE": 413,
    "E_RANGE_NOT_SATISFIABLE": 416,
    "E_NO_SPEECH": 422,
    "E_DISK_FULL": 507,
    "E_SERVICE_UNAVAILABLE": 503,
    "E_INTERNAL": 500,
}
_CODE_FOR_STATUS: dict[int, str] = {
    401: "E_UNAUTHORIZED",
    404: "E_NOT_FOUND",
    409: "E_CONFLICT",
    413: "E_PAYLOAD_TOO_LARGE",
    415: "E_UNSUPPORTED_FILE",
    416: "E_RANGE_NOT_SATISFIABLE",
    422: "E_VALIDATION",
    503: "E_SERVICE_UNAVAILABLE",
    507: "E_DISK_FULL",
}


class ApiError(WeleError):
    """Raise this from a route to answer with an ``Error`` envelope."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
        status_code: int | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(code, message, details=details)
        if status_code is None:
            status_code = HTTP_STATUS[code]
        self.status_code, self.headers = status_code, dict(headers or {})


def error_body(code: str, message: str, details: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "details": dict(details or {})}}


def error_response(
    code: str,
    message: str,
    details: Mapping[str, Any] | None = None,
    *,
    status_code: int | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        error_body(code, message, details),
        status_code=HTTP_STATUS[code] if status_code is None else status_code,
        headers=dict(headers or {}),
    )


def validation_details(errors: list[dict[str, Any]] | list[Any]) -> dict[str, Any]:
    """``{"errors": [{"loc": [...], "msg": "..."}]}``: only text and positions, never the offending input."""
    return {"errors": [{"loc": [str(p) for p in e["loc"]], "msg": e["msg"]} for e in errors]}


async def _on_api_error(_: Request, exc: ApiError) -> JSONResponse:
    return error_response(exc.code, exc.message, exc.details, status_code=exc.status_code, headers=exc.headers)


async def _on_wele_error(_: Request, exc: WeleError) -> JSONResponse:
    return error_response(exc.code, exc.message, exc.details)


async def _on_request_validation(_: Request, exc: RequestValidationError) -> JSONResponse:
    errors = list(exc.errors())  # validation_details() keeps only the position and the message
    first = errors[0] if errors else {"loc": [], "msg": "invalid request"}
    where = ".".join(str(p) for p in first["loc"] if p != "body") or "request"
    return error_response("E_VALIDATION", f"{where}: {first['msg']}", validation_details(errors))


async def _on_http_exception(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    status = exc.status_code
    code = _CODE_FOR_STATUS.get(status) or ("E_INTERNAL" if status >= 500 else "E_VALIDATION")
    message = {404: "Not found", 405: "Method not allowed"}.get(status) or str(exc.detail) or "Request failed"
    headers = dict(exc.headers or {})
    return error_response(code, message, status_code=status, headers=headers)


async def _on_unexpected(request: Request, exc: Exception) -> JSONResponse:
    log.exception("Unhandled error in %s %s", request.method, request.url.path)
    return error_response("E_INTERNAL", "Unexpected error; see the API log (logs/api.log)")


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(WeleError, _on_wele_error)  # type: ignore[arg-type]
    app.add_exception_handler(ApiError, _on_api_error)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, _on_request_validation)  # type: ignore[arg-type]
    app.add_exception_handler(StarletteHTTPException, _on_http_exception)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, _on_unexpected)
