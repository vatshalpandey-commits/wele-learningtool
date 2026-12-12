"""Localhost hardening (REST_API "Conventions", risk R20).

* The server binds to 127.0.0.1 only (``wele-api`` passes the host; it is not configurable).
* :class:`LocalOnlyMiddleware` rejects a request whose ``Host`` is not ``localhost:<port>`` or
  ``127.0.0.1:<port>`` (DNS rebinding) or whose ``Origin`` is not one of those two origins (a page
  on another site calling the API). No ``Origin`` header at all is fine: that is how a same-origin
  ``GET`` or a command-line client arrives.
* :class:`JsonRoute` makes a router require ``Content-Type: application/json`` on any request that
  has a body, so a "simple" cross-site form post cannot reach a JSON endpoint.
* CORS is not enabled, deliberately.
* :class:`SessionMiddleware` answers ``/api`` and ``/media`` only to a caller that holds this installation's token, as
  the ``wele_session`` cookie (a browser) or the ``X-WeLe-Token`` header (the launcher, the CLI, tools). Anything else
  gets ``E_UNAUTHORIZED`` (401). The frontend's own files and ``/auth`` stay open (ADR-0017).
* :class:`SecurityHeadersMiddleware` puts the same headers on every response, errors included: no framing, no content
  sniffing, and no cross-site ``<img>`` or ``<video>`` load of a media file.

A refused Host or Origin is answered with ``E_FORBIDDEN`` (403), with ``details.header`` naming the
header (ADR-0013).
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from http.cookies import CookieError, SimpleCookie
from typing import Any

from fastapi import Request, Response
from fastapi.routing import APIRoute
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from wele import auth
from wele.api.errors import ApiError, error_response

_BODY_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def allowed_hosts(port: int) -> frozenset[str]:
    hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
    if port == 80:  # browsers leave the default port out of the Host header
        hosts |= {"localhost", "127.0.0.1"}
    return frozenset(hosts)


def allowed_origins(port: int) -> frozenset[str]:
    return frozenset(f"http://{host}" for host in allowed_hosts(port))


class LocalOnlyMiddleware:
    """Pure ASGI middleware: cheap, and it answers before any routing or body reading."""

    def __init__(self, app: ASGIApp, *, port: int) -> None:
        self.app = app
        self.hosts = allowed_hosts(port)
        self.origins = allowed_origins(port)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        host = headers.get("host", "").strip().lower()
        if host not in self.hosts:
            response = error_response(
                "E_FORBIDDEN",
                "This API only answers requests addressed to localhost or 127.0.0.1 on its own port",
                {"header": "Host", "got": host[:100], "allowed": sorted(self.hosts)},
            )
            await response(scope, receive, send)
            return
        origin = headers.get("origin")
        if origin is not None and origin.strip().lower() not in self.origins:
            response = error_response(
                "E_FORBIDDEN",
                "Requests from other web sites are not accepted",
                {"header": "Origin", "got": origin[:100], "allowed": sorted(self.origins)},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


PROTECTED_PREFIXES = ("/api/", "/media/")  # everything private; the built frontend and /auth are not under them

SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"content-security-policy",
     b"default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
     b"connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"cross-origin-opener-policy", b"same-origin"),
)


def is_protected(path: str) -> bool:
    return path.startswith(PROTECTED_PREFIXES) or path in ("/api", "/media")


def session_cookie(header: str | None) -> str | None:
    if not header:
        return None
    try:
        morsel = SimpleCookie(header).get(auth.COOKIE)
    except CookieError:
        return None
    return morsel.value if morsel is not None else None


class SessionMiddleware:
    """Pure ASGI: the token check happens before routing and before any body is read."""

    def __init__(self, app: ASGIApp, *, token: str) -> None:
        self.app, self.token = app, token

    def authorised(self, headers: Headers) -> bool:
        return auth.same(headers.get(auth.HEADER), self.token) or auth.same(session_cookie(headers.get("cookie")), self.token)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and is_protected(scope["path"]) and not self.authorised(Headers(scope=scope)):
            response = error_response(
                "E_UNAUTHORIZED", "This browser or tool has not been signed in. Open WeLe from its tray icon, or run `wele open`.",
                headers={"Cache-Control": "no-store"},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


class SecurityHeadersMiddleware:
    """Outermost: every response carries the headers, including the 401 and 403 answered by the middlewares inside it."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                present = {name.lower() for name, _ in message.get("headers", [])}
                message["headers"] = [*message.get("headers", []), *(h for h in SECURITY_HEADERS if h[0] not in present)]
            await send(message)

        await self.app(scope, receive, send_with_headers)


def media_type(content_type: str) -> str:
    return content_type.split(";", 1)[0].strip().lower()


def has_body(request: Request) -> bool:
    length = request.headers.get("content-length")
    if length is not None:
        return length.strip() not in ("", "0")
    return "transfer-encoding" in request.headers


class JsonRoute(APIRoute):
    """Routes of a router that uses this class require ``Content-Type: application/json`` whenever a
    ``POST``, ``PUT``, ``PATCH`` or ``DELETE`` carries a body. Use ``APIRouter(route_class=JsonRoute)``
    for JSON endpoints; leave it out for uploads (``application/octet-stream``) and multipart forms."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        original = super().get_route_handler()

        async def handler(request: Request) -> Response:
            if request.method in _BODY_METHODS and has_body(request):
                got = media_type(request.headers.get("content-type", ""))
                if got != "application/json":
                    raise ApiError(
                        "E_UNSUPPORTED_FILE",
                        "This endpoint only accepts Content-Type: application/json",
                        details={"expected": "application/json", "got": got or None},
                    )
            return await original(request)

        return handler
