"""Serving the built frontend from the API's own origin (AD-06).

``npm run build`` in ``app/frontend`` writes ``dist/``. ``wele-api`` mounts it after every API route:

* ``/assets/*`` (hashed file names) is served with ``Cache-Control: public, max-age=31536000, immutable``;
* any other file of ``dist/`` (``favicon.svg``, ...) is served as it is;
* every other path that is not ``/api/...`` or ``/media/...`` answers ``index.html``, so a deep link such as
  ``/videos/<id>?t=90`` or a reload of ``/settings`` reaches the React router. It is sent with ``no-cache``, so a new
  build is picked up at once.

An unknown ``/api`` or ``/media`` path keeps its JSON ``E_NOT_FOUND``. Without a build (``dist/`` missing) nothing is
mounted, and the dev setup runs the Vite server on port 5173, which proxies ``/api`` and ``/media`` to the API.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, Response
from starlette.staticfiles import StaticFiles

from wele.api.errors import ApiError

NO_FRONTEND_PREFIXES = ("api/", "media/")
IMMUTABLE = "public, max-age=31536000, immutable"


def default_frontend_dir() -> Path:
    """``app/frontend/dist`` next to the backend project."""
    return Path(__file__).resolve().parents[3] / "frontend" / "dist"


class ImmutableStatic(StaticFiles):
    async def get_response(self, path: str, scope):  # type: ignore[no-untyped-def]
        response = await super().get_response(path, scope)
        if response.status_code == 200:
            response.headers["Cache-Control"] = IMMUTABLE
        return response


def mount_frontend(app: FastAPI, dist: Path | None) -> bool:
    """Mount ``dist`` (when it holds an ``index.html``). Returns whether anything was mounted. Call it after the routers."""
    if dist is None or not (dist / "index.html").is_file():
        return False
    root = dist.resolve()
    if (root / "assets").is_dir():
        app.mount("/assets", ImmutableStatic(directory=root / "assets"), name="frontend-assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(request: Request, path: str) -> Response:
        if path.startswith(NO_FRONTEND_PREFIXES) or path in ("api", "media"):
            raise ApiError("E_NOT_FOUND", "Not found")
        candidate = (root / path).resolve() if path else root
        if path and candidate.is_file() and root in candidate.parents:  # never outside dist/
            return FileResponse(candidate, headers={"Cache-Control": "public, max-age=3600"})
        return FileResponse(root / "index.html", headers={"Cache-Control": "no-cache"})

    return True
