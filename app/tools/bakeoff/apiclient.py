"""A small client for the running WeLe API, used by the live acceptance checks and by the QA bake-off.

It takes any ``httpx.Client`` (a real one pointed at ``http://127.0.0.1:<port>``, or FastAPI's ``TestClient`` in the tests).
"""

from __future__ import annotations

import mimetypes
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

PREFIX = "/api/v1"
TERMINAL_VIDEO = {"ready", "failed"}


class ApiDown(Exception):
    """The API cannot be reached (it is not running, or not on this port)."""


class ApiClient:
    def __init__(self, http: httpx.Client, *, sleep: Callable[[float], None] = time.sleep) -> None:
        self.http = http
        self._sleep = sleep

    @classmethod
    def local(cls, port: int, timeout_s: float = 60.0) -> ApiClient:
        from wele import auth
        from wele.config import get_settings

        token = auth.read_token(auth.token_path(get_settings()))  # the API answers only to this installation's token
        return cls(httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=timeout_s, trust_env=False,
                                headers={auth.HEADER: token} if token else None))

    def call(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            return self.http.request(method, PREFIX + path if path.startswith("/") else path, **kwargs)
        except httpx.TransportError as error:
            raise ApiDown(f"The WeLe API is not reachable ({type(error).__name__}). Start `wele-api` and `wele-worker`.") from None

    def json(self, method: str, path: str, expect: tuple[int, ...] = (200,), **kwargs: Any) -> Any:
        response = self.call(method, path, **kwargs)
        if response.status_code not in expect:
            raise ApiError(response.status_code, response.text[:300])
        return response.json() if response.content else None

    def reachable(self) -> bool:
        try:
            return self.call("GET", "/health").status_code == 200
        except ApiDown:
            return False

    def health(self) -> dict[str, Any]:
        return self.json("GET", "/health")  # type: ignore[no-any-return]

    def videos(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        page = self.json("GET", "/videos")
        out += page.get("items", [])
        return out

    def find_video(self, name: str) -> dict[str, Any] | None:
        """A library video by id, exact title, or file name (with or without its extension)."""
        stem = Path(name).stem.lower()
        for video in self.videos():
            title = str(video.get("title", "")).lower()
            if video["video_id"] == name or title in (name.lower(), stem) or Path(title).stem == stem:
                return video
        return None

    def ask(self, video_id: str | None, text: str, *, scope: str = "video", timeout_s: float = 300.0, **extra: Any) -> dict[str, Any]:
        body: dict[str, Any] = {"scope": scope, "video_id": video_id, "question_text": text, "question_mode": "typed", **extra}
        turn = self.json("POST", "/qa/turns", expect=(202,), json=body)
        deadline = time.monotonic() + timeout_s
        while turn["status"] not in ("completed", "failed"):
            if time.monotonic() > deadline:
                raise TimeoutError(f"The answer to {text!r} took longer than {timeout_s:.0f} s")
            self._sleep(1.0)
            turn = self.json("GET", f"/qa/turns/{turn['turn_id']}")
        return turn  # type: ignore[no-any-return]

    def upload(self, path: Path, *, chunk: int | None = None) -> tuple[dict[str, Any], float]:
        """Upload ``path`` in chunks. Returns the completion and how long the ``complete`` call took (AC-9)."""
        mime = mimetypes.guess_type(path.name)[0]
        intake = self.json("POST", "/intakes", expect=(201,), json={"source_type": "upload", "filename": path.name,
                                                                     "size_bytes": path.stat().st_size, "mime_type": mime})
        size = chunk or int(intake["chunk_size_bytes"])
        offset = 0
        with path.open("rb") as handle:
            while block := handle.read(size):
                self.json("PUT", f"/intakes/{intake['intake_id']}/chunks", params={"offset": offset},
                          content=block, headers={"Content-Type": "application/octet-stream"})
                offset += len(block)
        started = time.perf_counter()
        done = self.json("POST", f"/intakes/{intake['intake_id']}/complete")
        return done, time.perf_counter() - started

    def wait_for(self, video_id: str, *, timeout_s: float = 7200.0, poll_s: float = 5.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            video = self.json("GET", f"/videos/{video_id}")["video"]
            if video["status"] in TERMINAL_VIDEO:
                return video  # type: ignore[no-any-return]
            if time.monotonic() > deadline:
                raise TimeoutError(f"Video {video_id} is still {video['status']} after {timeout_s:.0f} s")
            self._sleep(poll_s)


class ApiError(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}: {body}")
        self.status = status
        self.body = body
