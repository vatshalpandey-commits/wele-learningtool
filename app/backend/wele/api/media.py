"""Media routes (ASSET_STORAGE_LAYOUT "URL mapping"): video, poster, keyframes and thumbnails.

* The client sends IDs only. Every path comes from the database or is built from a validated ID and a fixed name;
  nothing from the request ever reaches the file system as a path.
* HTTP Range: 206 for a valid range, 416 (with the ``Error`` envelope and ``Content-Range: bytes */size``) for an
  invalid one. ``If-Range`` and ``If-None-Match`` are honoured.
* ``ETag`` is the file's SHA-256: the stored hash for the original, a lazily computed and cached one for the rest.
* ``Cache-Control: private, max-age=31536000, immutable``. ``?v=`` is only a cache-buster and is ignored.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Iterator
from pathlib import Path

from fastapi import APIRouter, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from wele.api.errors import ApiError
from wele.api.state import get_state
from wele.ids import FRAME_ID_RE, is_uuid

router = APIRouter(tags=["media"])

CACHE = "private, max-age=31536000, immutable"
CHUNK = 1024 * 1024
_RANGE = re.compile(r"bytes=(\d*)-(\d*)")
_sha_cache: dict[tuple[str, int, int], str] = {}
_sha_lock = threading.Lock()


def file_sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    with _sha_lock:
        if key in _sha_cache:
            return _sha_cache[key]
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    with _sha_lock:
        _sha_cache[key] = digest.hexdigest()
        if len(_sha_cache) > 4096:
            _sha_cache.pop(next(iter(_sha_cache)))
    return digest.hexdigest()


def parse_range(header: str, size: int) -> tuple[int, int] | None:
    """``(first, last)`` inclusive for a valid single range. ``None`` means "ignore the header" (another unit, or several
    ranges: the whole file is sent). Raises ``ValueError`` when the range cannot be satisfied."""
    header = header.strip()
    if not header.lower().startswith("bytes=") or "," in header:
        return None
    match = _RANGE.fullmatch(header.replace(" ", ""))
    if match is None:
        raise ValueError(header)
    first_text, last_text = match.groups()
    if size <= 0 or (not first_text and not last_text):
        raise ValueError(header)
    if not first_text:  # the last N bytes
        count = int(last_text)
        if count == 0:
            raise ValueError(header)
        return max(0, size - count), size - 1
    first = int(first_text)
    last = min(int(last_text), size - 1) if last_text else size - 1
    if first >= size or last < first:
        raise ValueError(header)
    return first, last


def _chunks(path: Path, first: int, last: int) -> Iterator[bytes]:
    remaining = last - first + 1
    with open(path, "rb") as handle:
        handle.seek(first)
        while remaining > 0:
            block = handle.read(min(CHUNK, remaining))
            if not block:
                return
            remaining -= len(block)
            yield block


def serve_file(request: Request, path: Path, content_type: str, *, sha256: str | None = None) -> Response:
    try:
        size = path.stat().st_size
        etag = f'"{sha256 or file_sha256(path)}"'
    except OSError:
        raise ApiError("E_NOT_FOUND", "This file is not available") from None
    headers = {"ETag": etag, "Cache-Control": CACHE, "Accept-Ranges": "bytes"}
    if etag in [t.strip() for t in request.headers.get("if-none-match", "").split(",")]:
        return Response(status_code=304, headers=headers)
    first, last, status = 0, size - 1, 200
    wanted = request.headers.get("range")
    if wanted and request.headers.get("if-range", etag) == etag:
        try:
            found = parse_range(wanted, size)
        except ValueError:
            body = {"error": {"code": "E_RANGE_NOT_SATISFIABLE", "message": "The requested range cannot be served", "details": {"size_bytes": size}}}
            return JSONResponse(body, status_code=416, headers={**headers, "Content-Range": f"bytes */{size}"})
        if found is not None:
            (first, last), status = found, 206
            headers["Content-Range"] = f"bytes {first}-{last}/{size}"
    length = max(0, last - first + 1)
    headers["Content-Length"] = str(length)
    if request.method == "HEAD":
        return Response(status_code=status, headers={**headers, "Content-Type": content_type})
    return StreamingResponse(_chunks(path, first, last) if length else iter(()), status_code=status, media_type=content_type, headers=headers)


def _video(request: Request, video_id: str):  # type: ignore[no-untyped-def]
    if not is_uuid(video_id):
        raise ApiError("E_NOT_FOUND", f"No video {video_id}")
    state = get_state(request)
    with state.db() as conn:
        row = conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()
    if row is None:
        raise ApiError("E_NOT_FOUND", f"No video {video_id}")
    return state, row


def _cache_buster(v: str | None) -> None:
    if v is not None and not re.fullmatch(r"[0-9A-Za-z_-]{1,64}", v):
        raise ApiError("E_VALIDATION", "v must be a short token", details={"errors": [{"loc": ["query", "v"], "msg": "not a valid token"}]})


@router.api_route("/media/videos/{video_id}/play", methods=["GET", "HEAD"], include_in_schema=False)
def play(request: Request, video_id: str, v: str | None = Query(default=None)) -> Response:
    _cache_buster(v)
    state, row = _video(request, video_id)
    strategy = row["playback_strategy"]
    if strategy is None:
        raise ApiError("E_NOT_READY", "The video has not been prepared for playback yet")
    if strategy == "original":
        path, sha = state.resolver.physical(row["original_path"]), row["sha256"]
    else:
        if not row["playback_path"]:
            raise ApiError("E_NOT_READY", "The playback copy is not ready yet")
        path, sha = state.resolver.physical(row["playback_path"]), None
    if not path.is_file() and strategy == "remux":
        path = _remake_remux_copy(state, row, path)  # deleted to free space (I12): re-made from the original in seconds
    if not path.is_file():
        raise ApiError("E_NOT_FOUND", "The video file is missing")
    return serve_file(request, path, "video/webm" if path.suffix.lower() == ".webm" else "video/mp4", sha256=sha)


_remux_lock = threading.Lock()


def _remake_remux_copy(state, row, path: Path) -> Path:  # type: ignore[no-untyped-def]
    from wele.storage.originals import ArchiveUnavailableError, original_file
    from wele.system import find_executable
    from wele.video import media as video_media

    ffmpeg = find_executable("ffmpeg", state.settings.ffmpeg_path)
    if ffmpeg is None:
        raise ApiError("E_SERVICE_UNAVAILABLE", "FFmpeg is not available to re-make the playback copy", details={"service": "ffmpeg"})
    try:
        source = original_file(state.resolver, row)
    except ArchiveUnavailableError as error:
        raise ApiError("E_SERVICE_UNAVAILABLE", str(error), details={"service": "archive"}) from None
    with _remux_lock:  # two players asking at once make it once
        if path.is_file():
            return path
        if not source.is_file():
            raise ApiError("E_NOT_FOUND", "The video file is missing")
        tmp = state.resolver.new_tmp_path(".mp4")
        try:
            probe = {"duration_s": float(row["duration_s"] or 1.0), "video": {"width": row["width"], "height": row["height"]},
                     "audio": {"codec": row["audio_codec"]} if row["has_audio"] else None}
            video_media.make_playback_copy(ffmpeg, source, tmp, "remux", probe)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.replace(path)
        except video_media.MediaError as error:
            tmp.unlink(missing_ok=True)
            raise ApiError("E_INTERNAL", f"The playback copy could not be re-made: {error.message}") from None
    return path


@router.api_route("/media/videos/{video_id}/poster", methods=["GET", "HEAD"], include_in_schema=False)
def poster(request: Request, video_id: str, v: str | None = Query(default=None)) -> Response:
    _cache_buster(v)
    state, row = _video(request, video_id)
    if not row["poster_path"] or not state.resolver.physical(row["poster_path"]).is_file():
        raise ApiError("E_NOT_FOUND", "This video has no poster yet")
    return serve_file(request, state.resolver.physical(row["poster_path"]), "image/webp")


def _frame_seq(frame_id: str) -> int:
    if not FRAME_ID_RE.fullmatch(frame_id):
        raise ApiError("E_NOT_FOUND", f"No frame {frame_id}")
    return int(frame_id[3:])


@router.api_route("/media/frames/{video_id}/{frame_id}", methods=["GET", "HEAD"], include_in_schema=False)
def frame(request: Request, video_id: str, frame_id: str, v: str | None = Query(default=None)) -> Response:
    _cache_buster(v)
    seq = _frame_seq(frame_id)
    state, _ = _video(request, video_id)
    folder = state.resolver.physical(f"local-storage/frames/{video_id}")
    found = sorted(folder.glob(f"kf_{seq:05d}_*.png")) if folder.is_dir() else []
    if not found:
        raise ApiError("E_NOT_FOUND", f"No frame {frame_id}")
    return serve_file(request, found[0], "image/png")


@router.api_route("/media/frames/{video_id}/{frame_id}/thumb", methods=["GET", "HEAD"], include_in_schema=False)
def thumb(request: Request, video_id: str, frame_id: str, v: str | None = Query(default=None)) -> Response:
    _cache_buster(v)
    seq = _frame_seq(frame_id)
    state, _ = _video(request, video_id)
    path = state.resolver.physical(f"local-storage/frames/{video_id}/thumbs/kf_{seq:05d}.webp")
    if not path.is_file():
        raise ApiError("E_NOT_FOUND", f"No thumbnail for {frame_id}")
    return serve_file(request, path, "image/webp")
