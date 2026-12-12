"""Media routes: Range requests, ETag, cache headers, ID validation."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from wele.storage.db import connect
from wele.storage.paths import PathResolver

BODY = bytes(range(256)) * 40  # 10 240 bytes with a pattern, so a wrong slice is visible


@pytest.fixture
def resolver(api_client: TestClient) -> PathResolver:
    return api_client.app.state.wele.resolver  # type: ignore[no-any-return,attr-defined]


@pytest.fixture
def video(resolver: PathResolver, make_video: Callable[..., str]) -> str:
    video_id = make_video(sha256=hashlib.sha256(BODY).hexdigest(), playback_strategy="original")
    logical = f"local-storage/videos/{video_id}/source.mp4"
    path = resolver.physical(logical)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(BODY)
    with closing(connect(resolver.db_path)) as conn:
        conn.execute("UPDATE videos SET original_path = ?, size_bytes = ? WHERE video_id = ?", (logical, len(BODY), video_id))
    return video_id


def play(client: TestClient, video_id: str, **headers: str):  # type: ignore[no-untyped-def]
    return client.get(f"/media/videos/{video_id}/play", headers=headers)


def test_the_whole_file_with_etag_and_cache_headers(api_client: TestClient, video: str) -> None:
    response = play(api_client, video)
    assert response.status_code == 200 and response.content == BODY
    assert response.headers["content-type"] == "video/mp4" and response.headers["accept-ranges"] == "bytes"
    assert response.headers["etag"] == f'"{hashlib.sha256(BODY).hexdigest()}"'
    assert response.headers["cache-control"] == "private, max-age=31536000, immutable"
    assert response.headers["content-length"] == str(len(BODY))


@pytest.mark.parametrize(("header", "first", "last"), [
    ("bytes=0-9", 0, 9), ("bytes=100-199", 100, 199), ("bytes=10000-", 10000, 10239), ("bytes=-50", 10190, 10239),
    ("bytes=10200-99999", 10200, 10239), ("bytes=0-0", 0, 0), ("bytes=-99999", 0, 10239),
])
def test_valid_ranges_are_206(api_client: TestClient, video: str, header: str, first: int, last: int) -> None:
    response = play(api_client, video, Range=header)
    assert response.status_code == 206
    assert response.content == BODY[first:last + 1]
    assert response.headers["content-range"] == f"bytes {first}-{last}/{len(BODY)}"
    assert response.headers["content-length"] == str(last - first + 1)
    assert response.headers["etag"].startswith('"')


@pytest.mark.parametrize("header", ["bytes=10240-", "bytes=99999-100000", "bytes=5-2", "bytes=abc", "bytes=-0", "bytes=-", "bytes=1-2-3"])
def test_invalid_ranges_are_416_with_the_error_envelope(api_client: TestClient, video: str, header: str) -> None:
    response = play(api_client, video, Range=header)
    assert response.status_code == 416
    assert response.headers["content-range"] == f"bytes */{len(BODY)}"
    error = response.json()["error"]
    assert error["code"] == "E_RANGE_NOT_SATISFIABLE" and error["details"]["size_bytes"] == len(BODY)


def test_other_units_and_several_ranges_are_ignored(api_client: TestClient, video: str) -> None:
    for header in ("items=0-5", "bytes=0-1,5-6"):
        response = play(api_client, video, Range=header)
        assert response.status_code == 200 and response.content == BODY


def test_conditional_requests(api_client: TestClient, video: str) -> None:
    etag = play(api_client, video).headers["etag"]
    again = play(api_client, video, **{"If-None-Match": etag})
    assert again.status_code == 304 and again.content == b"" and again.headers["etag"] == etag
    assert play(api_client, video, **{"If-None-Match": '"other"'}).status_code == 200
    ranged = play(api_client, video, Range="bytes=0-9", **{"If-Range": etag})
    assert ranged.status_code == 206
    stale = play(api_client, video, Range="bytes=0-9", **{"If-Range": '"old"'})
    assert stale.status_code == 200 and stale.content == BODY  # the file changed: send all of it


def test_head_and_the_cache_buster(api_client: TestClient, video: str) -> None:
    head = api_client.head(f"/media/videos/{video}/play")
    assert head.status_code == 200 and head.content == b"" and head.headers["content-length"] == str(len(BODY))
    assert api_client.get(f"/media/videos/{video}/play?v=abc123").status_code == 200
    assert api_client.get(f"/media/videos/{video}/play?v=bad!value").status_code == 422


def test_the_playback_copy_is_served_when_there_is_one(api_client: TestClient, resolver: PathResolver, video: str) -> None:
    copy = b"playback copy " * 100
    logical = f"local-storage/videos/{video}/playback.mp4"
    resolver.physical(logical).write_bytes(copy)
    with closing(connect(resolver.db_path)) as conn:
        conn.execute("UPDATE videos SET playback_strategy = 'remux', playback_path = ? WHERE video_id = ?", (logical, video))
    response = play(api_client, video)
    assert response.content == copy and response.headers["etag"] == f'"{hashlib.sha256(copy).hexdigest()}"'
    assert play(api_client, video, Range="bytes=0-3").content == copy[:4]


def test_a_video_that_is_not_prepared_is_not_ready(api_client: TestClient, make_video: Callable[..., str], resolver: PathResolver) -> None:
    unprobed = make_video()
    assert play(api_client, unprobed).status_code == 409 and play(api_client, unprobed).json()["error"]["code"] == "E_NOT_READY"
    missing_copy = make_video(playback_strategy="transcode")
    assert play(api_client, missing_copy).status_code == 409


def test_webm_is_served_as_webm(api_client: TestClient, resolver: PathResolver, make_video: Callable[..., str]) -> None:
    video_id = make_video(playback_strategy="original")
    logical = f"local-storage/videos/{video_id}/source.webm"
    resolver.physical(logical).parent.mkdir(parents=True, exist_ok=True)
    resolver.physical(logical).write_bytes(b"webm")
    with closing(connect(resolver.db_path)) as conn:
        conn.execute("UPDATE videos SET original_path = ? WHERE video_id = ?", (logical, video_id))
    assert play(api_client, video_id).headers["content-type"] == "video/webm"


def test_poster(api_client: TestClient, resolver: PathResolver, video: str) -> None:
    assert api_client.get(f"/media/videos/{video}/poster").status_code == 404
    logical = f"local-storage/videos/{video}/poster.webp"
    resolver.physical(logical).write_bytes(b"RIFFxxxxWEBP")
    with closing(connect(resolver.db_path)) as conn:
        conn.execute("UPDATE videos SET poster_path = ? WHERE video_id = ?", (logical, video))
    response = api_client.get(f"/media/videos/{video}/poster")
    assert response.status_code == 200 and response.headers["content-type"] == "image/webp"
    assert response.headers["cache-control"].endswith("immutable")


def test_frames_and_thumbnails(api_client: TestClient, resolver: PathResolver, video: str) -> None:
    frames = resolver.physical(f"local-storage/frames/{video}")
    (frames / "thumbs").mkdir(parents=True)
    (frames / "kf_00007_000012345.png").write_bytes(b"\x89PNG-seven")
    (frames / "thumbs" / "kf_00007.webp").write_bytes(b"RIFFxxxxWEBP")
    image = api_client.get(f"/media/frames/{video}/kf_00007?v=ab12cd34")
    assert image.status_code == 200 and image.content == b"\x89PNG-seven" and image.headers["content-type"] == "image/png"
    thumb = api_client.get(f"/media/frames/{video}/kf_00007/thumb")
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/webp"
    assert api_client.get(f"/media/frames/{video}/kf_00008").status_code == 404
    assert api_client.get(f"/media/frames/{video}/kf_00008/thumb").status_code == 404


@pytest.mark.parametrize("path", [
    "/media/videos/not-a-uuid/play", "/media/videos/00000000-0000-0000-0000-000000000000/play", "/media/videos/..%2F..%2Fsecret/play",
    "/media/videos/%2e%2e/poster", "/media/frames/not-a-uuid/kf_00001", "/media/videos/00000000-0000-0000-0000-000000000000/poster",
])
def test_unknown_or_malformed_ids_are_404(api_client: TestClient, path: str) -> None:
    response = api_client.get(path)
    assert response.status_code == 404 and response.json()["error"]["code"] == "E_NOT_FOUND"


@pytest.mark.parametrize("frame_id", ["1", "kf_1", "kf_abcde", "kf_00001.png", "..", "kf_00001%2F..%2F..%2Fsource.mp4", "%2e%2e%2f%2e%2e"])
def test_bad_frame_ids_never_reach_the_file_system(api_client: TestClient, video: str, frame_id: str) -> None:
    for suffix in ("", "/thumb"):
        assert api_client.get(f"/media/frames/{video}/{frame_id}{suffix}").status_code == 404


def test_audio_staging_and_artifacts_are_not_served(api_client: TestClient, video: str) -> None:
    for path in (f"/media/audio/{video}", f"/media/staging/{video}", f"/media/artifacts/{video}/probe", f"/media/videos/{video}/source.mp4"):
        assert api_client.get(path).status_code == 404


def test_the_original_is_not_served_when_a_playback_copy_is_required(api_client: TestClient, resolver: PathResolver, make_video: Callable[..., str]) -> None:
    video_id = make_video(playback_strategy="remux")  # no copy yet
    resolver.physical(f"local-storage/videos/{video_id}").mkdir(parents=True, exist_ok=True)
    (resolver.physical(f"local-storage/videos/{video_id}") / "source.mkv").write_bytes(b"mkv")
    assert play(api_client, video_id).status_code == 409


def test_an_empty_file_has_no_satisfiable_range(api_client: TestClient, resolver: PathResolver, make_video: Callable[..., str]) -> None:
    video_id = make_video(playback_strategy="original")
    logical = f"local-storage/videos/{video_id}/source.mp4"
    resolver.physical(logical).parent.mkdir(parents=True, exist_ok=True)
    resolver.physical(logical).write_bytes(b"")
    with closing(connect(resolver.db_path)) as conn:
        conn.execute("UPDATE videos SET original_path = ? WHERE video_id = ?", (logical, video_id))
    assert play(api_client, video_id).status_code == 200
    assert play(api_client, video_id, Range="bytes=0-0").status_code == 416
    assert Path(logical).name == "source.mp4"
