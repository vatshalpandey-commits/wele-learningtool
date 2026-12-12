from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing
from typing import Any

import pytest
from fastapi.testclient import TestClient

from wele import ids
from wele.api.app import create_app
from wele.config import Settings
from wele.contracts.validate import validate
from wele.errors import WeleError
from wele.offline_guard import OfflineGuard
from wele.storage.db import connect
from wele.storage.intakes import IntakeService
from wele.storage.paths import PathResolver
from wele.storage.registration import register_staged_file, title_from_filename
from wele.video.youtube import parse_youtube_url

OCTET = {"content-type": "application/octet-stream"}


def create(client: TestClient, data: bytes, filename: str = "Lecture 4.mkv", **extra: Any) -> dict[str, Any]:
    response = client.post("/api/v1/intakes", json={"source_type": "upload", "filename": filename, "size_bytes": len(data), **extra})
    assert response.status_code == 201, response.text
    body = response.json()
    validate("api.schema.json", "Intake", body)
    return body  # type: ignore[no-any-return]


def send(client: TestClient, intake_id: str, data: bytes, chunk: int = 1000) -> None:
    for offset in range(0, len(data), chunk):
        response = client.put(f"/api/v1/intakes/{intake_id}/chunks", params={"offset": offset}, content=data[offset:offset + chunk], headers=OCTET)
        assert response.status_code == 200, response.text
        assert response.json() == {"bytes_received": min(offset + chunk, len(data))}


def upload(client: TestClient, data: bytes, filename: str = "Lecture 4.mkv") -> dict[str, Any]:
    intake = create(client, data, filename)
    send(client, intake["intake_id"], data)
    response = client.post(f"/api/v1/intakes/{intake['intake_id']}/complete")
    assert response.status_code == 200, response.text
    validate("api.schema.json", "IntakeCompletion", response.json())
    return response.json()  # type: ignore[no-any-return]


def rows(storage: PathResolver, sql: str, *params: object) -> list[sqlite3.Row]:
    with closing(connect(storage.db_path)) as conn:
        return conn.execute(sql, params).fetchall()


DATA = os.urandom(5000)


# Creating -------------------------------------------------------------------------------------------------

def test_create_returns_an_intake_ready_for_chunks(api_client: TestClient, storage: PathResolver) -> None:
    intake = create(api_client, DATA, "விரிவுரை 4 – Backprop.mkv", mime_type="video/x-matroska")
    assert (intake["state"], intake["bytes_received"], intake["size_bytes"], intake["chunk_size_bytes"]) == ("receiving", 0, 5000, 16777216)
    assert intake["filename"] == "விரிவுரை 4 – Backprop.mkv" and intake["video_id"] is None and intake["job_id"] is None
    staged = storage.data_root / "staging" / intake["intake_id"] / "incoming.part"
    assert staged.is_file() and staged.stat().st_size == 0 and staged.name.isascii()
    assert intake["expires_at"] > intake["created_at"]


@pytest.mark.parametrize("name", ["notes.txt", "archive.zip", "video", "x.exe", "lecture.mp4.exe", ".mp4"])
def test_other_extensions_are_refused(api_client: TestClient, name: str) -> None:
    response = api_client.post("/api/v1/intakes", json={"source_type": "upload", "filename": name, "size_bytes": 10})
    assert response.status_code == 415 and response.json()["error"]["code"] == "E_UNSUPPORTED_FILE"
    assert "mkv" in response.json()["error"]["details"]["accepted"]


@pytest.mark.parametrize("ext", ["mp4", "m4v", "mkv", "mov", "webm", "avi", "wmv", "flv", "mpg", "mpeg", "ts", "m2ts", "3gp", "MKV"])
def test_every_accepted_extension_works(api_client: TestClient, ext: str) -> None:
    assert create(api_client, b"x" * 10, f"a.{ext}")["state"] == "receiving"


def test_a_file_of_size_zero_is_refused(api_client: TestClient) -> None:
    response = api_client.post("/api/v1/intakes", json={"source_type": "upload", "filename": "a.mp4", "size_bytes": 0})
    assert response.status_code == 422 and response.json()["error"]["code"] == "E_VALIDATION"


def test_a_folder_in_the_filename_is_dropped(api_client: TestClient) -> None:
    assert create(api_client, b"x", "C:\\Users\\me\\Videos\\..\\lec.mp4")["filename"] == "lec.mp4"
    assert create(api_client, b"x", "../../etc/lec.mp4")["filename"] == "lec.mp4"


def test_not_enough_disk_space_is_refused(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import collections

    usage = collections.namedtuple("usage", "total used free")
    monkeypatch.setattr("wele.storage.intakes.shutil.disk_usage", lambda path: usage(10**12, 0, 2_000_000_000))
    response = api_client.post("/api/v1/intakes", json={"source_type": "upload", "filename": "big.mp4", "size_bytes": 1_000_000_000})
    assert response.status_code == 507 and response.json()["error"]["code"] == "E_DISK_FULL"  # 2.5 x 1 GB = 2.5 GB > 2 GB free
    assert response.json()["error"]["details"]["needed_bytes"] == 2_500_000_000
    ok = api_client.post("/api/v1/intakes", json={"source_type": "upload", "filename": "ok.mp4", "size_bytes": 800_000_000})
    assert ok.status_code == 201  # 2.0 GB needed, 2.0 GB free


def test_a_bundle_must_be_a_welepack(api_client: TestClient) -> None:
    bad = api_client.post("/api/v1/intakes", json={"source_type": "bundle", "filename": "x.mp4", "size_bytes": 10})
    assert bad.status_code == 415
    good = api_client.post("/api/v1/intakes", json={"source_type": "bundle", "filename": "lib.welepack", "size_bytes": 10})
    assert good.status_code == 201 and good.json()["source_type"] == "bundle"


# Chunks ---------------------------------------------------------------------------------------------------

def test_a_chunk_at_the_wrong_offset_gets_409_with_the_expected_offset(api_client: TestClient) -> None:
    intake = create(api_client, DATA)
    url = f"/api/v1/intakes/{intake['intake_id']}/chunks"
    assert api_client.put(url, params={"offset": 0}, content=DATA[:1000], headers=OCTET).status_code == 200
    for wrong in (0, 500, 2000):
        response = api_client.put(url, params={"offset": wrong}, content=DATA[1000:2000], headers=OCTET)
        assert response.status_code == 409 and response.json()["error"]["code"] == "E_OFFSET_MISMATCH"
        assert response.json()["error"]["details"]["expected_offset"] == 1000
    assert api_client.put(url, params={"offset": 1000}, content=DATA[1000:2000], headers=OCTET).json() == {"bytes_received": 2000}


def test_chunks_must_be_octet_streams(api_client: TestClient) -> None:
    intake = create(api_client, DATA)
    for headers in ({"content-type": "application/json"}, {"content-type": "text/plain"}, {}):
        response = api_client.put(f"/api/v1/intakes/{intake['intake_id']}/chunks", params={"offset": 0}, content=b"abc", headers=headers)
        assert response.status_code == 415 and response.json()["error"]["code"] == "E_UNSUPPORTED_FILE"


def test_a_chunk_larger_than_16_mib_is_refused(api_client: TestClient) -> None:
    big = b"\0" * (16 * 1024 * 1024 + 1)
    intake = create(api_client, big)
    response = api_client.put(f"/api/v1/intakes/{intake['intake_id']}/chunks", params={"offset": 0}, content=big, headers=OCTET)
    assert response.status_code == 413 and response.json()["error"]["code"] == "E_PAYLOAD_TOO_LARGE"
    assert api_client.get(f"/api/v1/intakes/{intake['intake_id']}").json()["bytes_received"] == 0


def test_more_bytes_than_declared_are_refused(api_client: TestClient) -> None:
    intake = create(api_client, DATA)
    response = api_client.put(f"/api/v1/intakes/{intake['intake_id']}/chunks", params={"offset": 0}, content=DATA + b"x", headers=OCTET)
    assert response.status_code == 413


def test_the_offset_is_required_and_not_negative(api_client: TestClient) -> None:
    intake = create(api_client, DATA)
    url = f"/api/v1/intakes/{intake['intake_id']}/chunks"
    assert api_client.put(url, content=b"x", headers=OCTET).status_code == 422
    assert api_client.put(url, params={"offset": -1}, content=b"x", headers=OCTET).status_code == 422


def test_unknown_intakes_are_404(api_client: TestClient) -> None:
    for path, method in [("/api/v1/intakes/00000000-0000-4000-8000-000000000000", "get"), ("/api/v1/intakes/not-an-id", "get"),
                         ("/api/v1/intakes/00000000-0000-4000-8000-000000000000/complete", "post"),
                         ("/api/v1/intakes/00000000-0000-4000-8000-000000000000", "delete")]:
        response = getattr(api_client, method)(path)
        assert response.status_code == 404 and response.json()["error"]["code"] == "E_NOT_FOUND"
    put = api_client.put("/api/v1/intakes/00000000-0000-4000-8000-000000000000/chunks", params={"offset": 0}, content=b"x", headers=OCTET)
    assert put.status_code == 404


# Completing and registering -------------------------------------------------------------------------------

def test_completing_an_upload_registers_the_video(api_client: TestClient, storage: PathResolver) -> None:
    done = upload(api_client, DATA)
    sha = hashlib.sha256(DATA).hexdigest()
    video_id = ids.video_id_for(sha)
    assert (done["state"], done["video_id"], done["duplicate_of"]) == ("registered", video_id, None) and done["job_id"]

    source = storage.data_root / "videos" / video_id / "source.mkv"
    assert source.read_bytes() == DATA, "moved from staging, byte for byte"
    assert not any((storage.data_root / "staging").iterdir()), "staging is empty"
    video = rows(storage, "SELECT * FROM videos")[0]
    assert (video["sha256"], video["status"], video["title"], video["original_filename"], video["source_type"]) == (
        sha, "queued", "Lecture 4", "Lecture 4.mkv", "upload")
    assert video["original_path"] == f"local-storage/videos/{video_id}/source.mkv" and video["size_bytes"] == len(DATA)
    job = rows(storage, "SELECT * FROM jobs")[0]
    assert (job["job_id"], job["job_type"], job["status"], job["video_id"]) == (done["job_id"], "ingest", "queued", video_id)
    manifest = json.loads((storage.data_root / "artifacts" / video_id / "manifest.json").read_text("utf-8"))
    assert manifest["data"]["video"]["sha256"] == sha
    intake = api_client.get(f"/api/v1/intakes/{done['intake_id']}").json()
    assert (intake["state"], intake["video_id"], intake["job_id"]) == ("registered", video_id, done["job_id"])
    assert rows(storage, "SELECT event_type FROM job_events WHERE video_id = ?", video_id)[0]["event_type"] == "status_changed"


def test_completing_twice_gives_the_same_answer(api_client: TestClient) -> None:
    intake = create(api_client, DATA)
    send(api_client, intake["intake_id"], DATA)
    first = api_client.post(f"/api/v1/intakes/{intake['intake_id']}/complete").json()
    second = api_client.post(f"/api/v1/intakes/{intake['intake_id']}/complete").json()
    assert first["video_id"] == second["video_id"] and first["job_id"] == second["job_id"]


def test_completing_before_all_bytes_arrived_is_409(api_client: TestClient) -> None:
    intake = create(api_client, DATA)
    send(api_client, intake["intake_id"], DATA[:3000])
    response = api_client.post(f"/api/v1/intakes/{intake['intake_id']}/complete")
    assert response.status_code == 409 and response.json()["error"]["code"] == "E_UPLOAD_INCOMPLETE"
    assert response.json()["error"]["details"] == {"bytes_received": 3000, "size_bytes": 5000}
    send_rest = api_client.put(f"/api/v1/intakes/{intake['intake_id']}/chunks", params={"offset": 3000}, content=DATA[3000:], headers=OCTET)
    assert send_rest.status_code == 200  # the upload carries on


def test_a_duplicate_upload_returns_the_same_video_and_creates_no_job(api_client: TestClient, storage: PathResolver) -> None:
    first = upload(api_client, DATA, "a.mkv")
    second = upload(api_client, DATA, "renamed copy.mp4")  # AC-8: the content decides, not the name
    assert second["state"] == "duplicate" and second["video_id"] == first["video_id"] and second["job_id"] is None
    assert second["duplicate_of"]["video_id"] == first["video_id"] and second["duplicate_of"]["title"] == "a"
    validate("api.schema.json", "VideoSummary", second["duplicate_of"])
    assert len(rows(storage, "SELECT 1 FROM videos")) == 1 and len(rows(storage, "SELECT 1 FROM jobs")) == 1
    assert not any((storage.data_root / "staging").iterdir()), "the duplicate bytes were deleted"
    event = rows(storage, "SELECT * FROM job_events WHERE event_type = 'duplicate_detected'")[0]
    assert json.loads(event["data"]) == {"existing_video_id": first["video_id"], "by": "sha256"}
    assert api_client.get(f"/api/v1/intakes/{second['intake_id']}").json()["state"] == "duplicate"


def test_resume_after_an_api_restart_rehashes_the_whole_file(settings: Settings, storage: PathResolver) -> None:
    local = settings.model_copy(update={"qdrant_url": "http://127.0.0.1:1", "ollama_url": "http://127.0.0.1:1"})

    def app() -> TestClient:
        return TestClient(create_app(local, guard=OfflineGuard(db_path=storage.db_path)), base_url="http://127.0.0.1:8000")

    with app() as first:
        intake = create(first, DATA)
        send(first, intake["intake_id"], DATA[:2000])
    with app() as restarted:  # the in-memory hash state is gone
        service: IntakeService = restarted.app.state.wele.intakes  # type: ignore[attr-defined]
        assert service._hashers == {}
        status = restarted.get(f"/api/v1/intakes/{intake['intake_id']}").json()
        assert (status["state"], status["bytes_received"]) == ("receiving", 2000)
        for offset in range(2000, 5000, 1000):
            assert restarted.put(f"/api/v1/intakes/{intake['intake_id']}/chunks", params={"offset": offset},
                                 content=DATA[offset:offset + 1000], headers=OCTET).status_code == 200
        assert service._hashers == {}, "no hash can be kept for a file that started in an earlier process"
        done = restarted.post(f"/api/v1/intakes/{intake['intake_id']}/complete").json()
    assert done["video_id"] == ids.video_id_for(hashlib.sha256(DATA).hexdigest())


def test_a_crash_between_write_and_database_update_is_repaired(api_client: TestClient, storage: PathResolver) -> None:
    intake = create(api_client, DATA)
    send(api_client, intake["intake_id"], DATA[:2000])
    staged = storage.data_root / "staging" / intake["intake_id"] / "incoming.part"
    with open(staged, "ab") as handle:
        handle.write(b"half a chunk written before the crash")
    response = api_client.put(f"/api/v1/intakes/{intake['intake_id']}/chunks", params={"offset": 2000}, content=DATA[2000:], headers=OCTET)
    assert response.status_code == 200 and staged.read_bytes() == DATA


def test_registration_of_a_2_gb_file_takes_no_time(storage: PathResolver, settings: Settings) -> None:
    service = IntakeService(settings, storage)
    size = 2 * 1024**3
    intake = service.create(source_type="upload", filename="big.mp4", size_bytes=1000, mime_type=None)
    staged = storage.data_root / "staging" / intake["intake_id"] / "incoming.part"
    with open(staged, "r+b") as handle:
        handle.truncate(size)  # a sparse 2 GB file
    started = time.perf_counter()
    result = register_staged_file(storage, intake_id=intake["intake_id"], sha256="ab" * 32, size_bytes=size, filename="big.mp4",
                                  source_type="upload", staging_file=staged)
    assert time.perf_counter() - started < 2.0, "registration moves the file and writes rows; it never reads the bytes"
    assert (storage.data_root / "videos" / result.video_id / "source.mp4").stat().st_size == size


def test_a_failed_registration_puts_the_file_back(storage: PathResolver, settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    service = IntakeService(settings, storage)
    intake = service.create(source_type="upload", filename="a.mp4", size_bytes=5, mime_type=None)
    staged = storage.data_root / "staging" / intake["intake_id"] / "incoming.part"
    staged.write_bytes(b"12345")

    def boom(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr("wele.storage.registration.emit_event", boom)
    with pytest.raises(sqlite3.OperationalError):
        register_staged_file(storage, intake_id=intake["intake_id"], sha256="cd" * 32, size_bytes=5, filename="a.mp4",
                             source_type="upload", staging_file=staged)
    assert staged.read_bytes() == b"12345", "WF-01 1c step 3: the file goes back to staging"
    assert rows(storage, "SELECT COUNT(*) FROM videos")[0][0] == 0
    failed = rows(storage, "SELECT state, error_message FROM intakes")[0]
    assert failed["state"] == "failed" and failed["error_message"].startswith("E_INTERNAL")


def test_title_comes_from_the_filename() -> None:
    assert title_from_filename("Lecture 4 – Backprop.mkv") == "Lecture 4 – Backprop"
    assert title_from_filename("C:\\x\\விரிவுரை.mp4") == "விரிவுரை"
    assert title_from_filename("a" * 300 + ".mp4") == "a" * 200


# Abort, list, expire --------------------------------------------------------------------------------------

def test_aborting_deletes_the_staged_bytes(api_client: TestClient, storage: PathResolver) -> None:
    intake = create(api_client, DATA)
    send(api_client, intake["intake_id"], DATA[:2000])
    assert api_client.delete(f"/api/v1/intakes/{intake['intake_id']}").status_code == 204
    assert not (storage.data_root / "staging" / intake["intake_id"]).exists()
    assert api_client.get(f"/api/v1/intakes/{intake['intake_id']}").json()["state"] == "aborted"
    response = api_client.put(f"/api/v1/intakes/{intake['intake_id']}/chunks", params={"offset": 2000}, content=b"x", headers=OCTET)
    assert response.status_code == 409


def test_a_registered_upload_cannot_be_aborted(api_client: TestClient) -> None:
    done = upload(api_client, DATA)
    response = api_client.delete(f"/api/v1/intakes/{done['intake_id']}")
    assert response.status_code == 409 and response.json()["error"]["code"] == "E_CONFLICT"


def test_the_list_filters_by_state_and_pages_with_a_cursor(api_client: TestClient) -> None:
    ids_ = [create(api_client, b"x", f"v{i}.mp4")["intake_id"] for i in range(5)]
    api_client.delete(f"/api/v1/intakes/{ids_[0]}")
    page = api_client.get("/api/v1/intakes", params={"limit": 2}).json()
    validate("api.schema.json", "IntakePage", page)
    assert len(page["items"]) == 2 and page["next_cursor"]
    assert [i["intake_id"] for i in page["items"]] == [ids_[4], ids_[3]], "newest first"
    seen = [i["intake_id"] for i in page["items"]]
    while page["next_cursor"]:
        page = api_client.get("/api/v1/intakes", params={"limit": 2, "cursor": page["next_cursor"]}).json()
        seen += [i["intake_id"] for i in page["items"]]
    assert seen == list(reversed(ids_))
    receiving = api_client.get("/api/v1/intakes", params={"state": "receiving"}).json()["items"]
    assert {i["intake_id"] for i in receiving} == set(ids_[1:])
    assert api_client.get("/api/v1/intakes", params={"state": "nonsense"}).status_code == 422
    assert api_client.get("/api/v1/intakes", params={"limit": 101}).status_code == 422
    assert api_client.get("/api/v1/intakes", params={"cursor": "!!"}).status_code == 422


def test_uploads_with_no_progress_for_24_hours_expire(api_client: TestClient, storage: PathResolver, settings: Settings) -> None:
    stale, fresh = create(api_client, DATA)["intake_id"], create(api_client, DATA)["intake_id"]
    send(api_client, stale, DATA[:1000])
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE intakes SET expires_at = '2020-01-01T00:00:00.000Z' WHERE intake_id = ?", (stale,))
    assert IntakeService(settings, storage).expire_stale() == 1
    assert api_client.get(f"/api/v1/intakes/{stale}").json()["state"] == "expired"
    assert api_client.get(f"/api/v1/intakes/{stale}").json()["error"]["code"] == "E_UPLOAD_INCOMPLETE"
    assert not (storage.data_root / "staging" / stale).exists() and (storage.data_root / "staging" / fresh).exists()


def test_each_chunk_pushes_the_expiry_forward(api_client: TestClient, storage: PathResolver) -> None:
    intake = create(api_client, DATA)
    before = intake["expires_at"]
    time.sleep(0.05)
    send(api_client, intake["intake_id"], DATA[:1000])
    assert api_client.get(f"/api/v1/intakes/{intake['intake_id']}").json()["expires_at"] > before


def test_a_bundle_upload_queues_an_import_job(api_client: TestClient, storage: PathResolver) -> None:
    data = os.urandom(300)
    intake = api_client.post("/api/v1/intakes", json={"source_type": "bundle", "filename": "lib.welepack", "size_bytes": 300}).json()
    send(api_client, intake["intake_id"], data, 300)
    done = api_client.post(f"/api/v1/intakes/{intake['intake_id']}/complete").json()
    assert done["state"] == "importing" and done["job_id"] and done["video_id"] is None
    assert rows(storage, "SELECT job_type, video_id FROM jobs")[0]["job_type"] == "bundle_import"


# YouTube --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "http://youtube.com/watch?v=dQw4w9WgXcQ&t=42s", "https://m.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://youtu.be/dQw4w9WgXcQ", "https://youtu.be/dQw4w9WgXcQ?si=abc", "https://www.youtube.com/shorts/dQw4w9WgXcQ",
    "https://www.youtube.com/embed/dQw4w9WgXcQ", "https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ",
    "https://www.youtube.com/live/dQw4w9WgXcQ", "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLabc&index=2",
    "  https://music.youtube.com/watch?v=dQw4w9WgXcQ  ",
])
def test_every_youtube_url_form_is_parsed(url: str) -> None:
    link = parse_youtube_url(url)
    assert (link.youtube_id, link.url) == ("dQw4w9WgXcQ", "https://www.youtube.com/watch?v=dQw4w9WgXcQ")


@pytest.mark.parametrize("url", [
    "https://www.youtube.com/playlist?list=PLabc", "https://www.youtube.com/watch", "https://www.youtube.com/watch?v=short",
    "https://www.youtube.com/", "https://vimeo.com/12345", "https://evil.com/watch?v=dQw4w9WgXcQ", "https://youtube.com.evil.com/watch?v=dQw4w9WgXcQ",
    "ftp://youtu.be/dQw4w9WgXcQ", "not a url", "https://youtu.be/", "https://www.youtube.com/channel/UCabc",
])
def test_other_links_and_playlists_are_refused(url: str) -> None:
    with pytest.raises(WeleError) as caught:
        parse_youtube_url(url)
    assert caught.value.code == "E_VALIDATION" and caught.value.details["errors"][0]["loc"] == ["url"]


def test_adding_a_youtube_link_queues_a_download(api_client: TestClient, storage: PathResolver) -> None:
    response = api_client.post("/api/v1/intakes/youtube", json={"url": "https://youtu.be/dQw4w9WgXcQ?t=5"})
    assert response.status_code == 202
    intake = response.json()
    validate("api.schema.json", "Intake", intake)
    assert (intake["source_type"], intake["state"], intake["source_url"]) == ("youtube", "downloading", "https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    job = rows(storage, "SELECT * FROM jobs")[0]
    assert (job["job_type"], job["intake_id"], job["video_id"], job["status"]) == ("youtube_fetch", intake["intake_id"], None, "queued")
    assert intake["job_id"] == job["job_id"] and (storage.data_root / "staging" / intake["intake_id"]).is_dir()


def test_a_youtube_id_already_in_the_library_is_a_duplicate_before_any_download(api_client: TestClient, storage: PathResolver,
                                                                              make_video: Any) -> None:
    video_id = make_video(youtube_id="dQw4w9WgXcQ", source_type="youtube", title="Never Gonna")
    response = api_client.post("/api/v1/intakes/youtube", json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"})
    assert response.status_code == 200
    body = response.json()
    validate("api.schema.json", "IntakeCompletion", body)
    assert (body["state"], body["video_id"], body["duplicate_of"]["title"]) == ("duplicate", video_id, "Never Gonna")
    assert rows(storage, "SELECT COUNT(*) FROM jobs")[0][0] == 0, "no download job"
    assert json.loads(rows(storage, "SELECT data FROM job_events")[0]["data"])["by"] == "youtube_id"


def test_bad_youtube_links_are_422(api_client: TestClient) -> None:
    for url in ("https://www.youtube.com/playlist?list=PLabc", "https://example.com/x", "nope"):
        response = api_client.post("/api/v1/intakes/youtube", json={"url": url})
        assert response.status_code == 422 and response.json()["error"]["code"] == "E_VALIDATION", url
    assert api_client.post("/api/v1/intakes/youtube", json={}).status_code == 422


# Limits and recovery ------------------------------------------------------------------------------------------------

def test_open_uploads_are_limited_and_a_refused_one_leaves_nothing_behind(api_client: TestClient, storage: PathResolver,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    from wele.storage import intakes

    monkeypatch.setattr(intakes, "MAX_OPEN_INTAKES", 2)
    first = create(api_client, DATA, "a.mp4")
    create(api_client, DATA, "b.mp4")
    refused = api_client.post("/api/v1/intakes", json={"source_type": "upload", "filename": "c.mp4", "size_bytes": 10})
    assert refused.status_code == 409 and refused.json()["error"]["details"] == {"open_intakes": 2, "limit": 2}
    assert len(rows(storage, "SELECT 1 FROM intakes")) == 2
    assert len(list(storage.physical("local-storage/staging").iterdir())) == 2
    assert api_client.delete(f"/api/v1/intakes/{first['intake_id']}").status_code == 204
    create(api_client, DATA, "c.mp4")  # room again


def test_an_upload_left_verifying_by_a_stopped_api_can_be_completed_again(settings: Settings, storage: PathResolver) -> None:
    service = IntakeService(settings, storage)
    intake = service.create(source_type="upload", filename="Lecture.mp4", size_bytes=len(DATA), mime_type=None)
    service.append_chunk(intake["intake_id"], 0, DATA)
    with closing(connect(storage.db_path)) as conn:
        conn.execute("UPDATE intakes SET state = 'verifying' WHERE intake_id = ?", (intake["intake_id"],))  # the API stopped here
    restarted = IntakeService(settings, storage)
    with pytest.raises(WeleError):
        restarted.complete(intake["intake_id"])  # this is the state it used to stay in for 24 hours
    assert restarted.recover() == 1 and restarted.recover() == 0
    done = restarted.complete(intake["intake_id"])
    assert done.state == "registered" and done.registered is not None
    assert done.registered.video_id == ids.video_id_for(hashlib.sha256(DATA).hexdigest())
    assert restarted._intake_locks == {}  # a finished upload keeps nothing in memory


def test_a_json_body_larger_than_one_megabyte_is_refused(api_client: TestClient) -> None:
    huge = api_client.post("/api/v1/intakes", content=b'{"filename": "' + b"a" * (1024 * 1024) + b'"}',
                           headers={"content-type": "application/json"})
    assert huge.status_code == 413 and huge.json()["error"]["code"] == "E_PAYLOAD_TOO_LARGE"
