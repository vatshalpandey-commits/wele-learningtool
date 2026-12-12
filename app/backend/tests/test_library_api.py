"""Library and job APIs: list, detail, rename, delete, retry, cancel, reprocess, near-duplicate, jobs, GPU."""

from __future__ import annotations

import json
import sys
import uuid
from collections.abc import Callable
from contextlib import closing
from typing import Any

import pytest
from fastapi.testclient import TestClient

from wele.contracts.validate import validate
from wele.storage import deletion
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.worker.telemetry import GpuSample

JSON = {"content-type": "application/json"}


@pytest.fixture
def resolver(api_client: TestClient) -> PathResolver:
    return api_client.app.state.wele.resolver  # type: ignore[no-any-return,attr-defined]


def sql(resolver: PathResolver, query: str, *params: object) -> list[Any]:
    with closing(connect(resolver.db_path)) as conn:
        return conn.execute(query, params).fetchall()


def patch_video(resolver: PathResolver, video_id: str, **columns: object) -> None:
    names = ", ".join(f"{k} = ?" for k in columns)
    with closing(connect(resolver.db_path)) as conn:
        conn.execute(f"UPDATE videos SET {names} WHERE video_id = ?", (*columns.values(), video_id))


def api_ok(response: Any, status: int = 200, definition: str | None = None) -> Any:
    assert response.status_code == status, response.text
    body = response.json() if response.content else None
    if definition and body is not None:
        validate("api.schema.json", definition, body)
    return body


def error_code(response: Any, status: int) -> str:
    assert response.status_code == status, response.text
    return response.json()["error"]["code"]  # type: ignore[no-any-return]


# Library list ---------------------------------------------------------------------------------------------

@pytest.fixture
def library(make_video: Callable[..., str], resolver: PathResolver) -> dict[str, str]:
    made = {
        "alpha": make_video(title="Alpha lecture", status="ready", duration_s=300.0, primary_language="en", language_shares=json.dumps({"en": 1.0}), created_at="2026-01-01T00:00:01.000Z"),
        "beta": make_video(title="beta 100% sure", status="ready", duration_s=900.0, primary_language="hi", language_shares=json.dumps({"hi": 0.7, "en": 0.3}), created_at="2026-01-01T00:00:02.000Z"),
        "gamma": make_video(title="Gamma_talk", status="failed", duration_s=None, created_at="2026-01-01T00:00:03.000Z"),
        "delta": make_video(title="delta", status="extracting", duration_s=60.0, created_at="2026-01-01T00:00:04.000Z"),
        "eps": make_video(title="Épsilon", status="ready", duration_s=900.0, primary_language="mixed", language_shares=json.dumps({"ta": 0.5, "en": 0.5}), created_at="2026-01-01T00:00:05.000Z"),
    }
    return made


def ids(page: dict[str, Any]) -> list[str]:
    return [item["video_id"] for item in page["items"]]


def test_list_defaults_to_newest_first(api_client: TestClient, library: dict[str, str]) -> None:
    page = api_ok(api_client.get("/api/v1/videos"), definition="VideoPage")
    assert ids(page) == [library[k] for k in ("eps", "delta", "gamma", "beta", "alpha")] and page["next_cursor"] is None


def test_list_filters(api_client: TestClient, library: dict[str, str]) -> None:
    def get(**params: str) -> list[str]:
        return ids(api_ok(api_client.get("/api/v1/videos", params=params)))

    assert get(status="ready") == [library["eps"], library["beta"], library["alpha"]]
    assert get(status="failed") == [library["gamma"]]
    assert get(language="hi") == [library["beta"]]
    assert get(language="en") == [library["eps"], library["beta"], library["alpha"]]  # any video with English in it
    assert get(language="mixed") == [library["eps"]]
    assert get(q="LECTURE") == [library["alpha"]]
    assert get(q="100%") == [library["beta"]]  # % is a literal character, not a wildcard
    assert get(q="_") == [library["gamma"]]
    assert get(q="nothing like this") == []
    assert get(status="ready", q="a") == [library["beta"], library["alpha"]]


@pytest.mark.parametrize("sort", ["created_desc", "title", "duration"])
def test_pagination_visits_every_video_once_in_sort_order(api_client: TestClient, library: dict[str, str], sort: str) -> None:
    everything = ids(api_ok(api_client.get("/api/v1/videos", params={"sort": sort})))
    assert len(everything) == 5
    seen: list[str] = []
    cursor = None
    for _ in range(10):
        page = api_ok(api_client.get("/api/v1/videos", params={"sort": sort, "limit": 2, **({"cursor": cursor} if cursor else {})}))
        seen += ids(page)
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == everything
    if sort == "title":
        titles = [api_client.get(f"/api/v1/videos/{v}").json()["video"]["title"] for v in everything]
        assert [t.lower() for t in titles] == sorted(t.lower() for t in titles)
    if sort == "duration":
        durations = [api_client.get(f"/api/v1/videos/{v}").json()["video"]["duration_s"] for v in everything]
        assert durations == [900.0, 900.0, 300.0, 60.0, None]


@pytest.mark.parametrize("params", [{"status": "bogus"}, {"language": "fr"}, {"sort": "random"}, {"limit": "0"}, {"limit": "101"}, {"cursor": "!!"}])
def test_bad_list_parameters_are_422(api_client: TestClient, library: dict[str, str], params: dict[str, str]) -> None:
    assert error_code(api_client.get("/api/v1/videos", params=params), 422) == "E_VALIDATION"


def test_detail_and_missing(api_client: TestClient, library: dict[str, str]) -> None:
    detail = api_ok(api_client.get(f"/api/v1/videos/{library['alpha']}"), definition="VideoDetail")
    assert detail["video"]["title"] == "Alpha lecture"
    assert error_code(api_client.get(f"/api/v1/videos/{uuid.uuid4()}"), 404) == "E_NOT_FOUND"
    assert error_code(api_client.get("/api/v1/videos/not-a-uuid"), 404) == "E_NOT_FOUND"


def test_rename(api_client: TestClient, library: dict[str, str], resolver: PathResolver) -> None:
    video_id = library["alpha"]
    detail = api_ok(api_client.patch(f"/api/v1/videos/{video_id}", json={"title": "  A   better\ttitle "}), definition="VideoDetail")
    assert detail["video"]["title"] == "A better title"
    assert sql(resolver, "SELECT title FROM videos WHERE video_id = ?", video_id)[0]["title"] == "A better title"
    assert error_code(api_client.patch(f"/api/v1/videos/{video_id}", json={"title": "   "}), 422) == "E_VALIDATION"
    assert error_code(api_client.patch(f"/api/v1/videos/{video_id}", json={"title": ""}), 422) == "E_VALIDATION"
    assert error_code(api_client.patch(f"/api/v1/videos/{video_id}", json={"title": "x" * 201}), 422) == "E_VALIDATION"
    assert error_code(api_client.patch(f"/api/v1/videos/{video_id}", json={"name": "x"}), 422) == "E_VALIDATION"
    assert error_code(api_client.patch(f"/api/v1/videos/{uuid.uuid4()}", json={"title": "x"}), 404) == "E_NOT_FOUND"
    assert error_code(api_client.patch(f"/api/v1/videos/{video_id}", content=b'{"title": "x"}', headers={"content-type": "text/plain"}), 415) == "E_UNSUPPORTED_FILE"


# Delete ---------------------------------------------------------------------------------------------------

def test_delete_removes_files_rows_and_runs_the_hooks(
    api_client: TestClient, resolver: PathResolver, make_video: Callable[..., str], make_job: Callable[..., str],
) -> None:
    video_id = make_video(status="ready")
    other = make_video(status="ready")
    for folder in deletion.FOLDERS:
        for owner in (video_id, other):
            path = resolver.physical(f"local-storage/{folder}/{owner}")
            path.mkdir(parents=True, exist_ok=True)
            (path / "file.bin").write_bytes(b"x")
    make_job("ingest", video_id, status="succeeded")
    calls: list[tuple[str, bool]] = []
    deletion.register_delete_hook("qdrant", lambda vid: calls.append((vid, resolver.physical(f"local-storage/videos/{vid}").exists())))
    try:
        assert api_client.delete(f"/api/v1/videos/{video_id}").status_code == 204
    finally:
        deletion.unregister_delete_hook("qdrant")
    assert calls == [(video_id, True)]  # the hook runs before the files go
    for folder in deletion.FOLDERS:
        assert not resolver.physical(f"local-storage/{folder}/{video_id}").exists()
        assert resolver.physical(f"local-storage/{folder}/{other}").exists()  # another video is untouched
    assert not sql(resolver, "SELECT 1 FROM videos WHERE video_id = ?", video_id)
    assert not sql(resolver, "SELECT 1 FROM jobs WHERE video_id = ?", video_id)  # cascaded
    assert sql(resolver, "SELECT 1 FROM videos WHERE video_id = ?", other)
    assert error_code(api_client.delete(f"/api/v1/videos/{video_id}"), 404) == "E_NOT_FOUND"
    assert error_code(api_client.delete("/api/v1/videos/..%2F..%2Fx"), 404) == "E_NOT_FOUND"


def test_a_failing_hook_keeps_the_video_so_the_delete_can_be_repeated(api_client: TestClient, resolver: PathResolver, make_video: Callable[..., str]) -> None:
    video_id = make_video()
    resolver.physical(f"local-storage/videos/{video_id}").mkdir(parents=True)

    def boom(_: str) -> None:
        raise RuntimeError("Qdrant is down")

    deletion.register_delete_hook("qdrant", boom)
    try:
        with pytest.raises(RuntimeError):
            api_client.delete(f"/api/v1/videos/{video_id}")
    finally:
        deletion.unregister_delete_hook("qdrant")
    assert sql(resolver, "SELECT 1 FROM videos WHERE video_id = ?", video_id)
    assert api_client.delete(f"/api/v1/videos/{video_id}").status_code == 204


@pytest.mark.skipif(sys.platform != "win32", reason="an open file blocks a rename and a delete only on Windows")
def test_a_video_being_played_is_deleted_whole_and_the_open_file_goes_once_it_is_closed(
        api_client: TestClient, resolver: PathResolver, make_video: Callable[..., str]) -> None:
    """CODE-08: a player streaming the video holds playback.mp4 open. The old delete removed the other files, failed on
    the open one after five tries 0.3 s apart, returned 500 and left the video half on disk with its Ready badge."""
    video_id = make_video(status="ready")
    for folder in deletion.FOLDERS:
        path = resolver.physical(f"local-storage/{folder}/{video_id}")
        path.mkdir(parents=True, exist_ok=True)
        (path / "file.bin").write_bytes(b"x")
    playback = resolver.physical(f"local-storage/videos/{video_id}/playback.mp4")
    playback.write_bytes(b"\x00" * 1024)
    with playback.open("rb"):  # the player's stream
        assert api_client.delete(f"/api/v1/videos/{video_id}").status_code == 204
        assert not sql(resolver, "SELECT 1 FROM videos WHERE video_id = ?", video_id)  # gone from the library at once
        for folder in ("audio", "frames", "artifacts"):
            assert not resolver.physical(f"local-storage/{folder}/{video_id}").exists()
        left = resolver.physical(f"local-storage/videos/{video_id}")
        assert sorted(p.name for p in left.iterdir()) == [deletion.MARKER, "playback.mp4"]  # only the open file is left
        assert deletion.sweep_deleted(resolver) == 0  # still open: it stays, and so does its marker
        assert (left / deletion.MARKER).exists()
    assert deletion.sweep_deleted(resolver) == 1  # closed: the next delete or worker start removes it
    assert not left.exists()


def test_a_delete_whose_rows_cannot_go_puts_the_files_back(api_client: TestClient, resolver: PathResolver,
                                                          make_video: Callable[..., str]) -> None:
    video_id = make_video(status="ready")
    for folder in deletion.FOLDERS:
        path = resolver.physical(f"local-storage/{folder}/{video_id}")
        path.mkdir(parents=True, exist_ok=True)
        (path / "file.bin").write_bytes(folder.encode())
    with closing(connect(resolver.db_path)) as conn:
        conn.execute("CREATE TRIGGER keep_videos BEFORE DELETE ON videos BEGIN SELECT RAISE(ABORT, 'database is locked'); END")
        conn.commit()
    try:
        with pytest.raises(Exception, match="database is locked"):
            deletion.delete_video(resolver, video_id)
    finally:
        with closing(connect(resolver.db_path)) as conn:
            conn.execute("DROP TRIGGER keep_videos")
            conn.commit()
    assert sql(resolver, "SELECT 1 FROM videos WHERE video_id = ?", video_id)
    for folder in deletion.FOLDERS:  # whole again, so the delete can be repeated
        assert resolver.physical(f"local-storage/{folder}/{video_id}/file.bin").read_bytes() == folder.encode()
    deletion.delete_video(resolver, video_id)
    assert not any(resolver.physical(f"local-storage/{folder}/{video_id}").exists() for folder in deletion.FOLDERS)


def test_deleting_a_video_with_a_queued_job_cancels_the_job_first(api_client: TestClient, resolver: PathResolver, make_video: Callable[..., str], make_job: Callable[..., str]) -> None:
    video_id = make_video()
    make_job("ingest", video_id)
    assert api_client.delete(f"/api/v1/videos/{video_id}").status_code == 204
    assert not sql(resolver, "SELECT 1 FROM jobs")


# Actions --------------------------------------------------------------------------------------------------

def test_retry_resumes_a_failed_video_at_the_failed_stage(api_client: TestClient, resolver: PathResolver, make_video: Callable[..., str], make_job: Callable[..., str]) -> None:
    video_id = make_video(status="failed", last_error_code="E_PROBE_FAILED", last_error_message="bad")
    job_id = make_job("ingest", video_id, status="failed", current_stage="asr", attempt=1, error_code="E_PROBE_FAILED", error_message="bad")
    job = api_ok(api_client.post(f"/api/v1/videos/{video_id}/retry"), 202, "Job")
    assert job["job_id"] == job_id and job["status"] == "queued" and job["attempt"] == 2
    row = sql(resolver, "SELECT * FROM jobs WHERE job_id = ?", job_id)[0]
    assert row["from_stage"] == "asr" and row["error_code"] is None
    video = sql(resolver, "SELECT * FROM videos WHERE video_id = ?", video_id)[0]
    assert video["status"] == "queued" and video["last_error_code"] is None
    assert error_code(api_client.post(f"/api/v1/videos/{video_id}/retry"), 409) == "E_CONFLICT"  # no longer failed


def test_retry_of_a_ready_video_is_a_conflict(api_client: TestClient, make_video: Callable[..., str]) -> None:
    assert error_code(api_client.post(f"/api/v1/videos/{make_video(status='ready')}/retry"), 409) == "E_CONFLICT"
    assert error_code(api_client.post(f"/api/v1/videos/{uuid.uuid4()}/retry"), 404) == "E_NOT_FOUND"


def test_cancel_the_active_job(api_client: TestClient, resolver: PathResolver, make_video: Callable[..., str], make_job: Callable[..., str]) -> None:
    video_id = make_video(status="extracting")
    job_id = make_job("ingest", video_id, status="running", lease_owner="w", current_stage="probe")
    job = api_ok(api_client.post(f"/api/v1/videos/{video_id}/cancel"), 202, "Job")
    assert job["job_id"] == job_id and job["status"] == "cancelled" and job["error"]["code"] == "E_CANCELLED"
    video = sql(resolver, "SELECT * FROM videos WHERE video_id = ?", video_id)[0]
    assert video["status"] == "failed" and video["last_error_code"] == "E_CANCELLED"
    assert error_code(api_client.post(f"/api/v1/videos/{video_id}/cancel"), 409) == "E_CONFLICT"
    # A cancelled video can be retried.
    assert api_ok(api_client.post(f"/api/v1/videos/{video_id}/retry"), 202)["status"] == "queued"


def test_reprocess(api_client: TestClient, resolver: PathResolver, make_video: Callable[..., str], make_job: Callable[..., str]) -> None:
    video_id = make_video(status="ready")
    job = api_ok(api_client.post(f"/api/v1/videos/{video_id}/reprocess", json={"from_stage": "ocr"}), 202, "Job")
    assert job["job_type"] == "rerun_stage" and job["status"] == "queued"
    row = sql(resolver, "SELECT * FROM jobs WHERE job_id = ?", job["job_id"])[0]
    assert row["from_stage"] == "ocr" and row["video_id"] == video_id
    assert sql(resolver, "SELECT status FROM videos WHERE video_id = ?", video_id)[0]["status"] == "ready"  # stays playable
    assert error_code(api_client.post(f"/api/v1/videos/{video_id}/reprocess", json={"from_stage": "ocr"}), 409) == "E_CONFLICT"  # one at a time
    assert error_code(api_client.post(f"/api/v1/videos/{make_video(status='extracting')}/reprocess", json={"from_stage": "ocr"}), 409) == "E_CONFLICT"


@pytest.mark.parametrize("body", [{"from_stage": "download"}, {"from_stage": "nonsense"}, {}, {"from_stage": "ocr", "extra": 1}])
def test_reprocess_validates_the_stage(api_client: TestClient, make_video: Callable[..., str], body: dict[str, Any]) -> None:
    assert error_code(api_client.post(f"/api/v1/videos/{make_video(status='ready')}/reprocess", json=body), 422) == "E_VALIDATION"


def test_near_duplicate_decisions(api_client: TestClient, resolver: PathResolver, make_video: Callable[..., str], make_job: Callable[..., str]) -> None:
    near = {"near_duplicate": {"matched_video_id": str(uuid.uuid4()), "matched_title": "Other", "similarity": 0.97}}
    keep = make_video(status="extracting")
    make_job("ingest", keep, status="awaiting_input", params=json.dumps(near), current_stage="frame_candidates")
    summary = api_ok(api_client.post(f"/api/v1/videos/{keep}/near-duplicate", json={"decision": "keep_both"}), 200, "VideoSummary")
    assert summary["video_id"] == keep and summary["active_job"]["status"] == "queued"
    assert sql(resolver, "SELECT 1 FROM job_events WHERE event_type = 'input_received' AND video_id = ?", keep)

    skip = make_video(status="extracting")
    make_job("ingest", skip, status="awaiting_input", params=json.dumps(near))
    assert api_client.post(f"/api/v1/videos/{skip}/near-duplicate", json={"decision": "skip"}).status_code == 204
    assert not sql(resolver, "SELECT 1 FROM videos WHERE video_id = ?", skip)

    waiting = make_video(status="ready")
    assert error_code(api_client.post(f"/api/v1/videos/{waiting}/near-duplicate", json={"decision": "skip"}), 409) == "E_CONFLICT"
    assert error_code(api_client.post(f"/api/v1/videos/{waiting}/near-duplicate", json={"decision": "maybe"}), 422) == "E_VALIDATION"
    assert error_code(api_client.post(f"/api/v1/videos/{uuid.uuid4()}/near-duplicate", json={"decision": "skip"}), 404) == "E_NOT_FOUND"


# Jobs -----------------------------------------------------------------------------------------------------

def test_jobs_list_detail_and_cancel(api_client: TestClient, make_video: Callable[..., str], make_job: Callable[..., str], resolver: PathResolver) -> None:
    one, two = make_video(), make_video()
    first = make_job("ingest", one, status="succeeded", created_at="2026-01-01T00:00:01.000Z")
    second = make_job("ingest", two, status="queued", created_at="2026-01-01T00:00:02.000Z")
    third = make_job("rerun_stage", one, status="failed", created_at="2026-01-01T00:00:03.000Z", current_stage="asr", error_code="E_GPU_OOM", error_message="oom")
    page = api_ok(api_client.get("/api/v1/jobs"), definition="JobPage")
    assert [j["job_id"] for j in page["items"]] == [third, second, first]
    assert [j["job_id"] for j in api_ok(api_client.get("/api/v1/jobs", params={"status": "queued"}))["items"]] == [second]
    assert [j["job_id"] for j in api_ok(api_client.get("/api/v1/jobs", params={"video_id": one}))["items"]] == [third, first]
    p1 = api_ok(api_client.get("/api/v1/jobs", params={"limit": 2}))
    p2 = api_ok(api_client.get("/api/v1/jobs", params={"limit": 2, "cursor": p1["next_cursor"]}))
    assert [j["job_id"] for j in p1["items"] + p2["items"]] == [third, second, first] and p2["next_cursor"] is None
    assert error_code(api_client.get("/api/v1/jobs", params={"status": "bogus"}), 422) == "E_VALIDATION"
    assert error_code(api_client.get("/api/v1/jobs", params={"video_id": "x"}), 422) == "E_VALIDATION"

    detail = api_ok(api_client.get(f"/api/v1/jobs/{third}"), definition="JobDetail")
    assert detail["job"]["error"]["code"] == "E_GPU_OOM"
    assert error_code(api_client.get(f"/api/v1/jobs/{uuid.uuid4()}"), 404) == "E_NOT_FOUND"

    cancelled = api_ok(api_client.post(f"/api/v1/jobs/{second}/cancel"), 202, "Job")
    assert cancelled["status"] == "cancelled"
    assert error_code(api_client.post(f"/api/v1/jobs/{second}/cancel"), 409) == "E_CONFLICT"
    assert error_code(api_client.post(f"/api/v1/jobs/{first}/cancel"), 409) == "E_CONFLICT"  # already finished
    assert error_code(api_client.post(f"/api/v1/jobs/{uuid.uuid4()}/cancel"), 404) == "E_NOT_FOUND"


def test_job_detail_reports_stage_telemetry(api_client: TestClient, make_video: Callable[..., str], make_job: Callable[..., str], resolver: PathResolver) -> None:
    video_id = make_video()
    job_id = make_job("ingest", video_id, status="running", current_stage="asr")
    with closing(connect(resolver.db_path)) as conn:
        conn.execute("INSERT INTO job_stages (stage_run_id, job_id, video_id, stage, attempt, status, items_done, items_total, duration_ms, peak_vram_mb, gpu_temp_max_c, gpu_throttled, throttle_reasons)"
                     " VALUES ('r1', ?, ?, 'asr', 1, 'running', 5, 10, 2000, 9000, 77.5, 1, 'hw_slowdown')", (job_id, video_id))
    detail = api_ok(api_client.get(f"/api/v1/jobs/{job_id}"), definition="JobDetail")
    asr = next(s for s in detail["stages"] if s["stage"] == "asr")
    assert asr["peak_vram_mb"] == 9000 and asr["gpu_temp_max_c"] == 77.5 and asr["gpu_throttled"] is True
    assert (asr["items_done"], asr["items_total"]) == (5, 10) and asr["reused"] is False


# GPU ------------------------------------------------------------------------------------------------------

class FakeSampler:
    def __init__(self, sample: GpuSample | None) -> None:
        self._sample = sample

    def sample(self) -> GpuSample | None:
        return self._sample


def test_gpu_status(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from wele import system
    from wele.api import library_routes

    monkeypatch.setattr(library_routes, "read_gpu_info", lambda: system.GpuInfo("NVIDIA GeForce RTX 5070 Ti Laptop GPU", "580.00", 12227, "12.0", "13.0"))
    api_client.app.state.wele.sampler = FakeSampler(GpuSample(4096, 12227, 71.0, ("sw_power_cap", "hw_slowdown"), True))  # type: ignore[attr-defined]
    status = api_ok(api_client.get("/api/v1/system/gpu"), definition="GpuStatus")
    assert status["name"].startswith("NVIDIA") and status["vram_total_mb"] == 12227 and status["vram_used_mb"] == 4096
    assert status["throttled"] is True and status["throttle_reasons"] == ["sw_power_cap", "hw_slowdown"]
    assert status["lease"] == {"holder_kind": None, "purpose": None, "since": None, "waiting": 0}


def test_gpu_status_without_a_gpu_is_503(api_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from wele.api import library_routes

    monkeypatch.setattr(library_routes, "read_gpu_info", lambda: None)
    api_client.app.state.wele.sampler = FakeSampler(None)  # type: ignore[attr-defined]
    response = api_client.get("/api/v1/system/gpu")
    assert error_code(response, 503) == "E_SERVICE_UNAVAILABLE" and response.json()["error"]["details"] == {"service": "gpu"}
