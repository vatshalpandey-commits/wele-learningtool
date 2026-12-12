"""The watch folder (I18) and the sweepers."""

from __future__ import annotations

import os
import shutil
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from wele.api.background import sweep_once
from wele.api.state import ApiState
from wele.config import Settings
from wele.errors import WeleError
from wele.storage.db import connect
from wele.storage.intakes import IntakeService
from wele.storage.paths import PathResolver
from wele.timeutil import to_iso, utc_now
from wele.watch import WatchFolder, check_watch_folder


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def drop(tmp_path: Path) -> Path:
    folder = tmp_path / "drop"
    folder.mkdir()
    return folder


@pytest.fixture
def intakes(settings: Settings, storage: PathResolver) -> IntakeService:
    return IntakeService(settings, storage)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def watcher(intakes: IntakeService, storage: PathResolver, drop: Path, clock: Clock) -> WatchFolder:
    return WatchFolder(intakes, lambda: str(drop), resolver=storage, stable_for_s=10.0, clock=clock)


def sql(storage: PathResolver, query: str, *params: object) -> list[sqlite3.Row]:
    with closing(connect(storage.db_path)) as conn:
        return conn.execute(query, params).fetchall()


def names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.is_file())


def settle(watcher: WatchFolder, clock: Clock):  # type: ignore[no-untyped-def]
    """Two scans 11 s apart: the first sees the file, the second finds it stable."""
    watcher.scan_once()
    clock.advance(11)
    return watcher.scan_once()


# The folder setting ---------------------------------------------------------------------------------------

def test_a_good_folder_gets_its_subfolders(storage: PathResolver, drop: Path) -> None:
    assert check_watch_folder(str(drop), storage) == Path(os.path.realpath(drop))
    assert all((drop / name).is_dir() for name in ("added", "duplicates", "failed"))


@pytest.mark.parametrize(("make", "message"), [
    (lambda tmp: "", "Choose a folder"),
    (lambda tmp: "relative\\folder", "full path"),
    (lambda tmp: str(tmp / "missing"), "does not exist"),
    (lambda tmp: str(tmp / "a-file.txt"), "does not exist"),
    (lambda tmp: str(tmp / "OneDrive" / "Drop"), "inside OneDrive"),
    (lambda tmp: str(tmp / "OneDrive - Personal" / "Drop"), "inside OneDrive"),
])
def test_bad_folders_are_refused_in_plain_words(storage: PathResolver, tmp_path: Path, make: Callable[[Path], str], message: str) -> None:
    (tmp_path / "a-file.txt").write_text("x")
    (tmp_path / "OneDrive" / "Drop").mkdir(parents=True)
    (tmp_path / "OneDrive - Personal" / "Drop").mkdir(parents=True)
    with pytest.raises(ValueError, match=message):
        check_watch_folder(make(tmp_path), storage)


def test_the_folder_may_not_hold_or_sit_in_the_data_folder(storage: PathResolver) -> None:
    for folder in (storage.data_root, storage.data_root / "videos", storage.data_root.parent):
        folder.mkdir(parents=True, exist_ok=True)
        with pytest.raises(ValueError, match="data folder"):
            check_watch_folder(str(folder), storage)


def test_settings_patch_validates_the_watch_folder(api_client: TestClient, drop: Path, tmp_path: Path) -> None:
    ok = api_client.patch("/api/v1/settings", json={"watch_folder": str(drop)})
    assert ok.status_code == 200 and ok.json()["watch_folder"] == str(drop)
    assert (drop / "added").is_dir()
    bad = api_client.patch("/api/v1/settings", json={"watch_folder": str(tmp_path / "nope")})
    assert bad.status_code == 422 and "does not exist" in bad.json()["error"]["message"]
    assert api_client.get("/api/v1/settings").json()["watch_folder"] == str(drop)  # unchanged
    assert api_client.patch("/api/v1/settings", json={"watch_folder": None}).json()["watch_folder"] is None


# Scanning -------------------------------------------------------------------------------------------------

def test_a_file_copied_in_slowly_is_picked_up_only_once_it_is_complete(
    watcher: WatchFolder, clock: Clock, drop: Path, storage: PathResolver,
) -> None:
    slow = drop / "slow.mp4"
    with open(slow, "wb") as handle:
        for _ in range(4):  # the copy is going on: the size changes between scans
            handle.write(b"x" * 100_000)
            handle.flush()
            assert watcher.scan_once().pending == 1
            clock.advance(8)  # more than half the stability time each, but the size keeps changing
    assert slow.exists() and not sql(storage, "SELECT 1 FROM videos")
    assert watcher.scan_once().pending == 1 and slow.exists()  # 8 s since the last change: not yet
    clock.advance(1)
    assert watcher.scan_once().pending == 1 and slow.exists()  # 9 s: still not
    clock.advance(2)
    result = watcher.scan_once()
    assert result.added == ["slow.mp4"] and not slow.exists()
    assert names(drop / "added") == ["slow.mp4"]
    video = sql(storage, "SELECT * FROM videos")[0]
    assert video["source_type"] == "upload" and video["size_bytes"] == 400_000 and video["title"] == "slow"
    assert storage.physical(video["original_path"]).stat().st_size == 400_000
    job = sql(storage, "SELECT * FROM jobs WHERE job_type = 'ingest'")[0]
    assert job["video_id"] == video["video_id"] and job["status"] == "queued"
    intake = sql(storage, "SELECT * FROM intakes")[0]
    assert intake["source_type"] == "watch_folder" and intake["state"] == "registered"


def test_a_duplicate_goes_to_duplicates_and_creates_no_job(watcher: WatchFolder, clock: Clock, drop: Path, storage: PathResolver) -> None:
    (drop / "first.mp4").write_bytes(b"the same bytes" * 1000)
    assert settle(watcher, clock).added == ["first.mp4"]
    (drop / "second copy.mp4").write_bytes(b"the same bytes" * 1000)
    result = settle(watcher, clock)
    assert result.duplicates == ["second copy.mp4"] and names(drop / "duplicates") == ["second copy.mp4"]
    assert len(sql(storage, "SELECT 1 FROM videos")) == 1 and len(sql(storage, "SELECT 1 FROM jobs WHERE job_type = 'ingest'")) == 1
    assert sql(storage, "SELECT state FROM intakes ORDER BY created_at DESC")[0]["state"] == "duplicate"


def test_a_duplicate_of_an_upload_is_found_too(watcher: WatchFolder, clock: Clock, drop: Path, storage: PathResolver, intakes: IntakeService) -> None:
    data = b"uploaded earlier" * 500
    intake = intakes.create(source_type="upload", filename="up.mp4", size_bytes=len(data), mime_type=None)
    intakes.append_chunk(intake["intake_id"], 0, data)
    intakes.complete(intake["intake_id"])
    (drop / "same.mp4").write_bytes(data)
    assert settle(watcher, clock).duplicates == ["same.mp4"]
    assert len(sql(storage, "SELECT 1 FROM videos")) == 1


def test_files_that_are_not_videos_or_not_finished_downloads_are_left_alone(watcher: WatchFolder, clock: Clock, drop: Path, storage: PathResolver) -> None:
    for name in ("notes.txt", "movie.mp4.part", "movie.crdownload", "~$lock.mp4", ".hidden.mp4", "archive.zip", "x.mp4.tmp"):
        (drop / name).write_bytes(b"data")
    (drop / "folder.mp4").mkdir()
    result = settle(watcher, clock)
    assert result.pending == 0 and not result.added and not result.failed
    assert len(names(drop)) == 7 and not sql(storage, "SELECT 1 FROM intakes")


def test_an_empty_file_waits(watcher: WatchFolder, clock: Clock, drop: Path) -> None:
    (drop / "empty.mp4").write_bytes(b"")
    assert settle(watcher, clock).pending == 1 and (drop / "empty.mp4").exists()


def test_the_three_parallel_intakes_are_shared_with_uploads(
    watcher: WatchFolder, clock: Clock, drop: Path, storage: PathResolver, intakes: IntakeService,
) -> None:
    open_ids = [intakes.create(source_type="upload", filename=f"u{i}.mp4", size_bytes=1000, mime_type=None)["intake_id"] for i in range(3)]
    (drop / "waiting.mp4").write_bytes(b"w" * 5000)
    result = settle(watcher, clock)
    assert result.waiting == 1 and not result.added and (drop / "waiting.mp4").exists()
    intakes.abort(open_ids[0])  # an upload ended: a slot is free
    assert watcher.scan_once().added == ["waiting.mp4"]


def test_a_watch_folder_copy_counts_toward_the_limit_while_it_runs(
    watcher: WatchFolder, clock: Clock, drop: Path, intakes: IntakeService, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (drop / "big.mp4").write_bytes(b"b" * 3000)
    seen: list[int] = []
    original = intakes.append_chunk

    def spy(intake_id: str, offset: int, data: bytes) -> int:
        seen.append(intakes.count_active())
        return original(intake_id, offset, data)

    monkeypatch.setattr(intakes, "append_chunk", spy)
    settle(watcher, clock)
    assert seen == [1]  # the copy itself is one of the three


def test_a_file_that_changes_while_it_is_copied_is_not_registered(
    watcher: WatchFolder, clock: Clock, drop: Path, storage: PathResolver, intakes: IntakeService, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = drop / "growing.mp4"
    target.write_bytes(b"g" * 3000)
    original = intakes.append_chunk

    def grow(intake_id: str, offset: int, data: bytes) -> int:
        with open(target, "ab") as handle:  # somebody is still writing
            handle.write(b"more")
        return original(intake_id, offset, data)

    monkeypatch.setattr(intakes, "append_chunk", grow)
    result = settle(watcher, clock)
    assert not result.added and target.exists() and not sql(storage, "SELECT 1 FROM videos")
    assert sql(storage, "SELECT state FROM intakes")[0]["state"] == "aborted"
    monkeypatch.undo()
    assert settle(watcher, clock).added == ["growing.mp4"]  # looked at again, and now it is stable


def test_a_failure_moves_the_file_to_failed_with_a_reason(
    watcher: WatchFolder, clock: Clock, drop: Path, intakes: IntakeService, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (drop / "big.mp4").write_bytes(b"b" * 3000)

    def refuse(**_: object) -> dict[str, object]:
        raise WeleError("E_DISK_FULL", "Not enough free disk space for this file (2.5 times its size is needed)")

    monkeypatch.setattr(intakes, "create", refuse)
    result = settle(watcher, clock)
    assert result.failed == ["big.mp4"] and names(drop / "failed") == ["big.mp4", "big.mp4.reason.txt"]
    reason = (drop / "failed" / "big.mp4.reason.txt").read_text(encoding="utf-8")
    assert reason.startswith("E_DISK_FULL: Not enough free disk space")


def test_a_name_that_is_already_taken_in_added_is_not_overwritten(watcher: WatchFolder, clock: Clock, drop: Path) -> None:
    (drop / "added").mkdir()
    (drop / "added" / "lecture.mp4").write_bytes(b"older")
    (drop / "lecture.mp4").write_bytes(b"newer" * 100)
    assert settle(watcher, clock).added == ["lecture.mp4"]
    assert names(drop / "added") == ["lecture (1).mp4", "lecture.mp4"] and (drop / "added" / "lecture.mp4").read_bytes() == b"older"


def test_nothing_happens_without_a_valid_folder(intakes: IntakeService, storage: PathResolver, clock: Clock, tmp_path: Path) -> None:
    assert WatchFolder(intakes, lambda: None, resolver=storage, clock=clock).scan_once().pending == 0
    assert WatchFolder(intakes, lambda: str(tmp_path / "gone"), resolver=storage, clock=clock).scan_once().pending == 0


def test_the_background_thread_picks_a_file_up_by_itself(intakes: IntakeService, storage: PathResolver, drop: Path) -> None:
    watcher = WatchFolder(intakes, lambda: str(drop), resolver=storage, stable_for_s=0.4, rescan_s=0.5)
    watcher.start()
    try:
        (drop / "auto.mp4").write_bytes(b"a" * 20_000)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and not (drop / "added" / "auto.mp4").exists():
            time.sleep(0.1)
    finally:
        watcher.stop()
    assert (drop / "added" / "auto.mp4").exists() and not (drop / "auto.mp4").exists()
    assert len(sql(storage, "SELECT 1 FROM videos")) == 1


# Sweepers -------------------------------------------------------------------------------------------------

def test_the_sweepers(settings: Settings, storage: PathResolver, intakes: IntakeService, db: sqlite3.Connection) -> None:
    from wele.offline_guard import OfflineGuard

    state = ApiState(settings=settings, resolver=storage, guard=OfflineGuard(enabled=True, db_path=storage.db_path), intakes=intakes)
    old = to_iso(utc_now() - timedelta(days=91))
    new = to_iso(utc_now() - timedelta(days=89))
    for created in (old, new):
        db.execute("INSERT INTO job_events (level, event_type, message, data, created_at) VALUES ('info', 'stage_progress', 'x', '{}', ?)", (created,))
    stale = intakes.create(source_type="upload", filename="old.mp4", size_bytes=10, mime_type=None)["intake_id"]
    live = intakes.create(source_type="upload", filename="live.mp4", size_bytes=10, mime_type=None)["intake_id"]
    db.execute("UPDATE intakes SET expires_at = ? WHERE intake_id = ?", (to_iso(utc_now() - timedelta(hours=1)), stale))
    staging = storage.physical("local-storage/staging")
    orphan, young = staging / "orphan", staging / "young-orphan"
    orphan.mkdir()
    young.mkdir()
    (orphan / "incoming.part").write_bytes(b"x")
    long_ago = time.time() - 25 * 3600
    os.utime(orphan, (long_ago, long_ago))

    counts = sweep_once(state)

    assert {k: counts[k] for k in ("intakes_expired", "events_removed", "staging_removed")} == {"intakes_expired": 1, "events_removed": 1, "staging_removed": 1}
    assert [r["created_at"] for r in sql(storage, "SELECT created_at FROM job_events")] == [new]
    assert sql(storage, "SELECT state FROM intakes WHERE intake_id = ?", stale)[0]["state"] == "expired"
    assert not storage.physical(f"local-storage/staging/{stale}").exists()
    assert sql(storage, "SELECT state FROM intakes WHERE intake_id = ?", live)[0]["state"] == "receiving"
    assert storage.physical(f"local-storage/staging/{live}").exists() and young.exists() and not orphan.exists()
    assert not any(sweep_once(state).values())  # nothing left to sweep, including the retention rules (ADR-0024)
    assert shutil is not None
