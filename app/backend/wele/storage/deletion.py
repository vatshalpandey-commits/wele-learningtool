"""Deleting a video and everything built from it (ASSET_STORAGE_LAYOUT "Lifecycle and cleanup", WF-08 section 1).

    1. cancel the video's active jobs and wait for the worker to let go of its files
    2. run the delete hooks: the vector module registers one that deletes the video's Qdrant points
    3. move the folders under videos/, audio/, frames/ and artifacts/ aside, into ``tmp/`` (a rename: instant)
    4. delete the SQLite rows (the foreign keys cascade to stages, artifacts, segments, ...)
    5. remove the folders that were moved aside

The rows go after the folders are moved, and a failure there moves them back: a delete that fails leaves the video
whole in the library, and can be run again (CODE-08). A folder that cannot be moved because a file in it is open (a
player streaming the video) stays where it is with a ``.deleted`` marker: everything else in it goes now, and the open
files go once they are closed, at the next delete or when the worker starts (:func:`sweep_deleted`).
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from wele import jobs as job_states
from wele.errors import WeleError
from wele.storage.db import connect, transaction
from wele.storage.paths import PathResolver

log = logging.getLogger("wele.storage")

DeleteHook = Callable[[str], None]
_hooks: dict[str, DeleteHook] = {}
_lock = threading.Lock()

FOLDERS = ("videos", "audio", "frames", "artifacts")
MARKER = ".deleted"  # in a folder whose video is gone but some of whose files were still open


def register_delete_hook(name: str, hook: DeleteHook) -> None:
    """Add a step that runs, with the ``video_id``, before the files and rows are deleted. Registering a name again
    replaces the hook (the vector module registers ``"qdrant"``)."""
    with _lock:
        _hooks[name] = hook


def unregister_delete_hook(name: str) -> None:
    with _lock:
        _hooks.pop(name, None)


def delete_hooks() -> list[str]:
    with _lock:
        return list(_hooks)


def _remove_all_but_open(folder: Path) -> bool:
    """Delete what can be deleted in ``folder``. True when the folder is gone; otherwise it is marked for later."""
    for path in sorted(folder.rglob("*"), key=lambda p: len(p.parts), reverse=True):  # deepest first
        if path.parent == folder and path.name == MARKER:
            continue
        try:
            if path.is_dir() and not path.is_symlink():
                path.rmdir()
            else:
                path.unlink()
        except OSError:
            continue  # open in another program: it goes once it is closed
    if any(p.name != MARKER for p in folder.iterdir()):
        (folder / MARKER).touch()
        return False
    shutil.rmtree(folder, ignore_errors=True)
    return not folder.exists()


def sweep_deleted(resolver: PathResolver) -> int:
    """Remove what is left of deleted videos whose files were open at the time. Returns how many folders went."""
    removed = 0
    for name in FOLDERS:
        root = resolver.physical(f"local-storage/{name}")
        if not root.is_dir():
            continue
        for marker in root.glob(f"*/{MARKER}"):
            try:
                if _remove_all_but_open(marker.parent):
                    removed += 1
            except OSError:
                log.warning("Could not remove what is left of the deleted video in %s yet", marker.parent)
    return removed


def delete_video(resolver: PathResolver, video_id: str, *, wait_s: float = 15.0) -> None:
    with closing(connect(resolver.db_path)) as conn:
        if conn.execute("SELECT 1 FROM videos WHERE video_id = ?", (video_id,)).fetchone() is None:
            raise WeleError("E_NOT_FOUND", f"No video {video_id}")
        with transaction(conn):
            active = conn.execute("SELECT job_id, status FROM jobs WHERE video_id = ? AND status IN ('queued', 'running', 'awaiting_input')",
                                  (video_id,)).fetchall()
            for job in active:
                job_states.cancel_job(conn, job["job_id"])
        if any(job["status"] == "running" for job in active):
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline:  # the worker stops at its next boundary and closes its files
                if not conn.execute("SELECT 1 FROM job_stages WHERE video_id = ? AND status = 'running'", (video_id,)).fetchone():
                    break
                time.sleep(0.2)
    with _lock:
        hooks = list(_hooks.items())
    for name, hook in hooks:
        log.info("Delete %s: running the %s hook", video_id, name)
        hook(video_id)
    trash = resolver.tmp_dir / f"deleted-{video_id}-{uuid.uuid4().hex[:8]}"  # the worker empties tmp/ when it starts
    moved: list[tuple[Path, Path]] = []
    stuck: list[Path] = []
    for folder in FOLDERS:
        live = resolver.physical(f"local-storage/{folder}/{video_id}")
        if not live.exists():
            continue
        try:
            trash.mkdir(parents=True, exist_ok=True)
            os.replace(live, trash / folder)
            moved.append((live, trash / folder))
        except OSError:
            stuck.append(live)  # a file in it is open (a player streaming the video)
    try:
        with closing(connect(resolver.db_path)) as conn, transaction(conn):
            conn.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))
    except BaseException:
        for live, aside in reversed(moved):  # the video stays whole in the library
            os.replace(aside, live)
        shutil.rmtree(trash, ignore_errors=True)
        raise
    log.info("Deleted video %s", video_id)
    shutil.rmtree(trash, ignore_errors=True)
    for live in stuck:
        if not _remove_all_but_open(live):
            log.warning("Video %s is deleted, but files in %s are still open; they are removed once they are closed",
                        video_id, live)
    sweep_deleted(resolver)
