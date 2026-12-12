"""Duplicate check and registration of a staged file (WF-01 section 1c, AC-8, AC-9).

All the database work is one SQLite transaction:

* SHA-256 (or YouTube ID) already in ``videos``: the intake becomes ``duplicate`` and is linked to the
  existing video, the staged file is deleted, a ``duplicate_detected`` event is emitted. No job, no GPU.
* New file: ``video_id`` = UUIDv5 of the SHA-256; the file is renamed (atomically, same volume) from
  ``staging/<intake>/incoming.part`` to ``videos/<video_id>/source.<ext>``; the ``videos`` row (queued), an
  ``ingest`` job and the registered intake are written; the first ``manifest.json`` follows.
* If the commit fails the file moves back to staging and the intake is marked ``failed``.

Registration reads no file contents, so it takes milliseconds whatever the file size (target: under 2 s
after the last chunk).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sqlite3
import uuid
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from wele.errors import WeleError
from wele.ids import video_id_for
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect, transaction
from wele.storage.paths import PathResolver
from wele.timeutil import utc_now_iso
from wele.worker.events import emit_event

log = logging.getLogger("wele.registration")

ALLOWED_EXTENSIONS = frozenset({"mp4", "m4v", "mkv", "mov", "webm", "avi", "wmv", "flv", "mpg", "mpeg", "ts", "m2ts", "3gp"})
BUNDLE_EXTENSION = "welepack"
TITLE_MAX = 200


def clean_filename(filename: str) -> str:
    """The name only: no folders, whichever slash the browser used."""
    return PureWindowsPath(PurePosixPath(filename).name).name.strip()


def extension_of(filename: str) -> str:
    suffix = Path(clean_filename(filename)).suffix.lower().lstrip(".")
    return suffix if re.fullmatch(r"[a-z0-9]{1,8}", suffix) else ""


def check_video_extension(filename: str) -> str:
    ext = extension_of(filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise WeleError("E_UNSUPPORTED_FILE", f"Files of this type are not accepted: {extension_of(filename) or 'no extension'}",
                        details={"accepted": sorted(ALLOWED_EXTENSIONS)})
    return ext


def title_from_filename(filename: str) -> str:
    stem = Path(clean_filename(filename)).stem.strip() or "Untitled"
    return stem[:TITLE_MAX]


@dataclass(frozen=True)
class Registered:
    video_id: str
    job_id: str | None  # None for a duplicate
    duplicate_of: str | None  # the existing video's ID when the file or YouTube ID was already in the library
    duplicate_by: str | None = None  # "sha256" or "youtube_id"


def register_staged_file(
    resolver: PathResolver,
    *,
    intake_id: str,
    sha256: str,
    size_bytes: int,
    filename: str,
    source_type: str,  # upload | youtube | watch_folder (stored as upload: the library only knows upload and youtube)
    staging_file: Path,
    title: str | None = None,
    source_url: str | None = None,
    youtube_id: str | None = None,
) -> Registered:
    ext = check_video_extension(filename)
    video_id = video_id_for(sha256)
    library_source = "youtube" if source_type == "youtube" else "upload"
    logical = f"local-storage/videos/{video_id}/source.{ext}"
    dest = resolver.physical(logical)
    now = utc_now_iso()
    moved = False
    try:
        with closing(connect(resolver.db_path)) as conn, transaction(conn):
            existing = conn.execute("SELECT video_id FROM videos WHERE sha256 = ?", (sha256,)).fetchone()
            by = "sha256"
            if existing is None and youtube_id:
                existing = conn.execute("SELECT video_id FROM videos WHERE youtube_id = ?", (youtube_id,)).fetchone()
                by = "youtube_id"
            if existing is not None:
                conn.execute("UPDATE intakes SET state = 'duplicate', video_id = ?, sha256 = ?, updated_at = ? WHERE intake_id = ?",
                             (existing["video_id"], sha256, now, intake_id))
                emit_event(conn, "duplicate_detected", "This video is already in the library", video_id=existing["video_id"],
                           intake_id=intake_id, data={"existing_video_id": existing["video_id"], "by": by})
                result = Registered(existing["video_id"], None, existing["video_id"], by)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging_file, dest)  # atomic: staging and videos/ are on the same volume
                moved = True
                job_id = str(uuid.uuid4())
                conn.execute(
                    "INSERT INTO videos (video_id, sha256, source_type, original_filename, title, source_url, youtube_id, size_bytes,"
                    " original_path, status, progress, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', 0, ?, ?)",
                    (video_id, sha256, library_source, clean_filename(filename), (title or title_from_filename(filename))[:TITLE_MAX],
                     source_url, youtube_id, size_bytes, logical, now, now))
                conn.execute("INSERT INTO jobs (job_id, job_type, video_id, status, params, created_at) VALUES (?, 'ingest', ?, 'queued', '{}', ?)",
                             (job_id, video_id, now))
                conn.execute("UPDATE intakes SET state = 'registered', video_id = ?, sha256 = ?, updated_at = ? WHERE intake_id = ?",
                             (video_id, sha256, now, intake_id))
                emit_event(conn, "status_changed", "Video registered", video_id=video_id, job_id=job_id, intake_id=intake_id,
                           data={"scope": "video", "old": None, "new": "queued", "progress": 0.0, "job_type": "ingest"})
                result = Registered(video_id, job_id, None)
    except Exception as error:
        if moved and dest.exists():
            staging_file.parent.mkdir(parents=True, exist_ok=True)
            os.replace(dest, staging_file)  # put the file back, as WF-01 1c step 3 says
        _mark_failed(resolver, intake_id, f"E_INTERNAL: registration failed: {error}")
        raise
    if result.duplicate_of is not None:
        shutil.rmtree(staging_file.parent, ignore_errors=True)  # the duplicate bytes are not kept
    else:
        shutil.rmtree(staging_file.parent, ignore_errors=True)  # the file moved out; drop its folder
        try:
            ArtifactStore(resolver).write_manifest(video_id)
        except Exception:  # the manifest is rebuilt by the next artifact write; the registration stands
            log.exception("Could not write the first manifest of %s", video_id)
    return result


def _mark_failed(resolver: PathResolver, intake_id: str, message: str) -> None:
    try:
        with closing(connect(resolver.db_path)) as conn:
            conn.execute("UPDATE intakes SET state = 'failed', error_message = ?, updated_at = ? WHERE intake_id = ?",
                         (message[:500], utc_now_iso(), intake_id))
    except sqlite3.Error:
        log.exception("Could not mark intake %s failed", intake_id)


__all__ = ["ALLOWED_EXTENSIONS", "Registered", "check_video_extension", "clean_filename", "extension_of",
           "register_staged_file", "title_from_filename"]
