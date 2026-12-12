"""Intakes: chunked, resumable uploads and YouTube fetches before registration (WF-01 section 1, AC-2).

    create -> receiving -> (chunks, in order, each with its byte offset) -> complete -> verifying
           -> registered | duplicate          abort -> aborted        24 h without progress -> expired

The SHA-256 is computed incrementally while the bytes arrive and kept in memory. If the API restarted
mid-upload that state is gone, and the whole staged file is hashed again when the upload completes.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import shutil
import sqlite3
import threading
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from wele.config import Settings
from wele.errors import WeleError
from wele.storage.db import connect, transaction
from wele.storage.paths import PathResolver
from wele.storage.registration import (
    BUNDLE_EXTENSION,
    Registered,
    check_video_extension,
    clean_filename,
    extension_of,
    register_staged_file,
    title_from_filename,
)
from wele.timeutil import iso_after, to_iso, utc_now, utc_now_iso

log = logging.getLogger("wele.intakes")

CHUNK_SIZE = 16 * 1024 * 1024
EXPIRY_HOURS = 24
DISK_FACTOR = 2.5  # free space needed: 2.5 x the file size
REHASH_BLOCK = 8 * 1024 * 1024
ACTIVE_STATES = ("receiving", "downloading", "verifying")
# Uploads that are open at once (receiving or verifying). Paused uploads count, so this is well above the three that
# run in parallel; it stops a looping client from filling staging/ with folders.
MAX_OPEN_INTAKES = 32


def encode_error(code: str, message: str) -> str:
    return f"{code}: {message}"


def decode_error(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    code, _, message = text.partition(": ")
    if code.startswith("E_") and message:
        return {"code": code, "message": message}
    return {"code": "E_INTERNAL", "message": text}


def encode_cursor(created_at: str, key: str) -> str:
    return base64.urlsafe_b64encode(json.dumps([created_at, key]).encode()).decode()


def decode_cursor(cursor: str | None) -> tuple[str, str] | None:
    if not cursor:
        return None
    try:
        created_at, key = json.loads(base64.urlsafe_b64decode(cursor.encode()))
        return str(created_at), str(key)
    except (ValueError, TypeError):
        raise WeleError("E_VALIDATION", "cursor is not valid", details={"errors": [{"loc": ["cursor"], "msg": "not a valid cursor"}]}) from None


@dataclass(frozen=True)
class Completion:
    intake_id: str
    state: str  # registered | duplicate | importing
    registered: Registered | None
    job_id: str | None


class IntakeService:
    def __init__(self, settings: Settings, resolver: PathResolver) -> None:
        self.settings, self.resolver = settings, resolver
        self._lock = threading.Lock()
        self._hashers: dict[str, tuple[Any, int]] = {}  # intake_id -> (sha256 state, bytes hashed)
        self._intake_locks: dict[str, threading.Lock] = {}

    # Helpers --------------------------------------------------------------------------------------------
    def _conn(self) -> closing[sqlite3.Connection]:
        return closing(connect(self.resolver.db_path))

    def _lock_for(self, intake_id: str) -> threading.Lock:
        with self._lock:
            return self._intake_locks.setdefault(intake_id, threading.Lock())

    def _staging(self, intake_id: str) -> Any:
        return self.resolver.physical(f"local-storage/staging/{intake_id}/incoming.part")

    def _row(self, conn: sqlite3.Connection, intake_id: str) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM intakes WHERE intake_id = ?", (intake_id,)).fetchone()
        if row is None:
            raise WeleError("E_NOT_FOUND", f"No intake {intake_id}")
        return row  # type: ignore[no-any-return]

    def count_active(self, conn: sqlite3.Connection | None = None) -> int:
        """Uploads and watch-folder copies in progress (they share the limit of 3 in parallel)."""
        sql = "SELECT COUNT(*) FROM intakes WHERE state IN ('receiving', 'verifying') AND source_type IN ('upload', 'watch_folder', 'bundle')"
        if conn is not None:
            return int(conn.execute(sql).fetchone()[0])
        with self._conn() as own:
            return int(own.execute(sql).fetchone()[0])

    # Create ---------------------------------------------------------------------------------------------
    def create(self, *, source_type: str, filename: str, size_bytes: int, mime_type: str | None) -> dict[str, Any]:
        name = clean_filename(filename)
        if not name:
            raise WeleError("E_VALIDATION", "filename is empty", details={"errors": [{"loc": ["filename"], "msg": "must not be empty"}]})
        if source_type == "bundle":
            if extension_of(name) != BUNDLE_EXTENSION:
                raise WeleError("E_UNSUPPORTED_FILE", "A bundle must be a .welepack file")
        else:
            check_video_extension(name)
        free = shutil.disk_usage(self._existing_root()).free
        if free < DISK_FACTOR * size_bytes:
            raise WeleError("E_DISK_FULL", "Not enough free disk space for this file (2.5 times its size is needed)",
                            details={"free_bytes": free, "needed_bytes": int(DISK_FACTOR * size_bytes)})
        intake_id = str(uuid.uuid4())
        now = utc_now_iso()
        with self._conn() as conn:
            with transaction(conn):  # count and insert under one write lock, so two requests cannot both pass the limit
                open_now = self.count_active(conn)
                if open_now >= MAX_OPEN_INTAKES and source_type != "watch_folder":  # the watch folder has its own limit
                    raise WeleError("E_CONFLICT", f"{open_now} uploads are already open. Finish or cancel some of them first.",
                                    details={"open_intakes": open_now, "limit": MAX_OPEN_INTAKES})
                conn.execute(
                    "INSERT INTO intakes (intake_id, source_type, original_filename, declared_size_bytes, mime_type, chunk_size_bytes,"
                    " bytes_received, staging_path, state, created_at, updated_at, expires_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, 0, ?, 'receiving', ?, ?, ?)",
                    (intake_id, source_type, name, size_bytes, mime_type, CHUNK_SIZE,
                     f"local-storage/staging/{intake_id}/incoming.part", now, now, iso_after(EXPIRY_HOURS * 3600)))
            staging = self._staging(intake_id)  # after the row: a refused request leaves nothing on disk
            staging.parent.mkdir(parents=True, exist_ok=True)
            staging.touch()
            return self.to_api(conn, self._row(conn, intake_id))

    def _existing_root(self) -> Any:
        probe = self.resolver.data_root
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        return probe

    # Chunks ---------------------------------------------------------------------------------------------
    def append_chunk(self, intake_id: str, offset: int, data: bytes) -> int:
        """Append one chunk at ``offset``. Returns ``bytes_received``."""
        with self._lock_for(intake_id), self._conn() as conn:
            row = self._row(conn, intake_id)
            if row["state"] != "receiving":
                raise WeleError("E_CONFLICT", f"This upload is {row['state']}; chunks are only accepted while receiving")
            received = row["bytes_received"]
            if offset != received:
                raise WeleError("E_OFFSET_MISMATCH", f"The chunk starts at {offset} but {received} bytes were received so far",
                                details={"expected_offset": received})
            if len(data) > row["chunk_size_bytes"]:
                raise WeleError("E_PAYLOAD_TOO_LARGE", "The chunk is larger than chunk_size_bytes",
                                details={"chunk_size_bytes": row["chunk_size_bytes"]})
            if received + len(data) > row["declared_size_bytes"]:
                raise WeleError("E_PAYLOAD_TOO_LARGE", "More bytes than the declared size",
                                details={"declared_size_bytes": row["declared_size_bytes"]})
            path = self._staging(intake_id)
            if path.stat().st_size != received:  # a crash between the write and the database update
                with open(path, "r+b") as handle:
                    handle.truncate(received)
            with open(path, "ab") as handle:
                handle.write(data)
            self._feed_hash(intake_id, offset, data)
            received += len(data)
            now = utc_now()
            conn.execute("UPDATE intakes SET bytes_received = ?, updated_at = ?, expires_at = ? WHERE intake_id = ?",
                         (received, to_iso(now), to_iso(now + timedelta(hours=EXPIRY_HOURS)), intake_id))
            return received  # type: ignore[no-any-return]

    def _feed_hash(self, intake_id: str, offset: int, data: bytes) -> None:
        with self._lock:
            state = self._hashers.get(intake_id)
            if offset == 0:
                state = (hashlib.sha256(), 0)
            if state is None or state[1] != offset:
                self._hashers.pop(intake_id, None)  # lost (API restart): the file is hashed again at completion
                return
            state[0].update(data)
            self._hashers[intake_id] = (state[0], offset + len(data))

    # Read -----------------------------------------------------------------------------------------------
    def get(self, intake_id: str) -> dict[str, Any]:
        with self._conn() as conn:
            return self.to_api(conn, self._row(conn, intake_id))

    def list(self, *, state: str | None, limit: int, cursor: str | None) -> dict[str, Any]:
        where, params = [], []
        if state:
            where.append("state = ?")
            params.append(state)
        after = decode_cursor(cursor)
        if after:
            where.append("(created_at < ? OR (created_at = ? AND intake_id < ?))")
            params += [after[0], after[0], after[1]]
        sql = "SELECT * FROM intakes" + (" WHERE " + " AND ".join(where) if where else "")
        sql += " ORDER BY created_at DESC, intake_id DESC LIMIT ?"
        with self._conn() as conn:
            rows = conn.execute(sql, (*params, limit + 1)).fetchall()
            page = rows[:limit]
            items = [self.to_api(conn, r) for r in page]
        more = len(rows) > limit
        return {"items": items, "next_cursor": encode_cursor(page[-1]["created_at"], page[-1]["intake_id"]) if more else None}

    def to_api(self, conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
        job = conn.execute("SELECT job_id FROM jobs WHERE intake_id = ? ORDER BY created_at DESC LIMIT 1", (row["intake_id"],)).fetchone()
        job_id = job["job_id"] if job else None
        if job_id is None and row["video_id"] and row["state"] == "registered":
            ingest = conn.execute("SELECT job_id FROM jobs WHERE video_id = ? AND job_type = 'ingest' ORDER BY created_at LIMIT 1",
                                  (row["video_id"],)).fetchone()
            job_id = ingest["job_id"] if ingest else None
        error = decode_error(row["error_message"])
        return {
            "intake_id": row["intake_id"], "source_type": row["source_type"], "filename": row["original_filename"],
            "source_url": row["source_url"], "size_bytes": row["declared_size_bytes"], "bytes_received": row["bytes_received"],
            "chunk_size_bytes": row["chunk_size_bytes"], "state": row["state"], "video_id": row["video_id"], "job_id": job_id,
            "error": {**error, "stage": None, "retryable": False, "details": {}} if error else None,
            "created_at": row["created_at"], "expires_at": row["expires_at"],
        }

    # Complete -------------------------------------------------------------------------------------------
    def complete(self, intake_id: str) -> Completion:
        with self._lock_for(intake_id):
            with self._conn() as conn:
                row = self._row(conn, intake_id)
                if row["state"] in ("registered", "duplicate"):  # asked twice: same answer
                    return Completion(intake_id, row["state"], Registered(row["video_id"], None, row["video_id"] if row["state"] == "duplicate" else None),
                                      self.to_api(conn, row)["job_id"])
                if row["state"] != "receiving":
                    raise WeleError("E_CONFLICT", f"This upload is {row['state']} and cannot be completed")
                if row["bytes_received"] != row["declared_size_bytes"]:
                    raise WeleError("E_UPLOAD_INCOMPLETE", "Not all bytes have arrived yet",
                                    details={"bytes_received": row["bytes_received"], "size_bytes": row["declared_size_bytes"]})
                conn.execute("UPDATE intakes SET state = 'verifying', updated_at = ? WHERE intake_id = ?", (utc_now_iso(), intake_id))
            sha = self._final_hash(intake_id, row["declared_size_bytes"])
            if row["source_type"] == "bundle":
                return self._complete_bundle(intake_id, sha)
            result = register_staged_file(
                self.resolver, intake_id=intake_id, sha256=sha, size_bytes=row["declared_size_bytes"], filename=row["original_filename"],
                source_type=row["source_type"], staging_file=self._staging(intake_id), title=title_from_filename(row["original_filename"]))
            self._forget(intake_id)
            return Completion(intake_id, "duplicate" if result.duplicate_of else "registered", result, result.job_id)

    def _final_hash(self, intake_id: str, size: int) -> str:
        with self._lock:
            state = self._hashers.pop(intake_id, None)
        if state is not None and state[1] == size:
            return state[0].hexdigest()  # type: ignore[no-any-return]
        digest = hashlib.sha256()  # the in-memory state was lost: read the whole file again
        with open(self._staging(intake_id), "rb") as handle:
            while block := handle.read(REHASH_BLOCK):
                digest.update(block)
        return digest.hexdigest()

    def _complete_bundle(self, intake_id: str, sha: str) -> Completion:
        """Bundle import itself lives in the maintenance module; the job is queued so it can pick the staged file up."""
        job_id = str(uuid.uuid4())
        with self._conn() as conn, transaction(conn):
            conn.execute("UPDATE intakes SET sha256 = ?, updated_at = ? WHERE intake_id = ?", (sha, utc_now_iso(), intake_id))
            conn.execute("INSERT INTO jobs (job_id, job_type, status, params, created_at) VALUES (?, 'bundle_import', 'queued', ?, ?)",
                         (job_id, json.dumps({"intake_id": intake_id}), utc_now_iso()))
        return Completion(intake_id, "importing", None, job_id)


    # YouTube --------------------------------------------------------------------------------------------
    def create_youtube(self, url: str) -> tuple[str, Completion | dict[str, Any]]:
        """Add a YouTube link. ``("duplicate", Completion)`` if the video is already in the library (checked before
        any download), else ``("downloading", intake)`` with a ``youtube_fetch`` job queued."""
        from wele.video.youtube import parse_youtube_url

        link = parse_youtube_url(url)
        intake_id, now = str(uuid.uuid4()), utc_now_iso()
        staging = f"local-storage/staging/{intake_id}/incoming.part"
        with self._conn() as conn, transaction(conn):
            existing = conn.execute("SELECT video_id FROM videos WHERE youtube_id = ?", (link.youtube_id,)).fetchone()
            if existing is not None:
                conn.execute(
                    "INSERT INTO intakes (intake_id, source_type, source_url, youtube_id, staging_path, state, video_id, created_at, updated_at)"
                    " VALUES (?, 'youtube', ?, ?, ?, 'duplicate', ?, ?, ?)",
                    (intake_id, link.url, link.youtube_id, staging, existing["video_id"], now, now))
                from wele.worker.events import emit_event

                emit_event(conn, "duplicate_detected", "This video is already in the library", video_id=existing["video_id"],
                           intake_id=intake_id, data={"existing_video_id": existing["video_id"], "by": "youtube_id"})
                return "duplicate", Completion(intake_id, "duplicate", Registered(existing["video_id"], None, existing["video_id"], "youtube_id"), None)
            conn.execute(
                "INSERT INTO intakes (intake_id, source_type, source_url, youtube_id, staging_path, state, created_at, updated_at, expires_at)"
                " VALUES (?, 'youtube', ?, ?, ?, 'downloading', ?, ?, ?)",
                (intake_id, link.url, link.youtube_id, staging, now, now, iso_after(EXPIRY_HOURS * 3600)))
            conn.execute("INSERT INTO jobs (job_id, job_type, intake_id, status, params, created_at) VALUES (?, 'youtube_fetch', ?, 'queued', ?, ?)",
                         (str(uuid.uuid4()), intake_id, json.dumps({"youtube_id": link.youtube_id}), now))
        self._staging(intake_id).parent.mkdir(parents=True, exist_ok=True)
        return "downloading", self.get(intake_id)

    # Abort and expire -----------------------------------------------------------------------------------
    def abort(self, intake_id: str) -> None:
        with self._lock_for(intake_id), self._conn() as conn:
            row = self._row(conn, intake_id)
            if row["state"] in ("registered", "duplicate"):
                raise WeleError("E_CONFLICT", "This upload is already registered and cannot be aborted")
            conn.execute("UPDATE intakes SET state = 'aborted', updated_at = ? WHERE intake_id = ?", (utc_now_iso(), intake_id))
        self._discard(intake_id)

    def _forget(self, intake_id: str) -> None:
        """Drop the in-memory state of an intake that reached a final state. A caller that still holds the old lock
        re-reads the row and finds that state, so dropping the lock is safe."""
        with self._lock:
            self._hashers.pop(intake_id, None)
            self._intake_locks.pop(intake_id, None)

    def recover(self) -> int:
        """At startup: an upload a stopped API left in ``verifying`` has all its bytes on disk, but could be neither
        completed nor resumed until it expired a day later. Back to ``receiving``, so the client completes it again
        (``complete`` hashes the staged file again when the in-memory hash is gone)."""
        with self._conn() as conn:
            return int(conn.execute("UPDATE intakes SET state = 'receiving', updated_at = ? WHERE state = 'verifying'"
                                    " AND source_type = 'upload'", (utc_now_iso(),)).rowcount)

    def _discard(self, intake_id: str) -> None:
        self._forget(intake_id)
        shutil.rmtree(self.resolver.physical(f"local-storage/staging/{intake_id}"), ignore_errors=True)

    def expire_stale(self) -> int:
        """The sweeper: intakes with no progress for 24 h are expired and their staged bytes deleted."""
        now = utc_now_iso()
        with self._conn() as conn:
            rows = conn.execute("SELECT intake_id FROM intakes WHERE state IN ('receiving', 'verifying', 'downloading')"
                                " AND expires_at IS NOT NULL AND expires_at < ?", (now,)).fetchall()
            for row in rows:
                conn.execute("UPDATE intakes SET state = 'expired', error_message = ?, updated_at = ? WHERE intake_id = ?",
                             (encode_error("E_UPLOAD_INCOMPLETE", "No progress for 24 hours"), now, row["intake_id"]))
        for row in rows:
            self._discard(row["intake_id"])
        return len(rows)
