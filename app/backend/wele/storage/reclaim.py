"""Reclaim actions (I12, WF-08 section 6), safest first. Each is planned first (what would go, and how many bytes), and the
plan is what runs, so the bytes a suggestion reports are the bytes the action frees.

======================  ================================================================================  ===============
Action                  What goes                                                                         Can be re-made
======================  ================================================================================  ===============
delete_superseded       artifacts that are no longer current, and frame files no current ``frames``        yes (nothing lost)
                        artifact refers to
empty_temporary         files in ``tmp/`` older than an hour, staging folders of finished intakes,         yes (nothing lost)
                        exported bundles
delete_asr_audio        ``audio/<id>/`` of videos with no active job                                      re-extracted when a stage needs it
delete_remux_copies     ``videos/<id>/playback.mp4`` of remuxed videos whose original is on this disk     re-made on the next play
archive_originals       the local original, after a verified copy to the archive folder                   the copy is the original
======================  ================================================================================  ===============
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wele.errors import WeleError
from wele.storage import app_settings, usage
from wele.storage.originals import archive_resolver
from wele.storage.paths import ArchiveUnavailableError, PathResolver
from wele.timeutil import utc_now_iso

log = logging.getLogger("wele.storage")

ACTIONS = ("delete_superseded", "empty_temporary", "delete_asr_audio", "delete_remux_copies", "archive_originals")
TMP_MIN_AGE_S = 3600.0
ACTIVE_JOB = "('queued', 'running', 'awaiting_input')"
FINISHED_INTAKES = ("registered", "duplicate", "aborted", "expired", "failed")
COPY_BLOCK = 8 * 1024 * 1024


@dataclass
class Plan:
    action: str
    files: list[Path] = field(default_factory=list)
    folders: list[Path] = field(default_factory=list)  # emptied (their files are in ``files``); removed when empty
    video_ids: set[str] = field(default_factory=set)
    artifact_ids: list[str] = field(default_factory=list)
    bytes: int = 0
    requires_archive_root: bool = False

    def add(self, path: Path, video_id: str | None = None) -> None:
        try:
            self.bytes += path.stat().st_size
        except OSError:
            return
        self.files.append(path)
        if video_id:
            self.video_ids.add(video_id)


@dataclass
class Result:
    action: str
    freed_bytes: int
    files: int
    video_ids: list[str]


def _active_videos(conn: sqlite3.Connection) -> set[str]:
    return {r["video_id"] for r in conn.execute(f"SELECT DISTINCT video_id FROM jobs WHERE status IN {ACTIVE_JOB} AND video_id IS NOT NULL")}


def _videos(conn: sqlite3.Connection, video_ids: list[str] | None) -> list[sqlite3.Row]:
    rows = conn.execute("SELECT * FROM videos ORDER BY created_at, video_id").fetchall()
    return [r for r in rows if video_ids is None or r["video_id"] in video_ids]


# Planning -------------------------------------------------------------------------------------------------------

def plan_superseded(conn: sqlite3.Connection, resolver: PathResolver, video_ids: list[str] | None) -> Plan:
    plan = Plan("delete_superseded")
    for row in conn.execute("SELECT artifact_id, video_id, path FROM stage_artifacts WHERE is_current = 0"):
        if video_ids is not None and row["video_id"] not in video_ids:
            continue
        path = resolver.physical(row["path"])
        plan.artifact_ids.append(row["artifact_id"])
        plan.video_ids.add(row["video_id"])
        plan.add(path, row["video_id"])
    for video in _videos(conn, video_ids):  # old frame sets: files no current frames artifact refers to
        from wele.storage.artifacts import ArtifactStore

        data = ArtifactStore(resolver).read_data(video["video_id"], "frames")
        folder = resolver.physical(f"local-storage/frames/{video['video_id']}")
        if data is None or not folder.is_dir():
            continue
        keep = {resolver.physical(f["image_ref"]) for f in data["frames"]} | {resolver.physical(f["thumb_ref"]) for f in data["frames"]}
        for path in folder.rglob("*"):
            if path.is_file() and path not in keep:
                plan.add(path, video["video_id"])
    return plan


def plan_temporary(conn: sqlite3.Connection, resolver: PathResolver, now: float | None = None) -> Plan:
    plan = Plan("empty_temporary")
    now = now if now is not None else time.time()
    tmp = resolver.tmp_dir
    if tmp.is_dir():
        for path in tmp.rglob("*"):
            if path.is_file() and now - path.stat().st_mtime >= TMP_MIN_AGE_S:
                plan.add(path)
    active = {r["staging_path"] for r in conn.execute("SELECT staging_path FROM intakes WHERE state NOT IN ('registered', 'duplicate', 'aborted', 'expired', 'failed')")}
    staging = resolver.physical("local-storage/staging")
    if staging.is_dir():
        for folder in staging.iterdir():
            if not folder.is_dir():
                continue
            if any(resolver.physical(p).parent == folder for p in active):
                continue  # an upload or download in progress
            plan.folders.append(folder)
            for path in folder.rglob("*"):
                if path.is_file():
                    plan.add(path)
    bundles = resolver.physical("local-storage/bundles")
    if bundles.is_dir():
        for path in bundles.glob("*.welepack"):
            plan.add(path)
    return plan


def plan_audio(conn: sqlite3.Connection, resolver: PathResolver, video_ids: list[str] | None) -> Plan:
    plan = Plan("delete_asr_audio")
    busy = _active_videos(conn)
    for video in _videos(conn, video_ids):
        if video["video_id"] in busy or video["status"] not in ("ready", "failed"):
            continue
        folder = resolver.physical(f"local-storage/audio/{video['video_id']}")
        if folder.is_dir():
            plan.folders.append(folder)
            for path in folder.rglob("*"):
                if path.is_file():
                    plan.add(path, video["video_id"])
    return plan


def plan_remux(conn: sqlite3.Connection, resolver: PathResolver, video_ids: list[str] | None) -> Plan:
    plan = Plan("delete_remux_copies")
    busy = _active_videos(conn)
    for video in _videos(conn, video_ids):
        if video["video_id"] in busy or video["playback_strategy"] != "remux" or not video["playback_path"]:
            continue
        playback = resolver.physical(video["playback_path"])
        if video["original_location"] == "local" and resolver.physical(video["original_path"]).is_file() and playback.is_file():
            plan.add(playback, video["video_id"])  # only when the original is here to re-make it from
    return plan


def plan_archive(conn: sqlite3.Connection, resolver: PathResolver, video_ids: list[str] | None) -> Plan:
    plan = Plan("archive_originals", requires_archive_root=True)
    busy = _active_videos(conn)
    for video in _videos(conn, video_ids):
        if video["video_id"] in busy or video["original_location"] != "local" or video["playback_strategy"] not in ("remux", "transcode"):
            continue
        source = resolver.physical(video["original_path"])
        playback = resolver.physical(video["playback_path"]) if video["playback_path"] else None
        if source.is_file() and playback is not None and playback.is_file():  # offered only for videos with a playback copy
            plan.add(source, video["video_id"])
    return plan


def make_plan(conn: sqlite3.Connection, resolver: PathResolver, action: str, video_ids: list[str] | None = None) -> Plan:
    if action == "delete_superseded":
        return plan_superseded(conn, resolver, video_ids)
    if action == "empty_temporary":
        return plan_temporary(conn, resolver)
    if action == "delete_asr_audio":
        return plan_audio(conn, resolver, video_ids)
    if action == "delete_remux_copies":
        return plan_remux(conn, resolver, video_ids)
    if action == "archive_originals":
        return plan_archive(conn, resolver, video_ids)
    raise ValueError(f"Unknown reclaim action {action!r}")


def suggestions(conn: sqlite3.Connection, resolver: PathResolver) -> list[dict[str, Any]]:
    """``ReclaimSuggestion[]``, safest first. Actions with nothing to free are left out."""
    out = []
    for action in ACTIONS:
        plan = make_plan(conn, resolver, action)
        if plan.bytes > 0:
            out.append({"action": action, "bytes": plan.bytes, "video_ids": sorted(plan.video_ids),
                        "requires_archive_root": plan.requires_archive_root})
    return out


# Running --------------------------------------------------------------------------------------------------------

def _delete(plan: Plan) -> int:
    freed = 0
    for path in plan.files:
        try:
            size = path.stat().st_size
            path.unlink()
            freed += size
        except FileNotFoundError:
            pass
    for folder in sorted(plan.folders, key=lambda p: len(p.parts), reverse=True):
        shutil.rmtree(folder, ignore_errors=True)
    return freed


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(COPY_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def archive_one(conn: sqlite3.Connection, resolver: PathResolver, video: sqlite3.Row) -> int:
    """Copy the original to the archive folder, verify it, point the video at it, delete the local file. Returns bytes freed."""
    archive = archive_resolver(resolver, conn)
    target = archive.physical(video["original_path"], archived=True)  # raises ArchiveUnavailableError
    source = resolver.physical(video["original_path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        with open(source, "rb") as src, open(partial, "wb") as dst:
            shutil.copyfileobj(src, dst, COPY_BLOCK)
        if partial.stat().st_size != source.stat().st_size or _sha256(partial) != video["sha256"]:
            raise OSError(f"The copy of {source.name} to the archive does not match the original; nothing was deleted")
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    size = source.stat().st_size
    conn.execute("UPDATE videos SET original_location = 'archive', original_archived_at = ?, updated_at = ? WHERE video_id = ?",
                 (utc_now_iso(), utc_now_iso(), video["video_id"]))
    conn.commit()
    source.unlink()
    return size


def run_action(conn: sqlite3.Connection, resolver: PathResolver, action: str, video_ids: list[str] | None = None, *,
               progress: Callable[[int, int], None] | None = None) -> Result:
    """Run one reclaim action. Raises :class:`WeleError` ``E_CONFLICT`` for ``archive_originals`` without an archive folder."""
    plan = make_plan(conn, resolver, action, video_ids)
    if action == "archive_originals":
        if not app_settings.get_value(conn, "archive_root"):
            raise WeleError("E_CONFLICT", "No archive folder is set. Choose one in Storage first.")
        targets = [v for v in _videos(conn, sorted(plan.video_ids)) if v["video_id"] in plan.video_ids]
        freed = 0
        done: list[str] = []
        for i, video in enumerate(targets):
            try:
                freed += archive_one(conn, resolver, video)
            except ArchiveUnavailableError as error:
                raise WeleError("E_ARCHIVE_UNAVAILABLE", str(error)) from None
            done.append(video["video_id"])
            if progress:
                progress(i + 1, len(targets))
        result = Result(action, freed, len(done), done)
    else:
        freed = _delete(plan)
        if plan.artifact_ids:
            marks = ",".join("?" for _ in plan.artifact_ids)
            conn.execute(f"DELETE FROM stage_artifacts WHERE artifact_id IN ({marks})", plan.artifact_ids)
            conn.commit()
        result = Result(action, freed, len(plan.files), sorted(plan.video_ids))
        if progress:
            progress(1, 1)
    for video_id in result.video_ids:
        usage.record_video(conn, resolver, video_id)
    if action == "empty_temporary":
        resolver.physical("local-storage/staging").mkdir(parents=True, exist_ok=True)
    usage.check_warning(conn, resolver)
    log.info("Reclaim %s freed %d bytes in %d file(s)", action, result.freed_bytes, result.files)
    return result
