"""Backups (I22, ASSET_STORAGE_LAYOUT "Backup folder layout").

::

    <backup_folder>/
    ├── objects/<first 2 hex>/<sha256>          every backed-up file, stored once
    ├── sets/<YYYYMMDDTHHMMSSZ>/manifest.json   logical path -> SHA-256 and size for that set
    └── qdrant/latest.snapshot                  the most recent Qdrant snapshot only (+ latest.json: which set it belongs to)

What is backed up: SQLite (copied with its online backup API), ``artifacts/``, ``frames/`` (keyframes and thumbnails),
the posters, and the latest Qdrant snapshot. With the setting ``backup_include_media`` (ADR-0026) also each video's
original (``videos/<id>/source.*``), stored once like every object. Playback copies, ASR audio, archived originals,
staging, tmp and logs are never backed up. The Qdrant snapshot is taken only when the index changed since the last one
(the collection, its point count and the last ``vector_upsert``); otherwise the new set reuses it.

A file is copied into ``objects/`` only when no object with its SHA-256 exists yet, so a nightly run copies only what
is new or changed. To avoid hashing every frame every night, a file whose size and modification time match the
previous set reuses that set's hash. A set exists once its ``manifest.json`` is written (last, atomically);
retention keeps the newest ``backup_keep`` sets and then deletes every object that no remaining set refers to.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from wele.config import is_inside_onedrive
from wele.errors import WeleError
from wele.storage.paths import DB_LOGICAL_PATH, PathResolver

log = logging.getLogger("wele.backup")

MANIFEST = "manifest.json"
FORMAT = "wele-backup/1"
SNAPSHOT_FILE = "latest.snapshot"
SNAPSHOT_INFO = "latest.json"
SET_NAME_FORMAT = "%Y%m%dT%H%M%SZ"
CHUNK = 1024 * 1024

ProgressFn = Callable[[int, int], None]


class BackupTargetUnavailable(WeleError):
    def __init__(self, message: str) -> None:
        super().__init__("E_BACKUP_TARGET_UNAVAILABLE", message)


@dataclass
class BackupResult:
    set_name: str
    files_total: int
    bytes_new: int
    bytes_total: int
    snapshot: str | None  # collection name of the included Qdrant snapshot, or None
    warnings: list[str] = field(default_factory=list)
    deleted_sets: list[str] = field(default_factory=list)
    deleted_objects: int = 0


# Target checks --------------------------------------------------------------------------------------------------

def check_target(folder: str | Path | None, resolver: PathResolver) -> list[str]:
    """Raise :class:`BackupTargetUnavailable` unless ``folder`` exists, is writable and is outside the data root.
    Returns warnings (a folder inside OneDrive is allowed, but it will sync to the cloud)."""
    if not folder:
        raise BackupTargetUnavailable("No backup folder is set. Choose one in Settings → Backups.")
    path = Path(str(folder))
    if not path.is_absolute():
        raise BackupTargetUnavailable(f"The backup folder must be a full path, such as E:\\WeLe-backups (got {folder})")
    if not path.is_dir():
        raise BackupTargetUnavailable(f"The backup folder {path} does not exist or its drive is not connected. "
                                      "Connect the drive, or choose another folder in Settings → Backups.")
    if _overlaps(path, resolver.data_root):
        raise BackupTargetUnavailable(f"The backup folder {path} must be outside the data root {resolver.data_root}.")
    probe = path / f".wele-write-test-{uuid.uuid4().hex[:8]}"
    try:
        probe.write_bytes(b"x")
        probe.unlink()
    except OSError as error:
        raise BackupTargetUnavailable(f"The backup folder {path} is not writable ({error.strerror or error}).") from None
    warnings: list[str] = []
    if is_inside_onedrive(path):
        warnings.append(f"The backup folder {path} is inside OneDrive, so your backups will sync to the cloud.")
    return warnings


def _overlaps(a: Path, b: Path) -> bool:
    try:
        ra, rb = a.resolve(), b.resolve()
    except OSError:
        ra, rb = a.absolute(), b.absolute()
    norm = lambda p: os.path.normcase(str(p)).rstrip("\\/") + os.sep  # noqa: E731
    return norm(ra).startswith(norm(rb)) or norm(rb).startswith(norm(ra))


# The store ------------------------------------------------------------------------------------------------------

class BackupStore:
    """The backup folder: objects, sets and the Qdrant snapshot."""

    def __init__(self, folder: str | Path) -> None:
        self.root = Path(folder)

    @property
    def objects(self) -> Path:
        return self.root / "objects"

    @property
    def sets_dir(self) -> Path:
        return self.root / "sets"

    @property
    def qdrant_dir(self) -> Path:
        return self.root / "qdrant"

    def object_path(self, sha256: str) -> Path:
        return self.objects / sha256[:2] / sha256

    def set_names(self) -> list[str]:
        """Complete sets (those with a manifest), oldest first."""
        if not self.sets_dir.is_dir():
            return []
        return sorted(p.name for p in self.sets_dir.iterdir() if (p / MANIFEST).is_file())

    def manifest(self, set_name: str) -> dict[str, Any]:
        path = self.sets_dir / set_name / MANIFEST
        if not path.is_file():
            raise WeleError("E_NOT_FOUND", f"There is no backup set {set_name} in {self.root}. Sets: {', '.join(self.set_names()) or 'none'}")
        return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]

    def snapshot_info(self) -> dict[str, Any] | None:
        info, data = self.qdrant_dir / SNAPSHOT_INFO, self.qdrant_dir / SNAPSHOT_FILE
        if not info.is_file() or not data.is_file():
            return None
        return json.loads(info.read_text(encoding="utf-8"))  # type: ignore[no-any-return]

    def put(self, source: Path, sha256: str) -> int:
        """Copy ``source`` into the store unless the object exists. Returns the bytes copied (0 if it existed)."""
        target = self.object_path(sha256)
        if target.is_file():
            return 0
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.part")
        try:
            shutil.copyfile(source, part)
            os.replace(part, target)
        finally:
            part.unlink(missing_ok=True)
        return target.stat().st_size

    def write_json_atomic(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.part")
        part.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(part, path)

    # Retention -------------------------------------------------------------------------------------------------
    def apply_retention(self, keep: int) -> tuple[list[str], int]:
        """Keep the newest ``keep`` sets, delete the others and every object no remaining set refers to.
        Also removes half-written sets and leftover ``.part`` files. Returns (deleted sets, deleted objects)."""
        names = self.set_names()
        doomed = names[:-keep] if keep > 0 and len(names) > keep else []
        for name in doomed:
            shutil.rmtree(self.sets_dir / name, ignore_errors=True)
        if self.sets_dir.is_dir():  # sets without a manifest never finished
            for folder in self.sets_dir.iterdir():
                if folder.is_dir() and not (folder / MANIFEST).is_file():
                    shutil.rmtree(folder, ignore_errors=True)
        referenced: set[str] = set()
        for name in self.set_names():
            referenced.update(entry["sha256"] for entry in self.manifest(name)["files"].values())
        removed = 0
        if self.objects.is_dir():
            for prefix in self.objects.iterdir():
                if not prefix.is_dir():
                    continue
                for obj in prefix.iterdir():
                    if obj.name.endswith(".part") or obj.name not in referenced:
                        obj.unlink(missing_ok=True)
                        removed += 0 if obj.name.endswith(".part") else 1
                if not any(prefix.iterdir()):
                    prefix.rmdir()
        return doomed, removed


# Hashing --------------------------------------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _backed_up_files(resolver: PathResolver, *, include_media: bool = False) -> Iterator[tuple[str, Path]]:
    """(logical path, physical path) of every file in the backup, except the database."""
    for top in ("artifacts", "frames"):
        root = resolver.physical(f"local-storage/{top}")
        if root.is_dir():
            for path in sorted(root.rglob("*")):
                if path.is_file() and not path.name.endswith((".part", ".tmp")):
                    yield resolver.logical(path), path
    videos = resolver.physical("local-storage/videos")
    if videos.is_dir():
        for poster in sorted(videos.glob("*/poster.webp")):
            if poster.is_file():
                yield resolver.logical(poster), poster
        if include_media:  # ADR-0026: originals kept in the data root (archived ones live on the archive drive)
            for original in sorted(videos.glob("*/source.*")):
                if original.is_file() and not original.name.endswith((".part", ".tmp")):
                    yield resolver.logical(original), original


def copy_database(source: Path, target: Path) -> None:
    """A consistent copy of the live database with SQLite's online backup API (works while the API and worker write)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True, timeout=30)
    try:
        dst = sqlite3.connect(target)
        try:
            src.backup(dst, pages=4096, sleep=0.01)
        finally:
            dst.close()
    finally:
        src.close()


# Qdrant snapshot ------------------------------------------------------------------------------------------------

class SnapshotSource:
    """Takes a snapshot of the collection behind the alias and streams it to a file. ``client`` is a
    :class:`wele.vectordb.qdrant.QdrantClient`."""

    def __init__(self, client: Any) -> None:
        self.client = client

    def fingerprint(self) -> dict[str, Any] | None:
        """What identifies the index as it is now: the collection behind the alias and its point count. None: no index."""
        from wele.vectordb.qdrant import aliases_target

        collection = aliases_target(self.client)
        if collection is None:
            return None
        info = self.client.collection_info(collection) or {}
        result = info.get("result", info) if isinstance(info, dict) else {}
        return {"collection": str(collection), "points": int(result.get("points_count") or 0)}

    def take(self, target: Path) -> str | None:
        """Write a snapshot of the active collection to ``target``. Returns the collection name, or None when there is no index yet."""
        from wele.vectordb.qdrant import aliases_target

        collection = aliases_target(self.client)
        if collection is None:
            return None
        name = self.client.snapshot(collection)
        if not name:
            raise RuntimeError(f"Qdrant did not name the snapshot of {collection}")
        url = f"{self.client.base}/collections/{collection}/snapshots/{name}"
        try:
            with self.client.http.stream("GET", url, timeout=600.0) as response:
                response.raise_for_status()
                with target.open("wb") as handle:
                    for chunk in response.iter_bytes(CHUNK):
                        handle.write(chunk)
        finally:  # Qdrant keeps every snapshot it takes; the backup keeps its own copy, so drop Qdrant's
            try:
                self.client.request("DELETE", f"/collections/{collection}/snapshots/{name}", ok_404=True)
            except Exception as error:  # noqa: BLE001
                log.warning("Could not delete Qdrant's copy of snapshot %s: %s", name, error)
        return str(collection)


def _index_fingerprint(snapshot: Any, resolver: PathResolver) -> dict[str, Any] | None:
    """The collection, its point count and the last finished vector upsert. None when there is no index."""
    try:
        found = snapshot.fingerprint()
    except Exception:  # noqa: BLE001  (without a fingerprint the snapshot is simply taken)
        return None
    if found is None:
        return None
    with sqlite3.connect(f"file:{resolver.db_path.as_posix()}?mode=ro", uri=True, timeout=30) as conn:
        last = conn.execute("SELECT MAX(finished_at) FROM job_stages WHERE stage = 'vector_upsert' AND status = 'succeeded'").fetchone()[0]
    return {**found, "last_upsert": last}


def _reuse_snapshot(store: BackupStore, snapshot: Any, resolver: PathResolver, set_name: str) -> str | None:
    """ADR-0026: when the index has not changed since the kept snapshot, the new set uses it instead of a new 1.5 GB one.
    Returns the collection name when reused."""
    info = store.snapshot_info()
    target = store.qdrant_dir / SNAPSHOT_FILE
    if not info or not info.get("fingerprint") or not target.is_file():
        return None
    now = _index_fingerprint(snapshot, resolver)
    if now is None or now != info["fingerprint"]:
        return None
    store.write_json_atomic(store.qdrant_dir / SNAPSHOT_INFO, {**info, "set_name": set_name})
    log.info("Backup %s: the index has not changed since %s; reusing its Qdrant snapshot", set_name, info.get("taken_for"))
    return str(info["collection"])


# The run --------------------------------------------------------------------------------------------------------

def new_set_name(store: BackupStore, now: datetime | None = None) -> str:
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(microsecond=0)
    name = moment.strftime(SET_NAME_FORMAT)
    existing = set(store.set_names()) | ({p.name for p in store.sets_dir.iterdir()} if store.sets_dir.is_dir() else set())
    while name in existing:  # two runs in the same second
        moment = moment.fromtimestamp(moment.timestamp() + 1, timezone.utc)
        name = moment.strftime(SET_NAME_FORMAT)
    return name


def run_backup(
    resolver: PathResolver,
    folder: str | Path,
    keep: int,
    *,
    snapshot: SnapshotSource | None = None,
    progress: ProgressFn | None = None,
    should_stop: Callable[[], bool] | None = None,
    now: datetime | None = None,
    include_media: bool = False,
) -> BackupResult:
    """Write one backup set to ``folder`` (see the module docstring). Raises :class:`BackupTargetUnavailable`
    when the folder can't be used, and ``InterruptedError`` when ``should_stop`` turns true (nothing is half-written:
    the set only exists once its manifest is)."""
    warnings = check_target(folder, resolver)
    store = BackupStore(folder)
    report = progress or (lambda done, total: None)
    stop = should_stop or (lambda: False)
    previous: dict[str, Any] = {}
    names = store.set_names()
    if names:
        previous = store.manifest(names[-1])["files"]
    set_name = new_set_name(store, now)
    files: dict[str, dict[str, Any]] = {}
    bytes_new = 0
    work = resolver.new_tmp_path(".backup")
    work.mkdir(parents=True, exist_ok=True)
    try:
        # 1. SQLite, with the online backup API.
        db_copy = work / "wele.sqlite3"
        copy_database(resolver.db_path, db_copy)
        sha = sha256_file(db_copy)
        bytes_new += store.put(db_copy, sha)
        files[DB_LOGICAL_PATH] = {"sha256": sha, "size": db_copy.stat().st_size}
        # 2. Artifacts, frames and posters.
        listing = list(_backed_up_files(resolver, include_media=include_media))
        total = len(listing) + 1
        report(1, total)
        for i, (logical, path) in enumerate(listing, start=2):
            if stop():
                raise InterruptedError("backup stopped")
            try:
                stat = path.stat()
            except FileNotFoundError:  # deleted while the backup ran
                continue
            known = previous.get(logical)
            if known and known.get("size") == stat.st_size and known.get("mtime_ns") == stat.st_mtime_ns \
                    and store.object_path(known["sha256"]).is_file():
                sha = known["sha256"]
            else:
                sha = sha256_file(path)
                bytes_new += store.put(path, sha)
            files[logical] = {"sha256": sha, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            if i % 50 == 0 or i == total:
                report(i, total)
        # 3. The latest Qdrant snapshot (only the most recent is kept).
        collection: str | None = None
        reused = _reuse_snapshot(store, snapshot, resolver, set_name) if snapshot is not None else None
        if reused is not None:
            collection = reused
        elif snapshot is not None:
            snap_part = work / "qdrant.snapshot"
            try:
                collection = snapshot.take(snap_part)
            except Exception as error:  # noqa: BLE001  (the files are still worth keeping; restore can rebuild)
                warnings.append(f"No Qdrant snapshot in this set ({type(error).__name__}: {error}); "
                                "restoring it will rebuild the index instead.")
                log.warning("Backup %s: no Qdrant snapshot: %s", set_name, error)
            if collection is not None:
                store.qdrant_dir.mkdir(parents=True, exist_ok=True)
                target = store.qdrant_dir / SNAPSHOT_FILE
                bytes_new += snap_part.stat().st_size
                shutil.move(str(snap_part), target.with_suffix(".part"))
                os.replace(target.with_suffix(".part"), target)
                store.write_json_atomic(store.qdrant_dir / SNAPSHOT_INFO,
                                        {"set_name": set_name, "collection": collection, "size": target.stat().st_size,
                                         "sha256": sha256_file(target), "taken_for": set_name,
                                         "fingerprint": _index_fingerprint(snapshot, resolver)})
        # 4. The manifest makes the set exist.
        manifest = {
            "format": FORMAT, "set_name": set_name, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "qdrant_collection": collection, "files": files,
        }
        store.write_json_atomic(store.sets_dir / set_name / MANIFEST, manifest)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    deleted_sets, deleted_objects = store.apply_retention(keep)
    bytes_total = sum(int(entry["size"]) for entry in files.values())
    if collection is not None:
        bytes_total += (store.qdrant_dir / SNAPSHOT_FILE).stat().st_size
    log.info("Backup set %s written to %s: %d files, %d bytes new, %d bytes in the set; removed %d old set(s) and %d object(s)",
             set_name, folder, len(files), bytes_new, bytes_total, len(deleted_sets), deleted_objects)
    return BackupResult(set_name, len(files), bytes_new, bytes_total, collection, warnings, deleted_sets, deleted_objects)


__all__ = [
    "BackupResult", "BackupStore", "BackupTargetUnavailable", "SnapshotSource", "check_target", "copy_database",
    "new_set_name", "run_backup", "sha256_file",
]
