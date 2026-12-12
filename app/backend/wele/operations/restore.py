"""``wele backup restore`` (I22): put a backup set back into the data root, then restore the Qdrant snapshot or
rebuild the index. It refuses to run while WeLe is running.

Order:
    1. Every object of the set is copied into ``local-storage/tmp/`` and checked against its SHA-256. Nothing in
       the data root changes until the whole set is there and correct.
    2. The current database is kept next to it as ``wele.sqlite3.pre-restore-<set>`` (with its ``-wal`` journal);
       ``artifacts/`` and ``frames/`` are replaced; posters are put back. Nothing is deleted until everything is in
       place, so a failure leaves the data root as it was (ARCH-06).
    3. The index: when the backup folder's Qdrant snapshot belongs to this set it is uploaded to Qdrant and the alias
       points at it; otherwise the caller runs ``wele index rebuild``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from wele.errors import WeleError
from wele.operations.backup import CHUNK, SNAPSHOT_FILE, BackupStore
from wele.storage.paths import DB_LOGICAL_PATH, PathResolver

log = logging.getLogger("wele.backup")

REPLACED_TREES = ("local-storage/artifacts", "local-storage/frames")
PROCESS_MARKERS = ("wele-api", "wele-worker", "wele-launcher", "wele.api.main", "wele.worker.main", "wele.launcher")


@dataclass
class RestoreReport:
    set_name: str
    files: int = 0
    bytes: int = 0
    kept_database: Path | None = None
    collection: str | None = None
    index: str = "pending"  # "snapshot" once the snapshot is restored, "rebuild" when the caller must rebuild
    notes: list[str] = field(default_factory=list)


# Is WeLe running? -----------------------------------------------------------------------------------------------

def running_parts(api_port: int, *, probe: Callable[[str], bool] | None = None,
                  processes: Callable[[], list[tuple[int, str]]] | None = None) -> list[str]:
    """What of WeLe is running: the API answering on its port, or a WeLe process (API, worker, launcher)."""
    found: list[str] = []
    url = f"http://127.0.0.1:{api_port}/api/v1/health"
    if (probe or _answers)(url):
        found.append(f"the WeLe API answers on http://127.0.0.1:{api_port}")
    me = {os.getpid(), os.getppid()}
    for pid, command in (processes or _wele_processes)():
        if pid not in me:
            found.append(f"process {pid}: {command[:120]}")
    return found


def _answers(url: str) -> bool:
    from wele.offline_guard import OfflineGuard

    try:
        with OfflineGuard(enabled=True).http_client("restore") as client:
            return client.get(url, timeout=1.5).status_code < 500
    except httpx.HTTPError:
        return False


def _wele_processes() -> list[tuple[int, str]]:
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil is a dependency
        return []
    found: list[tuple[int, str]] = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            command = " ".join(proc.info.get("cmdline") or []) or (proc.info.get("name") or "")
        except (psutil.Error, OSError):
            continue
        lowered = command.lower().replace("\\", "/")
        if "pytest" in lowered:
            continue
        if any(marker in lowered for marker in PROCESS_MARKERS):
            found.append((int(proc.info["pid"]), command))
    return found


# Files ----------------------------------------------------------------------------------------------------------

def _copy_checked(source: Path, target: Path, sha256: str) -> int:
    digest = hashlib.sha256()
    target.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with source.open("rb") as src, target.open("wb") as dst:
        while chunk := src.read(CHUNK):
            digest.update(chunk)
            dst.write(chunk)
            size += len(chunk)
    if digest.hexdigest() != sha256:
        raise WeleError("E_BACKUP_TARGET_UNAVAILABLE", f"The backup object for {target.name} is damaged (its SHA-256 does not match)")
    return size


def restore_files(resolver: PathResolver, folder: str | Path, set_name: str, *,
                  echo: Callable[[str], None] = lambda line: None) -> RestoreReport:
    """Steps 1 and 2 of the module docstring."""
    store = BackupStore(folder)
    manifest = store.manifest(set_name)
    files: dict[str, dict[str, Any]] = manifest["files"]
    if DB_LOGICAL_PATH not in files:
        raise WeleError("E_BACKUP_TARGET_UNAVAILABLE", f"Backup set {set_name} has no database")
    missing = [logical for logical, entry in files.items() if not store.object_path(entry["sha256"]).is_file()]
    if missing:
        raise WeleError("E_BACKUP_TARGET_UNAVAILABLE",
                        f"Backup set {set_name} is incomplete: {len(missing)} file(s) are missing from {store.objects}, e.g. {missing[0]}")
    report = RestoreReport(set_name, collection=manifest.get("qdrant_collection"))
    resolver.ensure_layout()
    staging = resolver.tmp_dir / f"restore-{uuid.uuid4().hex[:8]}"
    try:
        echo(f"Checking and copying {len(files)} files from {set_name} ...")
        for logical, entry in files.items():
            relative = resolver.check_logical(logical)  # the part after local-storage/
            report.bytes += _copy_checked(store.object_path(entry["sha256"]), staging / relative, entry["sha256"])
            report.files += 1
        _swap_in(resolver, staging, set_name, report, echo)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    log.info("Restored backup set %s: %d files, %d bytes", set_name, report.files, report.bytes)
    return report


def _swap_in(resolver: PathResolver, staging: Path, set_name: str, report: RestoreReport,
             echo: Callable[[str], None]) -> None:
    """Step 2 (ARCH-06). Nothing is deleted first: the database, ``artifacts/``, ``frames/`` and every file a staged one
    replaces are renamed aside (same volume: instant), and the old trees are removed only once everything is in place.
    A failure puts each of them back; after a power cut the old state is still on disk under ``*.pre-restore-*``."""
    token = staging.name.rsplit("-", 1)[-1]
    undo: list[tuple[Path, Path | None]] = []  # (live path, where its old content is kept, or None when it had none)
    keep: set[Path] = set()  # kept on purpose afterwards: the old database and its journal
    db = resolver.db_path

    def aside(live: Path, name: str) -> None:
        kept = live.with_name(name)
        os.replace(live, kept)
        undo.append((live, kept))

    try:
        if db.exists():
            aside(db, f"{db.name}.pre-restore-{set_name}")
            report.kept_database = undo[-1][1]
            keep.add(undo[-1][1])  # type: ignore[arg-type]
            for suffix in ("-wal", "-shm"):  # SQLite's journal belongs to the database it is kept with
                side = Path(f"{db}{suffix}")
                if side.exists():
                    aside(side, f"{db.name}.pre-restore-{set_name}{suffix}")
                    keep.add(undo[-1][1])  # type: ignore[arg-type]
        for tree in REPLACED_TREES:
            live = resolver.physical(tree)
            if live.exists():
                aside(live, f"{live.name}.pre-restore-{set_name}-{token}")
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                target = resolver.physical("local-storage/" + path.relative_to(staging).as_posix())
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():  # a poster: the live one is kept until the end too
                    aside(target, f"{target.name}.pre-restore-{set_name}-{token}")
                undo.append((target, None))
                os.replace(path, target)
        resolver.ensure_layout()
    except BaseException:
        for live, kept in reversed(undo):
            try:
                if live.is_dir():
                    shutil.rmtree(live)
                else:
                    live.unlink(missing_ok=True)
                if kept is not None:
                    os.replace(kept, live)
            except OSError:
                log.exception("Putting %s back after the failed restore failed; the old copy is %s", live, kept)
        report.kept_database = None
        echo("The restore failed; the data root is back as it was.")
        raise
    if report.kept_database is not None:
        echo(f"The database it replaces is kept as {report.kept_database}")
    for _, kept in undo:
        if kept is not None and kept not in keep:
            if kept.is_dir():
                shutil.rmtree(kept, ignore_errors=True)
            else:
                kept.unlink(missing_ok=True)


def missing_media(resolver: PathResolver) -> list[tuple[str, str]]:
    """(video_id, logical path) of the originals and playback copies that the restored database names but that are not
    on disk. Backups hold originals only with ``backup_include_media`` (ADR-0026) and never hold playback copies, so after
    a restore into a new data root the user puts any missing originals back (or sets the archive folder) before the index
    can be rebuilt: the rebuild's audit checks every file a record names."""
    from contextlib import closing

    from wele.storage.db import connect

    missing: list[tuple[str, str]] = []
    with closing(connect(resolver.db_path)) as conn:
        rows = conn.execute("SELECT video_id, original_path, original_location, playback_path FROM videos WHERE status = 'ready'").fetchall()
    for row in rows:
        if row["original_location"] != "archive" and row["original_path"] and not resolver.physical(row["original_path"]).is_file():
            missing.append((row["video_id"], row["original_path"]))
        if row["playback_path"] and not resolver.physical(row["playback_path"]).is_file():
            missing.append((row["video_id"], row["playback_path"]))
    return missing


# The index ------------------------------------------------------------------------------------------------------

def restore_snapshot(client: Any, folder: str | Path, report: RestoreReport, *,
                     echo: Callable[[str], None] = lambda line: None) -> bool:
    """Upload the backup folder's Qdrant snapshot when it belongs to ``report.set_name``, and point the alias at it.
    Returns False when the caller has to rebuild instead. ``client`` is a ``QdrantClient``."""
    from wele.vectordb import qdrant as q

    store = BackupStore(folder)
    info = store.snapshot_info()
    if info is None or info.get("set_name") != report.set_name or not info.get("collection"):
        report.notes.append("The backup folder's Qdrant snapshot is from another set (or there is none).")
        report.index = "rebuild"
        return False
    collection = str(info["collection"])
    echo(f"Restoring the Qdrant collection {collection} from its snapshot ...")
    with (store.qdrant_dir / SNAPSHOT_FILE).open("rb") as handle:
        try:
            response = client.http.post(f"{client.base}/collections/{collection}/snapshots/upload",
                                        params={"priority": "snapshot", "wait": "true"},
                                        files={"snapshot": (f"{collection}.snapshot", handle, "application/octet-stream")},
                                        timeout=1800.0)
        except httpx.HTTPError as error:
            raise q.QdrantUnavailable(f"Qdrant at {client.base} is not reachable: {type(error).__name__}") from None
    if response.status_code >= 400:
        raise q.QdrantError(f"Qdrant refused the snapshot: {response.status_code} {response.text[:300]}")
    client.point_alias(collection)
    report.collection, report.index = collection, "snapshot"
    return True
