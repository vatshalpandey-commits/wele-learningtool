"""The watch folder (I18, WF-01 section 1d).

A folder the user chooses in Settings (``watch_folder``). Video files dropped there are added automatically:

    1. A file is a candidate when it has a video extension and is not a temporary download file.
    2. It must be *stable*: size and modification time unchanged for 10 s, and readable (a file another program is
       still writing is often locked on Windows). A slow copy is therefore picked up only once it is complete.
    3. Watch-folder copies share the limit of 3 parallel intakes with uploads: when 3 are running, the file waits.
    4. The file is copied into an intake (``source_type = watch_folder``) in chunks, hashed on the way, and registered
       exactly like an upload: duplicate check, atomic move, ``videos`` row, ``ingest`` job.
    5. The original is moved into ``added/`` (registered), ``duplicates/`` (already in the library) or ``failed/``
       (with ``<name>.reason.txt``) inside the watch folder. If a file changes while it is copied, nothing is
       registered and the file is looked at again later.

Filesystem events (watchdog) wake the scanner at once; a periodic rescan catches whatever events miss.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from wele.config import is_inside_onedrive
from wele.errors import WeleError
from wele.storage.intakes import CHUNK_SIZE, IntakeService
from wele.storage.paths import PathResolver
from wele.storage.registration import ALLOWED_EXTENSIONS, extension_of

log = logging.getLogger("wele.watch")

STABLE_FOR_S = 10.0
RESCAN_S = 30.0
MAX_PARALLEL = 3
SUBFOLDERS = ("added", "duplicates", "failed")
TEMPORARY_SUFFIXES = (".part", ".crdownload", ".tmp", ".download", ".partial", ".filepart", ".opdownload")


def check_watch_folder(value: str, resolver: PathResolver) -> Path:
    """The folder as a resolved path, or ``ValueError("why")`` in words the Settings page can show."""
    text = (value or "").strip()
    if not text:
        raise ValueError("Choose a folder")
    path = Path(os.path.expandvars(text))
    if not path.is_absolute():
        raise ValueError("Use the full path of the folder, for example D:\\Drop")
    if not path.is_dir():
        raise ValueError("This folder does not exist")
    if is_inside_onedrive(path):
        raise ValueError("This folder is inside OneDrive. Files that are only online would be downloaded in the background. "
                         "Choose a folder on this PC outside OneDrive")
    real = Path(os.path.realpath(path))
    data = Path(os.path.realpath(resolver.data_root))
    if real == data or data in real.parents or real in data.parents:
        raise ValueError("Choose a folder that does not contain, and is not inside, the WeLe data folder")
    try:
        for name in SUBFOLDERS:
            (real / name).mkdir(exist_ok=True)
        probe = real / ".wele-write-test"
        probe.write_text("ok")
        probe.unlink()
    except OSError as error:
        raise ValueError(f"WeLe cannot write in this folder: {error.strerror or error}") from None
    return real


def is_candidate(path: Path) -> bool:
    name = path.name
    if name.startswith(("~", ".")) or name.lower().endswith(TEMPORARY_SUFFIXES):
        return False
    return extension_of(name) in ALLOWED_EXTENSIONS and path.is_file()


def _readable(path: Path) -> bool:
    try:
        with open(path, "rb") as handle:
            handle.read(1)
        return True
    except OSError:
        return False


def unique_destination(folder: Path, name: str) -> Path:
    target = folder / name
    counter = 1
    while target.exists():
        target = folder / f"{Path(name).stem} ({counter}){Path(name).suffix}"
        counter += 1
    return target


@dataclass
class _Seen:
    size: int
    mtime_ns: int
    since: float


@dataclass
class ScanResult:
    pending: int = 0  # candidates that are not stable yet
    added: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    waiting: int = 0  # stable, but the 3 parallel intakes are taken


class WatchFolder:
    def __init__(
        self,
        intakes: IntakeService,
        folder: Callable[[], str | None],
        *,
        resolver: PathResolver,
        stable_for_s: float = STABLE_FOR_S,
        rescan_s: float = RESCAN_S,
        max_parallel: int = MAX_PARALLEL,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.intakes, self._folder_setting, self.resolver = intakes, folder, resolver
        self.stable_for_s, self.rescan_s, self.max_parallel, self._clock = stable_for_s, rescan_s, max_parallel, clock
        self._seen: dict[str, _Seen] = {}
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._observer: object | None = None
        self._observed: Path | None = None

    # The folder -----------------------------------------------------------------------------------------
    def folder(self) -> Path | None:
        value = self._folder_setting()
        if not value:
            return None
        try:
            return check_watch_folder(value, self.resolver)
        except ValueError as error:
            log.warning("The watch folder %s cannot be used: %s", value, error)
            return None

    # One pass -------------------------------------------------------------------------------------------
    def scan_once(self) -> ScanResult:
        result = ScanResult()
        folder = self.folder()
        if folder is None:
            self._seen.clear()
            return result
        now = self._clock()
        try:
            entries = [p for p in folder.iterdir() if is_candidate(p)]
        except OSError as error:
            log.warning("Cannot list the watch folder %s: %s", folder, error)
            return result
        names = {str(p) for p in entries}
        for gone in set(self._seen) - names:
            del self._seen[gone]
        for path in sorted(entries, key=lambda p: p.stat().st_mtime_ns if p.exists() else 0):
            try:
                stat = path.stat()
            except OSError:
                continue
            seen = self._seen.get(str(path))
            if seen is None or (seen.size, seen.mtime_ns) != (stat.st_size, stat.st_mtime_ns):
                self._seen[str(path)] = _Seen(stat.st_size, stat.st_mtime_ns, now)  # new, or still being written
                result.pending += 1
                continue
            if now - seen.since < self.stable_for_s or not _readable(path) or stat.st_size == 0:
                result.pending += 1
                continue
            if self.intakes.count_active() >= self.max_parallel:
                result.waiting += 1  # uploads and watch-folder copies share the limit
                continue
            outcome = self._take(folder, path, stat.st_size, stat.st_mtime_ns)
            self._seen.pop(str(path), None)
            if outcome:
                getattr(result, outcome).append(path.name)
        return result

    # One file -------------------------------------------------------------------------------------------
    def _take(self, folder: Path, path: Path, size: int, mtime_ns: int) -> str | None:
        """Copy, register and file away one stable file. Returns ``added``, ``duplicates``, ``failed`` or ``None`` (try later)."""
        intake_id = None
        try:
            intake = self.intakes.create(source_type="watch_folder", filename=path.name, size_bytes=size, mime_type=None)
            intake_id = intake["intake_id"]
            offset = 0
            with open(path, "rb") as source:
                while offset < size and (block := source.read(min(CHUNK_SIZE, size - offset))):  # never past the size seen
                    offset = self.intakes.append_chunk(intake_id, offset, block)
            after = path.stat()
            if (after.st_size, after.st_mtime_ns) != (size, mtime_ns) or offset != size:
                self.intakes.abort(intake_id)  # it changed while it was copied: not registered, looked at again later
                log.info("%s changed while it was being copied; it will be looked at again", path.name)
                return None
            done = self.intakes.complete(intake_id)
        except WeleError as error:
            if intake_id is not None:
                self._abort(intake_id)
            return self._fail(folder, path, error.code, error.message)
        except OSError as error:
            if intake_id is not None:
                self._abort(intake_id)
            if not path.exists():
                return None
            log.warning("Could not copy %s: %s", path, error)
            return self._fail(folder, path, "E_UPLOAD_INCOMPLETE", f"The file could not be read: {error.strerror or error}")
        target = "duplicates" if done.state == "duplicate" else "added"
        if self._move(folder, path, target) is not None:
            log.info("Watch folder: %s -> %s/", path.name, target)
        return target

    def _abort(self, intake_id: str) -> None:
        try:
            self.intakes.abort(intake_id)
        except WeleError:
            pass

    def _move(self, folder: Path, path: Path, subfolder: str) -> Path | None:
        """Move ``path`` into ``folder/subfolder`` without overwriting anything. The new path, or None if it could not be moved."""
        try:
            destination = unique_destination(folder / subfolder, path.name)
            shutil.move(str(path), str(destination))
            return destination
        except OSError as error:
            log.warning("Could not move %s into %s/: %s", path.name, subfolder, error)
            return None

    def _fail(self, folder: Path, path: Path, code: str, message: str) -> str:
        log.warning("Watch folder: %s failed: %s %s", path.name, code, message)
        moved = self._move(folder, path, "failed")
        if moved is not None:
            moved.with_name(moved.name + ".reason.txt").write_text(f"{code}: {message}\n", encoding="utf-8")
        return "failed"

    # The thread -----------------------------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="watch-folder", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self._unobserve()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._observe()
                result = self.scan_once()
            except Exception:  # keep watching whatever happens
                log.exception("Watch folder scan failed")
                result = ScanResult()
            busy = result.pending or result.waiting
            self._wake.wait(min(2.0, max(self.stable_for_s / 2, 0.05)) if busy else self.rescan_s)
            self._wake.clear()

    def _observe(self) -> None:
        folder = self.folder()
        if folder == self._observed:
            return
        self._unobserve()
        if folder is None:
            return
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer

            wake = self._wake

            class Handler(FileSystemEventHandler):
                def on_any_event(self, event: object) -> None:
                    wake.set()

            observer = Observer()
            observer.schedule(Handler(), str(folder), recursive=False)
            observer.start()
            self._observer, self._observed = observer, folder
            log.info("Watching %s", folder)
        except Exception as error:  # the periodic rescan still works
            log.warning("Filesystem events are not available for %s (%s); rescanning every %.0f s", folder, error, self.rescan_s)
            self._observed = folder

    def _unobserve(self) -> None:
        observer = self._observer
        if observer is not None:
            try:
                observer.stop()  # type: ignore[attr-defined]
                observer.join(timeout=5)  # type: ignore[attr-defined]
            except Exception:
                pass
        self._observer, self._observed = None, None
