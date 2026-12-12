"""Path resolver (M10): logical paths <-> physical paths (ASSET_STORAGE_LAYOUT "Path rules").

SQLite, Qdrant and the artifacts store *logical* paths that start with ``local-storage/`` and use
forward slashes. This module swaps that prefix for ``WELE_DATA_ROOT``, so the data folder can move
without rewriting any record. It is the only place that turns a logical path into a file path:

* a path that resolves outside its root is rejected (traversal, junctions, symlinks);
* names are ASCII only, ``[A-Za-z0-9_./-]`` exactly like ``logical_path`` in common.schema.json,
  so Tamil, Hindi and Malayalam filenames never reach the disk (they stay in SQLite);
* originals that were archived (I12) resolve under the archive root with the same relative path.

Never hard-code a data path elsewhere. Go through a :class:`PathResolver`.
"""

from __future__ import annotations

import os
import re
import shutil
import uuid
from pathlib import Path

from wele.config import Settings, is_inside_onedrive

LOGICAL_ROOT = "local-storage"
LOGICAL_PREFIX = LOGICAL_ROOT + "/"
# Same pattern as `logical_path` in specs/data-contracts/schemas/common.schema.json.
LOGICAL_PATH_RE = re.compile(r"^local-storage/[A-Za-z0-9_./-]+$")
_ORIGINAL_RE = re.compile(
    r"^videos/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/source\.[a-z0-9]+$"
)
_WINDOWS_DEVICE_NAMES = frozenset(
    {"con", "prn", "aux", "nul"} | {f"com{i}" for i in range(1, 10)} | {f"lpt{i}" for i in range(1, 10)}
)
MAX_PHYSICAL_PATH = 259  # the Windows path limit (the longest WeLe path is about 140 characters)

DB_LOGICAL_PATH = "local-storage/db/wele.sqlite3"
TMP_LOGICAL_PATH = "local-storage/tmp"

# The directory map of ASSET_STORAGE_LAYOUT (folders only; the per-video folders appear on demand).
LAYOUT_DIRS: tuple[str, ...] = (
    "videos",
    "audio",
    "frames",
    "artifacts",
    "staging",
    "tmp",
    "db",
    "qdrant/storage",
    "qdrant/snapshots",
    "bundles",
    "diagnostics",
    "bakeoff/gold",
    "bakeoff/frames",
    "bakeoff/queries",
    "bakeoff/runs",
    "logs",
)


class PathError(ValueError):
    """A path was refused."""


class UnsafePathError(PathError):
    """The path is not a valid logical path, or it resolves outside its root."""


class NonAsciiPathError(PathError):
    """Names on disk are ASCII only. Original filenames stay in SQLite."""


class OneDriveRootError(PathError):
    """The data root sits inside a OneDrive folder (R6)."""


class ArchiveUnavailableError(PathError):
    """The archive root isn't set or isn't reachable (E_ARCHIVE_UNAVAILABLE, I12)."""


def _real(path: Path | str) -> Path:
    return Path(os.path.realpath(path))


def _within(path: Path, root: Path) -> bool:
    child, parent = os.path.normcase(str(path)), os.path.normcase(str(root))
    return child == parent or child.startswith(parent.rstrip("\\/") + os.sep)


class PathResolver:
    def __init__(self, data_root: Path | str, archive_root: Path | str | None = None) -> None:
        data_root = Path(os.path.abspath(data_root))
        if is_inside_onedrive(data_root):
            raise OneDriveRootError(
                f"The data root {data_root} is inside a OneDrive folder. Keep WELE_DATA_ROOT outside "
                "OneDrive (for example <repo>/local-storage); sync can corrupt SQLite and media files."
            )
        self._data_root = data_root
        self._data_real = _real(data_root)
        self._archive_root: Path | None = None
        self._archive_real: Path | None = None
        if archive_root:
            archive_root = Path(os.path.abspath(archive_root))
            archive_real = _real(archive_root)
            if _within(archive_real, self._data_real) or _within(self._data_real, archive_real):
                raise PathError("The archive root must not be inside the data root, or contain it")
            self._archive_root, self._archive_real = archive_root, archive_real

    @classmethod
    def from_settings(cls, settings: Settings, archive_root: Path | str | None = None) -> PathResolver:
        return cls(settings.data_root, archive_root)

    @property
    def data_root(self) -> Path:
        return self._data_root

    @property
    def archive_root(self) -> Path | None:
        return self._archive_root

    @property
    def db_path(self) -> Path:
        return self.physical(DB_LOGICAL_PATH)

    @property
    def tmp_dir(self) -> Path:
        return self.physical(TMP_LOGICAL_PATH)

    # Logical -> physical ----------------------------------------------------------------------------
    def check_logical(self, logical: str) -> str:
        """Validate a logical path and return the part after ``local-storage/`` ('' for the root)."""
        if not isinstance(logical, str) or "\x00" in logical:
            raise UnsafePathError(f"Not a logical path: {logical!r}")
        if logical in (LOGICAL_ROOT, LOGICAL_PREFIX):
            return ""
        if not LOGICAL_PATH_RE.fullmatch(logical):
            if not logical.isascii():
                raise NonAsciiPathError(
                    f"Names on disk are ASCII only; {logical!r} contains other characters"
                )
            raise UnsafePathError(
                f"{logical!r} is not a logical path: it must start with 'local-storage/' and use only "
                "letters, digits, '_', '-', '.' and '/'"
            )
        relative = logical[len(LOGICAL_PREFIX):].removesuffix("/")
        for part in relative.split("/"):
            if part in ("", ".", ".."):
                raise UnsafePathError(f"{logical!r} has an empty, '.' or '..' segment")
            if part.endswith("."):
                raise UnsafePathError(f"{logical!r}: Windows drops a trailing '.' from {part!r}")
            if part.split(".")[0].lower() in _WINDOWS_DEVICE_NAMES:
                raise UnsafePathError(f"{logical!r}: {part!r} is a reserved Windows device name")
        return relative

    def physical(self, logical: str, *, archived: bool = False) -> Path:
        """The file path for ``logical``. ``archived=True`` is for an original whose
        ``videos.original_location`` is ``archive`` (I12): same relative path, under the archive root."""
        relative = self.check_logical(logical)
        if archived:
            if not _ORIGINAL_RE.fullmatch(relative):
                raise UnsafePathError("Only an original (videos/<video_id>/source.<ext>) can be archived")
            if self._archive_root is None or self._archive_real is None:
                raise ArchiveUnavailableError("No archive folder is set. Choose one in Settings -> Storage")
            if not self._archive_real.is_dir():
                raise ArchiveUnavailableError(
                    f"The archive folder {self._archive_root} isn't reachable. Connect the drive and retry"
                )
            return self._join(self._archive_root, self._archive_real, relative)
        return self._join(self._data_root, self._data_real, relative)

    @staticmethod
    def _join(root: Path, root_real: Path, relative: str) -> Path:
        candidate = root.joinpath(*relative.split("/")) if relative else root
        resolved = _real(candidate)
        if not _within(resolved, root_real):
            raise UnsafePathError(f"{relative!r} resolves outside its root ({resolved})")
        if len(str(resolved)) > MAX_PHYSICAL_PATH:
            raise UnsafePathError(f"The path is longer than {MAX_PHYSICAL_PATH} characters: {resolved}")
        return resolved

    # Physical -> logical ----------------------------------------------------------------------------
    def logical(self, physical: Path | str) -> str:
        """The logical path of a file under the data root (or an archived original under the archive root)."""
        resolved = _real(physical)
        for root_real, is_archive in ((self._data_real, False), (self._archive_real, True)):
            if root_real is None or not _within(resolved, root_real):
                continue
            relative = resolved.relative_to(root_real).as_posix()
            if relative == ".":
                relative = ""
            if is_archive and not _ORIGINAL_RE.fullmatch(relative):
                raise UnsafePathError(f"{physical} is in the archive folder but is not an archived original")
            logical = f"{LOGICAL_PREFIX}{relative}" if relative else LOGICAL_ROOT
            self.check_logical(logical)  # ASCII and shape
            return logical
        raise UnsafePathError(f"{physical} is outside the data root")

    def contains(self, path: Path | str) -> bool:
        resolved = _real(path)
        return _within(resolved, self._data_real) or bool(
            self._archive_real is not None and _within(resolved, self._archive_real)
        )

    # Creating things --------------------------------------------------------------------------------
    def ensure_layout(self) -> list[Path]:
        """Create the data root and its standard folders. Returns the folders that were created."""
        created: list[Path] = []
        self._data_root.mkdir(parents=True, exist_ok=True)
        for name in LAYOUT_DIRS:
            folder = self.physical(f"{LOGICAL_PREFIX}{name}")
            if not folder.exists():
                folder.mkdir(parents=True, exist_ok=True)
                created.append(folder)
        return created

    def mkdir(self, logical: str) -> Path:
        folder = self.physical(logical)
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def new_tmp_path(self, suffix: str = ".part") -> Path:
        """A fresh name in ``tmp/`` (same volume as the data, so a rename into place is atomic)."""
        if not re.fullmatch(r"(\.[A-Za-z0-9]{1,12})?", suffix):
            raise UnsafePathError(f"Bad temporary file suffix {suffix!r}")
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        return self.tmp_dir / f"{uuid.uuid4()}{suffix}"

    def write_atomic(self, logical: str, data: bytes) -> Path:
        """Write ``data`` into ``tmp/`` first, then rename it into place (ASSET_STORAGE_LAYOUT, atomic writes)."""
        destination = self.physical(logical)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.new_tmp_path()
        try:
            with open(temporary, "xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination

    def empty_tmp(self) -> int:
        """Delete everything in ``tmp/`` (the worker does this at start). Returns how many entries went."""
        folder = self.tmp_dir
        if not folder.is_dir():
            return 0
        removed = 0
        for entry in folder.iterdir():
            try:
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
                removed += 1
            except OSError:
                continue  # in use by something else; the next start tries again
        return removed
