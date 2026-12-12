"""Where a video's original file is, including originals moved to the archive folder (I12, WF-08 section 6).

``videos.original_path`` always keeps its logical path. When ``videos.original_location`` is ``archive`` the same relative path
is looked up under the archive root (``archive_root`` in the settings). If the archive folder isn't set or isn't connected the
lookup raises :class:`ArchiveUnavailableError`, which a stage turns into ``E_ARCHIVE_UNAVAILABLE``.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from wele.storage import app_settings
from wele.storage.db import connect
from wele.storage.paths import ArchiveUnavailableError, PathResolver

__all__ = ["ArchiveUnavailableError", "archive_resolver", "original_file"]


def archive_resolver(resolver: PathResolver, conn: sqlite3.Connection | None = None) -> PathResolver:
    """``resolver`` with the archive root from the settings."""
    if resolver.archive_root is not None:
        return resolver
    if conn is not None:
        root = app_settings.get_value(conn, "archive_root")
    else:
        with closing(connect(resolver.db_path)) as own:
            root = app_settings.get_value(own, "archive_root")
    return PathResolver(resolver.data_root, root) if root else resolver


def original_file(resolver: PathResolver, video: sqlite3.Row | dict[str, Any], conn: sqlite3.Connection | None = None) -> Path:
    """The original's file path, wherever it lives now. Raises :class:`ArchiveUnavailableError` for an archived original
    whose archive isn't reachable."""
    if video["original_location"] == "archive":
        return archive_resolver(resolver, conn).physical(video["original_path"], archived=True)
    return resolver.physical(video["original_path"])
