"""Disk use per video and asset class (I12, WF-08 section 6) and the storage budget.

``storage_usage`` holds one row per (video, class): ``source``, ``playback``, ``audio``, ``frames``, ``artifacts``. It is
refreshed after every stage of a job and by a daily scan. The budget is ``storage_budget_gb`` (default: 70 % of the drive's
free space on first use, rounded down to 10 GB); ``level`` is ``warn`` from ``storage_warn_pct`` and ``critical`` from 95 %.
An original in the archive folder is not counted: it is no longer in the data root.
"""

from __future__ import annotations

import logging
import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from wele.storage import app_settings
from wele.storage.paths import PathResolver
from wele.timeutil import utc_now_iso

log = logging.getLogger("wele.storage")

CLASSES = ("source", "playback", "audio", "frames", "artifacts")
GB = 1_000_000_000
CRITICAL_PCT = 95
DEFAULT_BUDGET_SHARE = 0.70
TOP_VIDEOS = 20


def tree_bytes(path: Path) -> int:
    total = 0
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        return 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def measure_video(resolver: PathResolver, video: sqlite3.Row | dict[str, Any]) -> dict[str, int]:
    """Bytes per class for one video, from the files on disk."""
    video_id = video["video_id"]
    folder = resolver.physical(f"local-storage/videos/{video_id}")
    source = 0
    if folder.is_dir():
        for entry in folder.iterdir():
            if entry.is_file() and entry.name.startswith("source."):
                source += entry.stat().st_size
    playback = 0
    if folder.is_dir():
        playback = sum(e.stat().st_size for e in folder.iterdir() if e.is_file() and not e.name.startswith("source."))
    return {
        "source": source,
        "playback": playback,
        "audio": tree_bytes(resolver.physical(f"local-storage/audio/{video_id}")),
        "frames": tree_bytes(resolver.physical(f"local-storage/frames/{video_id}")),
        "artifacts": tree_bytes(resolver.physical(f"local-storage/artifacts/{video_id}")),
    }


def record_video(conn: sqlite3.Connection, resolver: PathResolver, video_id: str) -> dict[str, int] | None:
    row = conn.execute("SELECT video_id FROM videos WHERE video_id = ?", (video_id,)).fetchone()
    if row is None:
        return None
    sizes = measure_video(resolver, row)
    now = utc_now_iso()
    for asset_class, size in sizes.items():
        conn.execute(
            "INSERT INTO storage_usage (video_id, asset_class, bytes, measured_at) VALUES (?, ?, ?, ?)"
            " ON CONFLICT (video_id, asset_class) DO UPDATE SET bytes = excluded.bytes, measured_at = excluded.measured_at",
            (video_id, asset_class, size, now))
    conn.commit()
    return sizes


def scan_all(conn: sqlite3.Connection, resolver: PathResolver) -> int:
    """The daily scan: measure every video again. Returns how many were measured."""
    ids = [r["video_id"] for r in conn.execute("SELECT video_id FROM videos")]
    for video_id in ids:
        record_video(conn, resolver, video_id)
    return len(ids)


def default_budget_gb(free_bytes: int) -> int:
    """70 % of the free space, rounded down to the nearest 10 GB (at least 10)."""
    return max(10, int(free_bytes * DEFAULT_BUDGET_SHARE // GB) // 10 * 10)


def ensure_budget(conn: sqlite3.Connection, resolver: PathResolver) -> int:
    """The budget in GB. Set to the default (and stored) the first time it is needed."""
    value = app_settings.get_value(conn, "storage_budget_gb")
    if value:
        return int(value)
    free = shutil.disk_usage(resolver.data_root).free
    gb = default_budget_gb(free)
    app_settings.set_values(conn, {"storage_budget_gb": gb})
    return gb


def level_for(used: int, budget_bytes: int | None, warn_pct: int) -> str:
    if not budget_bytes:
        return "ok"
    pct = used * 100 / budget_bytes
    return "critical" if pct >= CRITICAL_PCT else "warn" if pct >= warn_pct else "ok"


def summary(conn: sqlite3.Connection, resolver: PathResolver) -> dict[str, Any]:
    """The ``StorageSummary`` of the API."""
    budget_gb = ensure_budget(conn, resolver)
    by_class = {c: 0 for c in CLASSES}
    for row in conn.execute("SELECT asset_class, SUM(bytes) AS total FROM storage_usage GROUP BY asset_class"):
        by_class[row["asset_class"]] = int(row["total"] or 0)
    used = sum(by_class.values())
    top = [{"video_id": r["video_id"], "title": r["title"], "bytes": int(r["total"])}
           for r in conn.execute(
               "SELECT u.video_id, v.title, SUM(u.bytes) AS total FROM storage_usage u JOIN videos v USING (video_id)"
               " GROUP BY u.video_id ORDER BY total DESC, v.title LIMIT ?", (TOP_VIDEOS,))]
    budget = budget_gb * GB
    warn_pct = int(app_settings.get_value(conn, "storage_warn_pct"))
    return {"budget_bytes": budget, "used_bytes": used, "free_disk_bytes": shutil.disk_usage(resolver.data_root).free,
            "level": level_for(used, budget, warn_pct), "by_class": by_class, "top_videos": top}


def check_warning(conn: sqlite3.Connection, resolver: PathResolver) -> str | None:
    """Emit a ``storage_warning`` event when the level has risen since the last one. Returns the level that was announced."""
    from wele.worker.events import emit_event

    current = summary(conn, resolver)
    level = current["level"]
    last = conn.execute("SELECT data FROM job_events WHERE event_type = 'storage_warning' ORDER BY event_id DESC LIMIT 1").fetchone()
    previous = "ok"
    if last is not None and last["data"]:
        import json

        previous = json.loads(last["data"]).get("level", "ok")
    order = {"ok": 0, "warn": 1, "critical": 2}
    if level == "ok" or order[level] <= order[previous]:
        if level == "ok" and previous != "ok":  # back under the line: the next crossing warns again
            emit_event(conn, "storage_warning", "Storage is back under the warning level", level="info",
                       data={"level": "ok", "used_bytes": current["used_bytes"], "budget_bytes": current["budget_bytes"]})
            conn.commit()
        return None
    pct = current["used_bytes"] * 100 // max(1, current["budget_bytes"])
    emit_event(conn, "storage_warning", f"The library uses {pct}% of its storage budget", level="warning",
               data={"level": level, "used_bytes": current["used_bytes"], "budget_bytes": current["budget_bytes"]})
    conn.commit()
    return level
