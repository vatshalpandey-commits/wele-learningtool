"""Writing to ``job_events``: the SSE feed and the error log (SSE_EVENTS.md)."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from wele.timeutil import utc_now_iso


def emit_event(
    conn: sqlite3.Connection,
    event_type: str,
    message: str,
    *,
    level: str = "info",
    job_id: str | None = None,
    video_id: str | None = None,
    intake_id: str | None = None,
    turn_id: str | None = None,
    stage: str | None = None,
    data: dict[str, Any] | None = None,
) -> int:
    """Insert one event and return its ``event_id`` (also the SSE event ID)."""
    cursor = conn.execute(
        "INSERT INTO job_events (job_id, video_id, intake_id, turn_id, stage, level, event_type, message, data,"
        " created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (job_id, video_id, intake_id, turn_id, stage, level, event_type, message,
         json.dumps(data or {}, ensure_ascii=False), utc_now_iso()),
    )
    return int(cursor.lastrowid or 0)
