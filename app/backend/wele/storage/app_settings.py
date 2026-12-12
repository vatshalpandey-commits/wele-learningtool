"""Runtime settings kept in the ``app_settings`` table (key, JSON value, updated_at).

These are the choices made in the Settings page, not in ``.env``. Only keys that differ from the
default are stored; everything else reads as its default. The keys and defaults are the ``Settings``
schema in specs/api/schemas/api.schema.json (ADR-0012).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from wele.storage.db import connect, transaction
from wele.timeutil import utc_now_iso

DEFAULTS: dict[str, Any] = {
    "foreign_models_policy": "evict",
    "near_duplicate_threshold": 0.90,
    "storage_budget_gb": None,
    "storage_warn_pct": 80,
    "archive_root": None,
    "romanized_answers": "native",
    "rerank_enabled": False,
    "offline_guard_enabled": True,
    "voice_auto_send": False,
    "watch_folder": None,
    "backup_folder": None,
    "backup_time": None,
    "backup_keep": 7,
    "qa_history_days": None,  # ADR-0023: keep question history forever until the user picks 365 or 90
    "backup_include_media": False,  # ADR-0026
    "ui_locale": None,  # ADR-0028: follow the browser
}


def get_all(conn: sqlite3.Connection) -> dict[str, Any]:
    """Every known setting: the stored value, or the default."""
    values = dict(DEFAULTS)
    for row in conn.execute("SELECT key, value FROM app_settings"):
        if row["key"] in values:
            values[row["key"]] = json.loads(row["value"])
    return values


def get_value(conn: sqlite3.Connection, key: str) -> Any:
    if key not in DEFAULTS:
        raise KeyError(f"Unknown setting {key!r}")
    row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
    return DEFAULTS[key] if row is None else json.loads(row["value"])


def set_values(conn: sqlite3.Connection, values: dict[str, Any]) -> None:
    """Store several settings in one short transaction."""
    unknown = sorted(set(values) - set(DEFAULTS))
    if unknown:
        raise KeyError(f"Unknown setting(s): {', '.join(unknown)}")
    now = utc_now_iso()
    with transaction(conn):
        for key, value in values.items():
            conn.execute(
                "INSERT INTO app_settings (key, value, updated_at) VALUES (?, ?, ?)"
                " ON CONFLICT (key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                (key, json.dumps(value), now),
            )


def read_value_if_available(db_path: Path | str, key: str) -> Any:
    """Read one setting without creating or migrating anything.

    Used at process start (the offline guard must be decided before any ML library is imported).
    Returns the default when the database or the table does not exist yet.
    """
    default = DEFAULTS[key]
    if not Path(db_path).is_file():
        return default
    try:
        conn = connect(db_path, read_only=True)
        try:
            row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
        finally:
            conn.close()
    except sqlite3.Error:
        return default
    return default if row is None else json.loads(row["value"])
