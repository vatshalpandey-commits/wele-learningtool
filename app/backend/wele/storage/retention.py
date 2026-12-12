"""What the library forgets, and when (ADR-0023, ADR-0024; audit ARCH-05, SEC-11).

Run by the API's sweeper (``wele.api.background``) every ten minutes; each rule is idempotent and uses an index from
migration ``0003_retention``:

* ``network_events`` older than 30 days;
* GPU lease requests that were granted or abandoned more than a day ago;
* intakes that ended (registered, duplicate, aborted, expired, failed) more than 90 days ago, unless a job still
  names them;
* finished question turns older than the ``qa_history_days`` setting (90 or 365; ``null`` keeps them forever), with
  their events. A queued or running turn is never touched.

``job_events`` older than 90 days are deleted by the sweeper itself.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

from wele.storage import app_settings
from wele.storage.db import transaction
from wele.timeutil import to_iso, utc_now

NETWORK_EVENT_DAYS = 30
LEASE_REQUEST_DAYS = 1
INTAKE_DAYS = 90
TERMINAL_INTAKES = ("registered", "duplicate", "aborted", "expired", "failed")


def sweep(conn: sqlite3.Connection, now: datetime | None = None) -> dict[str, int]:
    """One pass of every rule. Returns how many rows each removed."""
    moment = now or utc_now()

    def before(days: int) -> str:
        return to_iso(moment - timedelta(days=days))

    removed: dict[str, int] = {}
    with transaction(conn):
        removed["network_events"] = conn.execute("DELETE FROM network_events WHERE created_at < ?",
                                                 (before(NETWORK_EVENT_DAYS),)).rowcount
        removed["gpu_lease_requests"] = conn.execute(
            "DELETE FROM gpu_lease_requests WHERE requested_at < ? AND (granted_at IS NOT NULL OR abandoned_at IS NOT NULL)",
            (before(LEASE_REQUEST_DAYS),)).rowcount
        marks = ", ".join("?" for _ in TERMINAL_INTAKES)
        removed["intakes"] = conn.execute(
            f"DELETE FROM intakes WHERE state IN ({marks}) AND updated_at < ?"
            " AND intake_id NOT IN (SELECT intake_id FROM jobs WHERE intake_id IS NOT NULL)",
            (*TERMINAL_INTAKES, before(INTAKE_DAYS))).rowcount
        days = app_settings.get_value(conn, "qa_history_days")
        removed["qa_turns"] = 0
        if days:
            cutoff = before(int(days))
            old = "SELECT turn_id FROM qa_turns WHERE status IN ('completed', 'failed') AND created_at < ?"
            conn.execute(f"DELETE FROM job_events WHERE turn_id IN ({old})", (cutoff,))
            removed["qa_turns"] = conn.execute("DELETE FROM qa_turns WHERE status IN ('completed', 'failed') AND created_at < ?",
                                               (cutoff,)).rowcount
    return removed
