"""Work the API process does on its own clock: the watch folder and the sweepers.

Sweepers (WF-01, SSE_EVENTS "Source"):
    * intakes with no progress for 24 h are expired and their staged bytes deleted;
    * staging folders that belong to no live intake and are older than 24 h are deleted;
    * ``job_events`` older than 90 days are deleted;
    * the retention rules of :mod:`wele.storage.retention` (ADR-0023, ADR-0024).
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from datetime import timedelta

from wele.api.state import ApiState
from wele.storage import app_settings, retention
from wele.storage.db import connect
from wele.timeutil import to_iso, utc_now
from wele.watch import WatchFolder

log = logging.getLogger("wele.api")

SWEEP_EVERY_S = 600.0
EVENT_RETENTION_DAYS = 90
STAGING_MAX_AGE_S = 24 * 3600


def sweep_once(state: ApiState) -> dict[str, int]:
    """One pass of every sweeper. Returns what each one removed."""
    assert state.intakes is not None
    expired = state.intakes.expire_stale()
    cutoff = to_iso(utc_now() - timedelta(days=EVENT_RETENTION_DAYS))
    from contextlib import closing

    with closing(connect(state.resolver.db_path)) as conn:
        events = conn.execute("DELETE FROM job_events WHERE created_at < ?", (cutoff,)).rowcount
        live = {r[0] for r in conn.execute("SELECT intake_id FROM intakes WHERE state IN ('receiving', 'verifying', 'downloading')")}
        kept = retention.sweep(conn)  # ADR-0023 and ADR-0024: network events, lease requests, old intakes, question history
    orphans = 0
    staging = state.resolver.physical("local-storage/staging")
    if staging.is_dir():
        for folder in staging.iterdir():
            if folder.is_dir() and folder.name not in live and time.time() - folder.stat().st_mtime > STAGING_MAX_AGE_S:
                shutil.rmtree(folder, ignore_errors=True)
                orphans += 1
    if any(kept.values()):
        log.info("Retention: removed %s", ", ".join(f"{n} {name}" for name, n in kept.items() if n))
    if expired or events or orphans:
        log.info("Sweep: %d intake(s) expired, %d event(s) older than %d days removed, %d orphan staging folder(s) removed",
                 expired, events, EVENT_RETENTION_DAYS, orphans)
    return {"intakes_expired": expired, "events_removed": events, "staging_removed": orphans,
            **{f"retention_{name}": n for name, n in kept.items()}}


class Background:
    def __init__(self, state: ApiState, *, sweep_every_s: float = SWEEP_EVERY_S) -> None:
        assert state.intakes is not None
        self.state, self.sweep_every_s = state, sweep_every_s
        self.watch = WatchFolder(state.intakes, lambda: app_settings.read_value_if_available(state.resolver.db_path, "watch_folder"),
                                 resolver=state.resolver)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sweep_loop, name="sweeper", daemon=True)

    def start(self) -> None:
        self.watch.start()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.watch.stop()
        self._thread.join(timeout=5)

    def _sweep_loop(self) -> None:
        while not self._stop.is_set():
            try:
                sweep_once(self.state)
            except Exception:
                log.exception("Sweep failed")
            self._stop.wait(self.sweep_every_s)
