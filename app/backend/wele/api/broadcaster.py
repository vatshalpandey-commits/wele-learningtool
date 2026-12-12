"""One event poller per API process (ADR-0024, audit ARCH-01, remediation 1.9).

Before, every open ``/events`` stream opened a SQLite connection four times a second to look for new rows, so ten
open tabs meant forty connections a second while nothing happened. Now one thread holds one read-only connection and
checks ``PRAGMA data_version`` every ``poll_s``; that number changes only when another connection commits. Only then
does it read ``MAX(event_id)``, and when that moved it wakes the streams waiting in :meth:`EventBroadcaster.wait`.
A stream queries ``job_events`` only after it was woken (or to replay after ``Last-Event-ID``).
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
from pathlib import Path

log = logging.getLogger("wele.api")


class EventBroadcaster:
    def __init__(self, db_path: Path, *, poll_s: float = 0.1) -> None:
        self.db_path, self.poll_s = Path(db_path), poll_s
        self._latest = 0
        self._lock = threading.Lock()
        self._waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connections_opened = 0  # for the tests and /health-style diagnostics

    # The poller ----------------------------------------------------------------------------------------------
    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
        conn.execute("PRAGMA query_only = 1")
        self.connections_opened += 1
        return conn

    def _read_latest(self, conn: sqlite3.Connection) -> int:
        return int(conn.execute("SELECT COALESCE(MAX(event_id), 0) FROM job_events").fetchone()[0])

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            ready = threading.Event()
            self._thread = threading.Thread(target=self._run, args=(ready,), name="event-broadcaster", daemon=True)
            self._thread.start()
        ready.wait(5.0)  # the first MAX(event_id) is known before any stream waits

    def _run(self, ready: threading.Event) -> None:
        conn: sqlite3.Connection | None = None
        version: int | None = None
        while not self._stop.is_set():
            try:
                if conn is None:
                    conn = self._open()
                    version = None
                now = int(conn.execute("PRAGMA data_version").fetchone()[0])
                if now != version:
                    version = now
                    latest = self._read_latest(conn)
                    if latest != self._latest:
                        self._latest = latest
                        self._wake()
            except sqlite3.Error as error:
                log.warning("Event poller: %s; reconnecting", error)
                if conn is not None:
                    conn.close()
                conn = None
            ready.set()
            self._stop.wait(self.poll_s)
        if conn is not None:
            conn.close()

    def _wake(self) -> None:
        with self._lock:
            waiters = list(self._waiters)
        for loop, event in waiters:
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:  # the stream's event loop has closed
                pass

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        self._wake()

    # For the streams -----------------------------------------------------------------------------------------
    @property
    def latest(self) -> int:
        """The newest ``event_id`` the poller has seen."""
        return self._latest

    async def wait(self, after: int, timeout: float) -> int:
        """Return as soon as an event newer than ``after`` exists, or after ``timeout`` seconds. Returns :attr:`latest`."""
        self.start()
        if self._latest > after:
            return self._latest
        event = asyncio.Event()
        entry = (asyncio.get_running_loop(), event)
        with self._lock:
            self._waiters.add(entry)
        try:
            if self._latest <= after:  # checked again now that a wake-up cannot be missed
                try:
                    await asyncio.wait_for(event.wait(), timeout)
                except TimeoutError:
                    pass
        finally:
            with self._lock:
                self._waiters.discard(entry)
        return self._latest
