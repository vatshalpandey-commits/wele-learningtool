"""The GPU lease (AD-02, WF-06 section 4). One library, used by the worker and the API.

Only one holder at a time uses the GPU. The state is two SQLite tables, so both processes see the
same truth:

* ``gpu_lease``: one row (``gpu0``): who holds it, until when, and ``generation``.
* ``gpu_lease_requests``: who is waiting.

The rules:

* **Request.** A holder inserts a request before each batch (worker, priority 100) or each answer
  (API, priority 200).
* **Grant.** The lease goes to the waiting request with the highest priority, then the oldest, as
  soon as it is free. Granting adds 1 to ``generation`` and sets a 30 s expiry. Whoever polls first
  performs the grant, in one write transaction, so two processes can never both win.
* **Renew / release / expire.** The holder renews while it works and releases when done. A lease
  that is not renewed simply runs out, and the next request takes it over.
* **Fencing.** ``generation`` is the fencing token. A holder whose lease expired and was taken over
  holds a stale generation: its renew, release and verify calls fail with :class:`LeaseLost`, so it
  stops instead of using a GPU that now belongs to someone else.
* **Preemption.** A worker checks :meth:`GpuLease.higher_priority_waiting` at every batch boundary
  and releases if an answer is waiting.

Every method opens a short-lived connection, so the object is safe to share between threads.
"""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from wele.storage.db import connect, transaction
from wele.timeutil import to_iso, utc_now

LEASE_NAME = "gpu0"
WORKER_PRIORITY = 100  # worker batches
API_PRIORITY = 200  # API answers and LLM time-parsing fallbacks
DEFAULT_TTL_S = 30.0
# A request that is still waiting after this long belongs to a requester that died (an API request
# waits 45 s at most, a worker request 10 minutes), so it is dropped instead of blocking the queue.
STALE_API_REQUEST_S = 90.0
STALE_WORKER_REQUEST_S = 1200.0

Kind = Literal["worker", "api"]


class LeaseError(Exception):
    pass


class LeaseTimeout(LeaseError):
    """Waited too long for the lease (E_LEASE_TIMEOUT)."""


class LeaseLost(LeaseError):
    """The lease expired or was taken over: the holder must stop using the GPU."""


@dataclass(frozen=True)
class Lease:
    """What a holder keeps. ``generation`` is the fencing token."""

    holder_kind: str
    holder_id: str
    purpose: str
    generation: int
    expires_at: str
    request_id: str


@dataclass(frozen=True)
class LeaseState:
    holder_kind: str | None  # None when free (or expired)
    holder_id: str | None
    purpose: str | None
    generation: int
    acquired_at: str | None
    expires_at: str | None
    waiting: int  # requests still waiting

    @property
    def free(self) -> bool:
        return self.holder_kind is None


class GpuLease:
    def __init__(
        self,
        db_path: Path | str,
        *,
        kind: Kind,
        holder_id: str,
        ttl_s: float = DEFAULT_TTL_S,
        clock: Callable[[], datetime] = utc_now,
        stale_api_request_s: float = STALE_API_REQUEST_S,
        stale_worker_request_s: float = STALE_WORKER_REQUEST_S,
    ) -> None:
        self._db_path = db_path
        self.kind: Kind = kind
        self.holder_id = holder_id
        self.ttl_s = ttl_s
        self._clock = clock
        self._stale_api_s = stale_api_request_s
        self._stale_worker_s = stale_worker_request_s

    # Helpers --------------------------------------------------------------------------------------------
    def _conn(self) -> closing[sqlite3.Connection]:
        return closing(connect(self._db_path))

    def _now(self) -> datetime:
        return self._clock()

    @property
    def default_priority(self) -> int:
        return API_PRIORITY if self.kind == "api" else WORKER_PRIORITY

    def _live(self, now: datetime) -> tuple[str, tuple[str, str]]:
        """SQL for "still waiting and not stale", with its parameters."""
        return (
            "granted_at IS NULL AND abandoned_at IS NULL AND"
            " ((requester_kind = 'api' AND requested_at >= ?) OR (requester_kind = 'worker' AND requested_at >= ?))",
            (to_iso(now - timedelta(seconds=self._stale_api_s)), to_iso(now - timedelta(seconds=self._stale_worker_s))),
        )

    def _reap_stale_requests(self, conn: sqlite3.Connection, now: datetime) -> None:
        live_sql, live_params = self._live(now)
        conn.execute(
            f"UPDATE gpu_lease_requests SET abandoned_at = ? WHERE granted_at IS NULL AND abandoned_at IS NULL"
            f" AND NOT ({live_sql})",
            (to_iso(now), *live_params),
        )

    @staticmethod
    def _is_free(row: sqlite3.Row, now_iso: str) -> bool:
        return row["holder_kind"] is None or row["expires_at"] is None or row["expires_at"] <= now_iso

    # Request and grant ----------------------------------------------------------------------------------
    def request(self, purpose: str, priority: int | None = None) -> str:
        """Join the queue. Returns the request ID to pass to :meth:`try_grant`."""
        request_id = str(uuid.uuid4())
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO gpu_lease_requests (request_id, requester_kind, requester_id, purpose, priority,"
                " requested_at) VALUES (?, ?, ?, ?, ?, ?)",
                (request_id, self.kind, self.holder_id, purpose,
                 self.default_priority if priority is None else priority, to_iso(self._now())),
            )
        return request_id

    def try_grant(self, request_id: str) -> Lease | None:
        """Grant the lease to this request if it is free and this request is first in line, else None."""
        now = self._now()
        now_iso = to_iso(now)
        with self._conn() as conn, transaction(conn):
            mine = conn.execute(
                "SELECT * FROM gpu_lease_requests WHERE request_id = ?", (request_id,)
            ).fetchone()
            if mine is None:
                raise LeaseError(f"Unknown lease request {request_id}")
            row = conn.execute("SELECT * FROM gpu_lease WHERE lease_name = ?", (LEASE_NAME,)).fetchone()
            if mine["granted_at"] is not None:  # asked twice: hand back the lease if it is still ours
                if row["holder_id"] == self.holder_id and not self._is_free(row, now_iso):
                    return self._as_lease(row, request_id)
                raise LeaseLost(f"Request {request_id} was granted earlier and that lease is gone")
            if mine["abandoned_at"] is not None:
                raise LeaseError(f"Request {request_id} was abandoned")
            self._reap_stale_requests(conn, now)
            if not self._is_free(row, now_iso):
                return None
            first = conn.execute(
                "SELECT request_id FROM gpu_lease_requests WHERE granted_at IS NULL AND abandoned_at IS NULL"
                " ORDER BY priority DESC, requested_at ASC, rowid ASC LIMIT 1"
            ).fetchone()
            if first is None or first["request_id"] != request_id:
                return None
            generation = row["generation"] + 1
            expires_at = to_iso(now + timedelta(seconds=self.ttl_s))
            conn.execute(
                "UPDATE gpu_lease SET holder_kind = ?, holder_id = ?, purpose = ?, generation = ?,"
                " acquired_at = ?, heartbeat_at = ?, expires_at = ? WHERE lease_name = ?",
                (mine["requester_kind"], mine["requester_id"], mine["purpose"], generation, now_iso, now_iso,
                 expires_at, LEASE_NAME),
            )
            conn.execute("UPDATE gpu_lease_requests SET granted_at = ? WHERE request_id = ?", (now_iso, request_id))
            return Lease(mine["requester_kind"], mine["requester_id"], mine["purpose"], generation, expires_at, request_id)

    @staticmethod
    def _as_lease(row: sqlite3.Row, request_id: str) -> Lease:
        return Lease(row["holder_kind"], row["holder_id"], row["purpose"], row["generation"], row["expires_at"], request_id)

    def acquire(
        self,
        purpose: str,
        *,
        timeout_s: float,
        priority: int | None = None,
        poll_s: float = 0.25,
        on_waiting: Callable[[], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> Lease:
        """Request the lease and wait for it. Raises :class:`LeaseTimeout` after ``timeout_s``.

        ``on_waiting`` is called once, the first time the lease is not available (the caller emits
        its ``lease_waiting`` event there).
        """
        request_id = self.request(purpose, priority)
        deadline = time.monotonic() + timeout_s
        announced = False
        try:
            while True:
                lease = self.try_grant(request_id)
                if lease is not None:
                    return lease
                if not announced and on_waiting is not None:
                    announced = True
                    on_waiting()
                if time.monotonic() >= deadline:
                    raise LeaseTimeout(f"Waited {timeout_s:g} s for the GPU lease ({purpose})")
                sleep(poll_s)
        except BaseException:
            self.abandon(request_id)
            raise

    def abandon(self, request_id: str) -> None:
        """Leave the queue without taking the lease (timeout, cancellation)."""
        with self._conn() as conn:
            conn.execute(
                "UPDATE gpu_lease_requests SET abandoned_at = ?"
                " WHERE request_id = ? AND granted_at IS NULL AND abandoned_at IS NULL",
                (to_iso(self._now()), request_id),
            )

    # Holding --------------------------------------------------------------------------------------------
    def _current(self, conn: sqlite3.Connection, lease: Lease) -> sqlite3.Row:
        """The lease row, if ``lease`` is still the holder; else :class:`LeaseLost`."""
        row = conn.execute("SELECT * FROM gpu_lease WHERE lease_name = ?", (LEASE_NAME,)).fetchone()
        if (
            row["holder_kind"] is None
            or row["generation"] != lease.generation
            or row["holder_id"] != lease.holder_id
        ):
            raise LeaseLost(
                f"GPU lease generation {lease.generation} ({lease.purpose}) was lost; "
                f"it is now generation {row['generation']}"
            )
        if row["expires_at"] <= to_iso(self._now()):
            raise LeaseLost(f"GPU lease generation {lease.generation} ({lease.purpose}) expired")
        return row

    def verify(self, lease: Lease) -> None:
        """Fencing check. Call before each batch: raises :class:`LeaseLost` if the lease is gone."""
        with self._conn() as conn:
            self._current(conn, lease)

    def is_held(self, lease: Lease) -> bool:
        try:
            self.verify(lease)
        except LeaseLost:
            return False
        return True

    def renew(self, lease: Lease) -> Lease:
        """Extend the expiry (``ttl`` from now). Fails with :class:`LeaseLost` once it expired or moved on."""
        now = self._now()
        with self._conn() as conn, transaction(conn):
            self._current(conn, lease)
            expires_at = to_iso(now + timedelta(seconds=self.ttl_s))
            conn.execute(
                "UPDATE gpu_lease SET heartbeat_at = ?, expires_at = ? WHERE lease_name = ?",
                (to_iso(now), expires_at, LEASE_NAME),
            )
        return Lease(lease.holder_kind, lease.holder_id, lease.purpose, lease.generation, expires_at, lease.request_id)

    def release(self, lease: Lease) -> bool:
        """Give the lease back. Returns False (and changes nothing) if it was no longer ours."""
        with self._conn() as conn, transaction(conn):
            cursor = conn.execute(
                "UPDATE gpu_lease SET holder_kind = NULL, holder_id = NULL, purpose = NULL, acquired_at = NULL,"
                " heartbeat_at = NULL, expires_at = NULL WHERE lease_name = ? AND generation = ? AND holder_id = ?",
                (LEASE_NAME, lease.generation, lease.holder_id),
            )
            return cursor.rowcount == 1

    def reap_expired(self) -> bool:
        """Clear a lease that ran out, so it reads as free. Returns True if one was cleared."""
        now_iso = to_iso(self._now())
        with self._conn() as conn, transaction(conn):
            cursor = conn.execute(
                "UPDATE gpu_lease SET holder_kind = NULL, holder_id = NULL, purpose = NULL, acquired_at = NULL,"
                " heartbeat_at = NULL, expires_at = NULL"
                " WHERE lease_name = ? AND holder_kind IS NOT NULL AND expires_at <= ?",
                (LEASE_NAME, now_iso),
            )
            return cursor.rowcount == 1

    # Looking --------------------------------------------------------------------------------------------
    def higher_priority_waiting(self, priority: int | None = None) -> bool:
        """Is a request with a higher priority than ``priority`` waiting? (The worker's batch-boundary check.)"""
        priority = self.default_priority if priority is None else priority
        live_sql, live_params = self._live(self._now())
        with self._conn() as conn:
            row = conn.execute(
                f"SELECT 1 FROM gpu_lease_requests WHERE {live_sql} AND priority > ? LIMIT 1",
                (*live_params, priority),
            ).fetchone()
        return row is not None

    def state(self) -> LeaseState:
        now = self._now()
        now_iso = to_iso(now)
        live_sql, live_params = self._live(now)
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM gpu_lease WHERE lease_name = ?", (LEASE_NAME,)).fetchone()
            waiting = conn.execute(
                f"SELECT COUNT(*) FROM gpu_lease_requests WHERE {live_sql}", live_params
            ).fetchone()[0]
        free = self._is_free(row, now_iso)
        return LeaseState(
            None if free else row["holder_kind"],
            None if free else row["holder_id"],
            None if free else row["purpose"],
            row["generation"],
            None if free else row["acquired_at"],
            None if free else row["expires_at"],
            waiting,
        )

    # Holding with a heartbeat ---------------------------------------------------------------------------
    @contextmanager
    def hold(
        self,
        purpose: str,
        *,
        timeout_s: float,
        priority: int | None = None,
        on_waiting: Callable[[], None] | None = None,
        poll_s: float = 0.25,
    ) -> Iterator[HeldLease]:
        """Acquire the lease, keep it renewed in the background, and release it afterwards::

            with lease.hold("asr", timeout_s=600) as held:
                for batch in batches:
                    held.check()            # fencing: raises LeaseLost if we were fenced out
                    run(batch)
        """
        lease = self.acquire(purpose, timeout_s=timeout_s, priority=priority, on_waiting=on_waiting, poll_s=poll_s)
        held = HeldLease(self, lease)
        held._start()
        try:
            yield held
        finally:
            held._stop()
            self.release(held.lease)


class HeldLease:
    """A granted lease with a background thread that renews it every third of its lifetime."""

    def __init__(self, owner: GpuLease, lease: Lease) -> None:
        self._owner = owner
        self.lease = lease
        self._stop_event = threading.Event()
        self._lost = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"gpu-lease-{lease.generation}", daemon=True)

    @property
    def lost(self) -> bool:
        return self._lost.is_set()

    def check(self) -> None:
        """Fencing check before a batch. Raises :class:`LeaseLost` if the lease was lost."""
        if self._lost.is_set():
            raise LeaseLost(f"GPU lease generation {self.lease.generation} was lost")
        self._owner.verify(self.lease)

    def _start(self) -> None:
        self._thread.start()

    def _stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        interval = max(self._owner.ttl_s / 3.0, 0.05)
        wait = interval
        while not self._stop_event.wait(wait):
            try:
                self.lease = self._owner.renew(self.lease)
                wait = interval
            except LeaseLost:
                self._lost.set()
                return
            except sqlite3.OperationalError:
                # The database was busy. Waiting a whole tick again would lose a 30 s lease after two busy ticks;
                # try again within a second instead.
                wait = min(1.0, interval)
