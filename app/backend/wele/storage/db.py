"""SQLite connection factory (SQLITE_METADATA_SCHEMA "Conventions").

Every connection gets WAL journal, foreign keys on, a 5 s busy timeout and ``synchronous = NORMAL``.
Connections are in autocommit mode (``isolation_level=None``) so transactions are explicit:
use :func:`transaction` for every write. The API process and the worker both write, so every
write is a short transaction.

Connections must not be shared between threads. Open one per request, per thread or per operation.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

BUSY_TIMEOUT_MS = 5000


def connect(path: Path | str, *, read_only: bool = False) -> sqlite3.Connection:
    """Open the database with the contract pragmas. Rows come back as :class:`sqlite3.Row`."""
    if read_only:
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None)
    else:
        conn = sqlite3.connect(str(path), timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    if not read_only:
        conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection, *, immediate: bool = True) -> Iterator[sqlite3.Connection]:
    """A short write transaction: BEGIN IMMEDIATE ... COMMIT, or ROLLBACK if the block raises.

    ``immediate`` takes the write lock up front, so two processes that read and then write the same
    rows (the GPU lease, the job queue) cannot both pass the read.
    """
    if conn.in_transaction:
        raise RuntimeError("transaction() does not nest; the connection is already in a transaction")
    conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


@contextmanager
def open_db(path: Path | str, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
    """``with open_db(path) as conn:`` opens a connection and always closes it."""
    conn = connect(path, read_only=read_only)
    try:
        yield conn
    finally:
        conn.close()
