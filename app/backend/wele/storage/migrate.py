"""Forward-only migration runner.

Migrations are ``NNNN_name.sql`` files in ``wele/storage/migrations/``, applied in order and
recorded in ``schema_migrations`` (version, name, applied_at). There is no "down": a change to the
schema is a new migration. Each migration runs in one transaction together with its
``schema_migrations`` row, so a half-applied migration cannot exist, and two processes that start
at the same time cannot apply it twice.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from importlib import resources

from wele.storage.db import transaction
from wele.timeutil import utc_now_iso

# Also created by 0001_initial (IF NOT EXISTS); the runner needs it before the first migration runs.
SCHEMA_MIGRATIONS_DDL = (
    "CREATE TABLE IF NOT EXISTS schema_migrations ("
    " version INTEGER PRIMARY KEY,"
    " name TEXT NOT NULL,"
    " applied_at TEXT NOT NULL)"
)
_FILE_RE = re.compile(r"^(?P<version>\d{4})_(?P<slug>[a-z0-9_]+)\.sql$")


class MigrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Migration:
    version: int
    name: str  # e.g. "0001_initial"
    sql: str


def discover_migrations() -> list[Migration]:
    found: list[Migration] = []
    folder = resources.files("wele.storage") / "migrations"
    for entry in folder.iterdir():
        match = _FILE_RE.match(entry.name)
        if match:
            found.append(
                Migration(int(match["version"]), entry.name.removesuffix(".sql"), entry.read_text(encoding="utf-8"))
            )
    found.sort(key=lambda migration: migration.version)
    for expected, migration in enumerate(found, start=1):
        if migration.version != expected:
            raise MigrationError(f"Migrations must be numbered 0001, 0002, ... without gaps; saw {migration.name}")
    return found


def split_statements(sql: str) -> list[str]:
    """Split a script into statements. Uses SQLite's own parser, so triggers and comments are safe."""
    statements: list[str] = []
    buffer = ""
    for line in sql.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            if buffer.strip():
                statements.append(buffer.strip())
            buffer = ""
    if buffer.strip() and not _only_comments(buffer):
        raise MigrationError(f"Incomplete SQL statement at the end of a migration: {buffer.strip()[:80]!r}")
    return statements


def _only_comments(text: str) -> bool:
    return all(not line.strip() or line.strip().startswith("--") for line in text.splitlines())


def applied_migrations(conn: sqlite3.Connection) -> dict[int, str]:
    conn.execute(SCHEMA_MIGRATIONS_DDL)
    return {row["version"]: row["name"] for row in conn.execute("SELECT version, name FROM schema_migrations")}


def current_version(conn: sqlite3.Connection) -> int:
    return max(applied_migrations(conn), default=0)


def migrate(conn: sqlite3.Connection, migrations: list[Migration] | None = None) -> list[Migration]:
    """Apply every pending migration. Returns the ones applied (empty when already up to date)."""
    migrations = discover_migrations() if migrations is None else migrations
    known = {migration.version: migration.name for migration in migrations}
    applied = applied_migrations(conn)
    for version, name in applied.items():
        if version not in known:
            raise MigrationError(
                f"The database has migration {version} ({name}), which this version of WeLe does not know. "
                "Update WeLe instead of running an older version against a newer database."
            )
        if known[version] != name:
            raise MigrationError(f"Migration {version} is recorded as {name!r} but the code calls it {known[version]!r}")

    done: list[Migration] = []
    for migration in migrations:
        if migration.version in applied:
            continue
        if _apply(conn, migration):
            done.append(migration)
    return done


def _apply(conn: sqlite3.Connection, migration: Migration) -> bool:
    with transaction(conn):
        # Re-check under the write lock: another process may have just applied it.
        if conn.execute("SELECT 1 FROM schema_migrations WHERE version = ?", (migration.version,)).fetchone():
            return False
        for statement in split_statements(migration.sql):
            conn.execute(statement)
        conn.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
            (migration.version, migration.name, utc_now_iso()),
        )
    return True
