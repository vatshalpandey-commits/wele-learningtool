"""Getting the data folder and the database ready. Safe to run on every start."""

from __future__ import annotations

from dataclasses import dataclass, field

from wele.config import Settings
from wele.registry import sync_models_table
from wele.storage.db import open_db, transaction
from wele.storage.migrate import Migration, current_version, migrate
from wele.storage.paths import PathResolver


@dataclass
class StorageReport:
    resolver: PathResolver
    folders_created: list[str] = field(default_factory=list)
    migrations_applied: list[Migration] = field(default_factory=list)
    schema_version: int = 0
    models_inserted: int = 0
    models_updated: int = 0


def prepare_storage(settings: Settings) -> StorageReport:
    """Create the data folders, apply pending migrations and bring the ``models`` table in line with
    the registry and the ``WELE_MODEL_*`` settings. Idempotent."""
    resolver = PathResolver.from_settings(settings)
    report = StorageReport(resolver=resolver)
    report.folders_created = [str(path) for path in resolver.ensure_layout()]
    with open_db(resolver.db_path) as conn:
        report.migrations_applied = migrate(conn)
        with transaction(conn):
            counts = sync_models_table(conn, settings)
        report.models_inserted, report.models_updated = counts["inserted"], counts["updated"]
        report.schema_version = current_version(conn)
    return report
