from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest

from wele.config import Settings
from wele.registry import REGISTRY, UNRESOLVED_REVISION, sync_models_table
from wele.storage.bootstrap import prepare_storage
from wele.storage.db import connect, open_db, transaction
from wele.storage.migrate import (
    Migration,
    MigrationError,
    applied_migrations,
    discover_migrations,
    migrate,
    split_statements,
)

EXPECTED_TABLES = {
    "videos", "intakes", "jobs", "job_stages", "job_events", "gpu_lease", "gpu_lease_requests", "models",
    "stage_artifacts", "index_versions", "qa_turns", "network_events", "video_fingerprints", "storage_usage",
    "backup_runs", "app_settings", "schema_migrations",
    "quizzes", "quiz_cards",  # 0002_quiz (ADR-0019)
    "video_notes",  # 0004_notes (ADR-0025)
}


def user_tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")
    return {row["name"] for row in rows}


def snapshot(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    return [(r["name"], r["sql"]) for r in conn.execute("SELECT name, sql FROM sqlite_master ORDER BY name")]


# Migrations ---------------------------------------------------------------------------------------------

def test_migrations_apply_to_an_empty_database(tmp_path: Path) -> None:
    with open_db(tmp_path / "wele.sqlite3") as conn:
        applied = migrate(conn)
        assert [m.name for m in applied] == ["0001_initial", "0002_quiz", "0003_retention", "0004_notes"]
        assert user_tables(conn) == EXPECTED_TABLES
        row = conn.execute("SELECT version, name, applied_at FROM schema_migrations").fetchone()
        assert (row["version"], row["name"]) == (1, "0001_initial")
        assert row["applied_at"].endswith("Z") and "." in row["applied_at"]


def test_running_migrations_again_changes_nothing(tmp_path: Path) -> None:
    with open_db(tmp_path / "wele.sqlite3") as conn:
        migrate(conn)
        before = snapshot(conn)
        applied_at = conn.execute("SELECT applied_at FROM schema_migrations").fetchone()["applied_at"]
        assert migrate(conn) == []
        assert migrate(conn) == []
        assert snapshot(conn) == before
        assert conn.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0] == 4
        assert conn.execute("SELECT applied_at FROM schema_migrations").fetchone()["applied_at"] == applied_at


def test_prepare_storage_is_idempotent(settings: Settings) -> None:
    first = prepare_storage(settings)
    second = prepare_storage(settings)
    assert [m.name for m in first.migrations_applied] == ["0001_initial", "0002_quiz", "0003_retention", "0004_notes"]
    assert first.models_inserted == 1  # the migration seeded the original 14; asr.whisper-voice (ADR-0013) is synced in
    assert second.migrations_applied == [] and second.folders_created == []
    assert second.schema_version == 4


def test_connection_pragmas(db: sqlite3.Connection) -> None:
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert db.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    assert db.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL


def test_a_database_from_a_newer_version_is_refused(tmp_path: Path) -> None:
    with open_db(tmp_path / "wele.sqlite3") as conn:
        migrate(conn)
        conn.execute("INSERT INTO schema_migrations VALUES (5, '0005_future', '2026-01-01T00:00:00.000Z')")
        with pytest.raises(MigrationError, match="does not know"):
            migrate(conn)


def test_a_failing_migration_leaves_nothing_behind(tmp_path: Path) -> None:
    broken = Migration(1, "0001_broken", "CREATE TABLE a (x INTEGER);\nCREATE TABLE a (y INTEGER);")
    with open_db(tmp_path / "wele.sqlite3") as conn:
        with pytest.raises(sqlite3.OperationalError):
            migrate(conn, [broken])
        assert not conn.in_transaction
        assert "a" not in user_tables(conn)
        assert applied_migrations(conn) == {}


def test_migrations_must_be_numbered_without_gaps() -> None:
    assert [m.version for m in discover_migrations()] == [1, 2, 3, 4]


def test_statement_splitter_handles_comments_and_triggers() -> None:
    sql = "-- one; two\nCREATE TABLE t (x);\n/* c; */\nCREATE TRIGGER g AFTER INSERT ON t BEGIN SELECT 1; SELECT 2; END;\n-- end\n"
    assert len(split_statements(sql)) == 2


# Seeds ----------------------------------------------------------------------------------------------------

def test_gpu_lease_is_seeded_free_at_generation_zero(db: sqlite3.Connection) -> None:
    rows = db.execute("SELECT * FROM gpu_lease").fetchall()
    assert len(rows) == 1
    row = rows[0]
    assert (row["lease_name"], row["generation"]) == ("gpu0", 0)
    assert row["holder_kind"] is None and row["expires_at"] is None


def test_models_are_seeded_one_per_registry_entry(db: sqlite3.Connection) -> None:
    rows = {r["model_key"]: r for r in db.execute("SELECT * FROM models")}
    assert set(rows) == {spec.model_key for spec in REGISTRY}
    assert len(rows) == 15
    for spec in REGISTRY:
        row = rows[spec.model_key]
        assert row["revision"] == UNRESOLVED_REVISION
        assert (row["role"], row["provider"], row["model_id"]) == (spec.role, spec.provider, spec.model_id)
        assert row["precision"] == spec.precision
        assert row["active"] == 1
        assert row["registered_at"].endswith("Z")


def test_sync_updates_a_changed_model_and_resets_its_revision(db: sqlite3.Connection, settings: Settings) -> None:
    db.execute("UPDATE models SET revision = 'abc123def456abc123' WHERE model_key = 'embed.bge-m3'")
    db.execute("UPDATE models SET revision = 'fedcba654321' WHERE model_key = 'asr.whisper-large-v3'")
    with transaction(db):
        assert sync_models_table(db, settings) == {"inserted": 0, "updated": 0}  # nothing changed
    assert db.execute("SELECT revision FROM models WHERE model_key = 'embed.bge-m3'").fetchone()[0] == "abc123def456abc123"

    swapped = settings.model_copy(update={"model_embed_bge_m3": "BAAI/bge-m3-custom"})
    with transaction(db):
        assert sync_models_table(db, swapped) == {"inserted": 0, "updated": 1}
    row = db.execute("SELECT model_id, revision FROM models WHERE model_key = 'embed.bge-m3'").fetchone()
    assert (row["model_id"], row["revision"]) == ("BAAI/bge-m3-custom", UNRESOLVED_REVISION)
    other = db.execute("SELECT revision FROM models WHERE model_key = 'asr.whisper-large-v3'").fetchone()
    assert other["revision"] == "fedcba654321"  # untouched


def test_sync_inserts_a_missing_entry(db: sqlite3.Connection, settings: Settings) -> None:
    db.execute("DELETE FROM models WHERE model_key = 'rerank.bge-reranker-v2-m3'")
    with transaction(db):
        assert sync_models_table(db, settings)["inserted"] == 1
    assert db.execute("SELECT COUNT(*) FROM models").fetchone()[0] == 15


# CHECK constraints ------------------------------------------------------------------------------------------

BAD_ROWS = [
    ("videos", {"source_type": "dropbox"}),
    ("videos", {"status": "done"}),
    ("videos", {"playback_strategy": "stream"}),
    ("videos", {"original_location": "cloud"}),
    ("videos", {"primary_language": "fr"}),
    ("videos", {"has_audio": 2}),
    ("videos", {"progress": 1.5}),
    ("videos", {"sha256": "ABC"}),
    ("videos", {"language_shares": "not json"}),
]


@pytest.mark.parametrize(("table", "overrides"), BAD_ROWS)
def test_video_checks_reject_bad_values(
    db: sqlite3.Connection, make_video: Callable[..., str], table: str, overrides: dict[str, object]
) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        make_video(**overrides)


def test_video_sha256_must_be_lowercase_hex(make_video: Callable[..., str]) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        make_video(sha256="A" * 64)
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        make_video(sha256="g" * 64)
    make_video(sha256="a" * 64)


def test_video_sha256_and_youtube_id_are_unique(make_video: Callable[..., str]) -> None:
    make_video(sha256="b" * 64, youtube_id="dQw4w9WgXcQ")
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        make_video(sha256="b" * 64)
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        make_video(youtube_id="dQw4w9WgXcQ")
    make_video()  # youtube_id NULL does not collide
    make_video()


@pytest.mark.parametrize(
    "overrides",
    [
        {"job_type": "transcode"},
        {"status": "paused"},
        {"from_stage": "upload"},
        {"current_stage": "done"},
        {"params": "{not json"},
    ],
)
def test_job_checks_reject_bad_values(
    make_job: Callable[..., str], make_video: Callable[..., str], overrides: dict[str, object]
) -> None:
    kwargs = {"job_type": "ingest", "video_id": make_video(), **overrides}
    job_type = kwargs.pop("job_type")
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        make_job(job_type, **kwargs)  # type: ignore[arg-type]


def test_every_job_type_and_status_the_contract_names_is_accepted(
    make_job: Callable[..., str], make_video: Callable[..., str]
) -> None:
    types = ["youtube_fetch", "ingest", "rerun_stage", "reindex", "translate_transcript", "bundle_export",
             "bundle_import", "storage_reclaim", "model_setup", "backup"]
    for job_type in types:
        make_job(job_type, None)  # video-less jobs (model_setup, backup, ...) are allowed
    for status in ["queued", "running", "awaiting_input", "succeeded", "failed", "cancelled"]:
        make_job("translate_transcript", make_video(), status=status)


def test_job_defaults(db: sqlite3.Connection, make_job: Callable[..., str]) -> None:
    job_id = make_job("model_setup")
    row = db.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
    assert (row["status"], row["priority"], row["attempt"], row["max_auto_attempts"]) == ("queued", 100, 1, 3)
    assert row["created_at"].endswith("Z")


def test_job_stage_checks_and_uniqueness(
    db: sqlite3.Connection, make_job: Callable[..., str], make_video: Callable[..., str]
) -> None:
    job_id = make_job("ingest", make_video())

    def stage(name: str, attempt: int = 1, status: str = "pending") -> None:
        db.execute(
            "INSERT INTO job_stages (stage_run_id, job_id, stage, attempt, status) VALUES (?, ?, ?, ?, ?)",
            (str(uuid.uuid4()), job_id, name, attempt, status),
        )

    stage("probe")
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        stage("probe")
    stage("probe", attempt=2)
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        stage("upload")
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        stage("asr", status="done")
    row = db.execute("SELECT lease_wait_ms, gpu_throttled FROM job_stages LIMIT 1").fetchone()
    assert (row["lease_wait_ms"], row["gpu_throttled"]) == (0, 0)


def test_the_stage_list_matches_the_contract(db: sqlite3.Connection, make_job: Callable[..., str]) -> None:
    import json

    stages = json.loads(
        (Path(__file__).resolve().parents[3] / "specs/data-contracts/schemas/common.schema.json").read_text("utf-8")
    )["$defs"]["stage"]["enum"]
    job_id = make_job("ingest")
    for name in stages:
        db.execute(
            "INSERT INTO job_stages (stage_run_id, job_id, stage, attempt, status) VALUES (?, ?, ?, 1, 'pending')",
            (str(uuid.uuid4()), job_id, name),
        )
    assert len(stages) == 20


@pytest.mark.parametrize(
    ("table", "columns", "values"),
    [
        ("job_events", "level, event_type", ("fatal", "error")),
        ("job_events", "level, event_type", ("info", "something_happened")),
        ("job_events", "level, event_type, data", ("info", "error", "oops")),
        ("network_events", "component, destination, action", ("x", "y", "maybe")),
        ("gpu_lease", "lease_name, generation, holder_kind", ("gpu1", 0, "gpu")),
        ("gpu_lease_requests", "request_id, requester_kind, requester_id, purpose, priority, requested_at",
         ("r", "daemon", "id", "asr", 100, "2026-11-04T00:00:00.000Z")),
        ("models", "model_key, role, provider, model_id, revision",
         ("m.x", "translator", "other", "x", "r")),
        ("models", "model_key, role, provider, model_id, revision", ("m.x", "asr", "cloud", "x", "r")),
        ("index_versions", "index_version, collection_name, embed_model_ref, status", (1, "c", "m", "ready")),
        ("app_settings", "key, value", ("k", "not json")),
        ("qa_turns", "turn_id, scope, question_text, question_mode, status",
         ("t", "library", "q?", "typed", "thinking")),
        ("qa_turns", "turn_id, scope, question_text, question_mode, question_script",
         ("t", "library", "q?", "typed", "Cyrl")),
        ("qa_turns", "turn_id, scope, question_text, question_mode, answer_language",
         ("t", "library", "q?", "typed", "mixed")),
        ("qa_turns", "turn_id, scope, question_text, question_mode", ("t", "everything", "q?", "typed")),
        ("qa_turns", "turn_id, scope, question_text, question_mode", ("t", "video", "q?", "typed")),  # no video_id
        ("intakes", "intake_id, source_type, staging_path, state", ("i", "usb", "p", "receiving")),
        ("intakes", "intake_id, source_type, staging_path, state", ("i", "upload", "p", "uploading")),
        ("backup_runs", "run_id, job_id, status, backup_folder", ("r", "j", "paused", "E:/b")),
    ],
)
def test_check_constraints_reject_bad_enum_values(
    db: sqlite3.Connection, table: str, columns: str, values: tuple[object, ...]
) -> None:
    marks = ", ".join("?" for _ in values)
    with pytest.raises(sqlite3.IntegrityError, match="CHECK|FOREIGN KEY"):
        db.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", values)


def test_storage_usage_and_stage_artifact_enums(db: sqlite3.Connection, make_video: Callable[..., str]) -> None:
    video_id = make_video()
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        db.execute("INSERT INTO storage_usage (video_id, asset_class, bytes) VALUES (?, 'logs', 1)", (video_id,))
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        db.execute(
            "INSERT INTO stage_artifacts (artifact_id, video_id, artifact_type, path, sha256, params_hash)"
            " VALUES ('a', ?, 'thumbnails', 'p', 's', 'h')",
            (video_id,),
        )
    for artifact_type in ["probe", "vad_lid", "asr_segments", "asr_corrections", "frames", "ocr",
                          "visual_descriptions", "pivot", "records", "chapters", "transcript_translation", "manifest"]:
        db.execute(
            "INSERT INTO stage_artifacts (artifact_id, video_id, artifact_type, path, sha256, params_hash)"
            " VALUES (?, ?, ?, 'p', 's', 'h')",
            (str(uuid.uuid4()), video_id, artifact_type),
        )


# Partial unique indexes -----------------------------------------------------------------------------------

def test_second_active_ingest_job_for_a_video_is_blocked(
    db: sqlite3.Connection, make_job: Callable[..., str], make_video: Callable[..., str]
) -> None:
    video_id = make_video()
    first = make_job("ingest", video_id)
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        make_job("ingest", video_id)  # queued twice
    db.execute("UPDATE jobs SET status = 'running' WHERE job_id = ?", (first,))
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        make_job("ingest", video_id)  # running counts as active
    db.execute("UPDATE jobs SET status = 'awaiting_input' WHERE job_id = ?", (first,))
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        make_job("ingest", video_id)  # I9: awaiting_input counts as active
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        make_job("rerun_stage", video_id)  # one active processing job per video, whatever the type
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        make_job("reindex", video_id)


def test_a_finished_job_frees_the_video_for_the_next_one(
    db: sqlite3.Connection, make_job: Callable[..., str], make_video: Callable[..., str]
) -> None:
    video_id = make_video()
    for finished in ("succeeded", "failed", "cancelled"):
        job = make_job("ingest", video_id)
        db.execute("UPDATE jobs SET status = ? WHERE job_id = ?", (finished, job))
    make_job("ingest", video_id)  # the retry after the failure


def test_the_one_job_rule_is_per_video_and_only_for_processing_jobs(
    make_job: Callable[..., str], make_video: Callable[..., str]
) -> None:
    a, b = make_video(), make_video()
    make_job("ingest", a)
    make_job("ingest", b)  # another video
    make_job("translate_transcript", a)  # not a processing job type
    make_job("translate_transcript", a)
    make_job("youtube_fetch", None)  # no video yet
    make_job("youtube_fetch", None)


def test_only_one_current_artifact_per_video_type_and_variant(
    db: sqlite3.Connection, make_video: Callable[..., str]
) -> None:
    video_id = make_video()

    def artifact(variant: str = "", current: int = 1, kind: str = "transcript_translation") -> None:
        db.execute(
            "INSERT INTO stage_artifacts (artifact_id, video_id, artifact_type, variant, path, sha256, params_hash,"
            " is_current) VALUES (?, ?, ?, ?, 'p', 's', 'h', ?)",
            (str(uuid.uuid4()), video_id, kind, variant, current),
        )

    artifact("hi")
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        artifact("hi")
    artifact("ta")  # another variant
    artifact("hi", current=0)  # superseded artifacts may pile up
    artifact("hi", current=0)
    artifact("", kind="probe")


def test_only_one_index_version_can_be_active(db: sqlite3.Connection) -> None:
    def version(n: int, status: str) -> None:
        db.execute(
            "INSERT INTO index_versions (index_version, collection_name, embed_model_ref, status)"
            " VALUES (?, ?, 'embed.bge-m3@abc', ?)",
            (n, f"video_chunks__bge-m3__v{n}", status),
        )

    version(1, "active")
    version(2, "building")
    version(3, "retired")
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        version(4, "active")


def test_deleting_a_video_cascades(
    db: sqlite3.Connection, make_job: Callable[..., str], make_video: Callable[..., str]
) -> None:
    video_id = make_video()
    job_id = make_job("ingest", video_id)
    db.execute(
        "INSERT INTO job_stages (stage_run_id, job_id, stage, attempt, status) VALUES ('s', ?, 'probe', 1, 'pending')",
        (job_id,),
    )
    db.execute(
        "INSERT INTO stage_artifacts (artifact_id, video_id, artifact_type, path, sha256, params_hash)"
        " VALUES ('a', ?, 'probe', 'p', 's', 'h')",
        (video_id,),
    )
    db.execute("INSERT INTO video_fingerprints (video_id, interval_s, hashes, duration_s) VALUES (?, 10, 'ab', 20)", (video_id,))
    db.execute("INSERT INTO storage_usage (video_id, asset_class, bytes) VALUES (?, 'source', 1)", (video_id,))
    db.execute(
        "INSERT INTO qa_turns (turn_id, scope, video_id, question_text, question_mode) VALUES ('t', 'video', ?, 'q', 'typed')",
        (video_id,),
    )
    db.execute(
        "INSERT INTO intakes (intake_id, source_type, staging_path, state, video_id) VALUES ('i', 'upload', 'p', 'registered', ?)",
        (video_id,),
    )
    db.execute("UPDATE job_stages SET artifact_id = 'a' WHERE stage_run_id = 's'")
    db.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))
    for table in ("jobs", "job_stages", "stage_artifacts", "video_fingerprints", "storage_usage", "qa_turns"):
        assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table
    assert db.execute("SELECT video_id FROM intakes").fetchone()[0] is None  # history survives, link cleared


def test_foreign_keys_are_enforced(db: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        db.execute("INSERT INTO jobs (job_id, job_type, video_id) VALUES ('j', 'ingest', 'no-such-video')")


def test_job_events_autoincrement_ids_never_repeat(db: sqlite3.Connection) -> None:
    for _ in range(3):
        db.execute("INSERT INTO job_events (level, event_type) VALUES ('info', 'status_changed')")
    db.execute("DELETE FROM job_events WHERE event_id = 3")
    db.execute("INSERT INTO job_events (level, event_type) VALUES ('info', 'status_changed')")
    assert [r[0] for r in db.execute("SELECT event_id FROM job_events ORDER BY event_id")] == [1, 2, 4]


def test_the_index_list_matches_the_contract(db: sqlite3.Connection) -> None:
    names = {r["name"] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND sql IS NOT NULL")}
    assert {
        "ix_videos_status", "ix_videos_created_at", "ix_jobs_dequeue", "ix_jobs_video", "ux_jobs_one_active_per_video",
        "ux_stage_artifacts_current", "ix_job_events_video", "ix_job_events_job", "ix_job_events_turn",
        "ux_index_versions_active",
    } <= names


def test_two_connections_can_both_write(storage, make_video) -> None:  # type: ignore[no-untyped-def]
    other = connect(storage.db_path)
    try:
        make_video()
        other.execute("INSERT INTO app_settings (key, value) VALUES ('rerank_enabled', 'true')")
        assert connect(storage.db_path).execute("SELECT COUNT(*) FROM videos").fetchone()[0] == 1
    finally:
        other.close()
