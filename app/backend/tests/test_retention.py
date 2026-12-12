"""Retention rules (ADR-0023, ADR-0024): each deletes only what its rule says."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import timedelta

from wele.storage import app_settings, retention
from wele.timeutil import to_iso, utc_now

VIDEO = "66666666-6666-4666-8666-666666666666"


def ago(days: float) -> str:
    return to_iso(utc_now() - timedelta(days=days))


def turn(db: sqlite3.Connection, status: str, days: float) -> str:
    turn_id = str(uuid.uuid4())
    db.execute("INSERT INTO qa_turns (turn_id, status, scope, question_text, question_mode, created_at)"
               " VALUES (?, ?, 'library', 'what is a parser?', 'typed', ?)", (turn_id, status, ago(days)))
    db.execute("INSERT INTO job_events (turn_id, level, event_type, message, data, created_at)"
               " VALUES (?, 'info', 'qa_completed', 'x', '{}', ?)", (turn_id, ago(days)))
    return turn_id


def intake(db: sqlite3.Connection, state: str, days: float) -> str:
    intake_id = str(uuid.uuid4())
    db.execute("INSERT INTO intakes (intake_id, source_type, original_filename, declared_size_bytes, staging_path, state, created_at, updated_at)"
               " VALUES (?, 'upload', 'a.mp4', 10, ?, ?, ?, ?)", (intake_id, f"local-storage/staging/{intake_id}", state, ago(days), ago(days)))
    return intake_id


def ids(db: sqlite3.Connection, query: str) -> set[str]:
    return {row[0] for row in db.execute(query)}


def test_question_history_is_kept_forever_by_default_and_trimmed_when_chosen(db: sqlite3.Connection) -> None:
    old_done, old_failed, recent = turn(db, "completed", 100), turn(db, "failed", 400), turn(db, "completed", 10)
    running = turn(db, "answering", 100)
    db.commit()
    assert retention.sweep(db)["qa_turns"] == 0  # null: forever
    assert len(ids(db, "SELECT turn_id FROM qa_turns")) == 4
    app_settings.set_values(db, {"qa_history_days": 365})
    assert retention.sweep(db)["qa_turns"] == 1
    assert old_failed not in ids(db, "SELECT turn_id FROM qa_turns")
    app_settings.set_values(db, {"qa_history_days": 90})
    assert retention.sweep(db)["qa_turns"] == 1
    assert ids(db, "SELECT turn_id FROM qa_turns") == {recent, running}  # a running turn is never touched
    assert ids(db, "SELECT turn_id FROM job_events WHERE turn_id IS NOT NULL") == {recent, running}  # its events went with it
    assert old_done not in ids(db, "SELECT turn_id FROM qa_turns")


def test_network_events_lease_requests_and_old_intakes(db: sqlite3.Connection) -> None:
    db.execute("INSERT INTO network_events (component, destination, action, reason, created_at) VALUES ('qa', 'x', 'blocked', 'r', ?)", (ago(31),))
    db.execute("INSERT INTO network_events (component, destination, action, reason, created_at) VALUES ('qa', 'x', 'blocked', 'r', ?)", (ago(29),))
    for request_id, granted, abandoned, days in (("a", ago(2), None, 2), ("b", None, ago(2), 2), ("c", None, None, 2), ("d", ago(0.1), None, 0.1)):
        db.execute("INSERT INTO gpu_lease_requests (request_id, requester_kind, requester_id, purpose, priority, requested_at, granted_at,"
                   " abandoned_at) VALUES (?, 'api', 'x', 'qa', 0, ?, ?, ?)", (request_id, ago(days), granted, abandoned))
    old_failed, old_registered, young, live = intake(db, "failed", 100), intake(db, "registered", 100), intake(db, "aborted", 10), intake(db, "receiving", 100)
    named = intake(db, "registered", 100)
    db.execute("INSERT INTO jobs (job_id, job_type, intake_id, status) VALUES (?, 'youtube_fetch', ?, 'succeeded')", (str(uuid.uuid4()), named))
    db.commit()
    removed = retention.sweep(db)
    assert removed == {"network_events": 1, "gpu_lease_requests": 2, "intakes": 2, "qa_turns": 0}
    assert ids(db, "SELECT request_id FROM gpu_lease_requests") == {"c", "d"}  # still waiting, or finished minutes ago
    assert ids(db, "SELECT intake_id FROM intakes") == {young, live, named}  # a job still names it
    assert old_failed not in ids(db, "SELECT intake_id FROM intakes") and old_registered not in ids(db, "SELECT intake_id FROM intakes")
    assert not any(retention.sweep(db).values())
