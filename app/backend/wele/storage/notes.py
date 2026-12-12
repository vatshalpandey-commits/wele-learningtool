"""Notes and resume positions that live with the library (ADR-0025).

A note is pinned to a moment of a lecture; it may quote transcript text (ADR-0018) and show the slide that was on
screen. The browser keeps a copy for speed and sends its own ``note_id`` so an upload repeated after a lost connection
(or the one-time move from ``localStorage``) changes nothing. Deleting a lecture deletes its notes (foreign key).
"""

from __future__ import annotations

import re
import sqlite3
import uuid
from typing import Any

from wele.errors import WeleError
from wele.timeutil import utc_now_iso

NOTE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_TEXT = 2000
COLUMNS = "note_id, video_id, t_seconds, text, quote, thumb, created_at, updated_at"


def note_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {"note_id": row["note_id"], "video_id": row["video_id"], "t_seconds": float(row["t_seconds"]), "text": row["text"],
            "quote": row["quote"], "thumb": row["thumb"], "created_at": row["created_at"], "updated_at": row["updated_at"]}


def _video(conn: sqlite3.Connection, video_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT video_id, duration_s FROM videos WHERE video_id = ?", (video_id,)).fetchone()
    if row is None:
        raise WeleError("E_NOT_FOUND", f"No video {video_id}")
    return row  # type: ignore[no-any-return]


def _check_time(video: sqlite3.Row, t: float) -> float:
    duration = float(video["duration_s"] or 0)
    if t < 0 or (duration > 0 and t > duration + 1):
        raise WeleError("E_VALIDATION", f"{t:.1f} s is not inside the video ({duration:.0f} s)")
    return round(float(t), 3)


def list_notes(conn: sqlite3.Connection, video_id: str | None = None) -> list[dict[str, Any]]:
    if video_id is not None:
        _video(conn, video_id)
        rows = conn.execute(f"SELECT {COLUMNS} FROM video_notes WHERE video_id = ? ORDER BY t_seconds, created_at", (video_id,))
    else:
        rows = conn.execute(f"SELECT {COLUMNS} FROM video_notes ORDER BY video_id, t_seconds, created_at")
    return [note_dict(r) for r in rows]


def create_note(conn: sqlite3.Connection, video_id: str, body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """(the note, True when it was created). A note_id that already exists on this video returns that note unchanged."""
    video = _video(conn, video_id)
    note_id = str(body.get("note_id") or uuid.uuid4())
    if not NOTE_ID_RE.fullmatch(note_id):
        raise WeleError("E_VALIDATION", "note_id may hold only letters, digits, '-' and '_' (at most 64)")
    existing = conn.execute(f"SELECT {COLUMNS} FROM video_notes WHERE note_id = ?", (note_id,)).fetchone()
    if existing is not None:
        if existing["video_id"] != video_id:
            raise WeleError("E_CONFLICT", f"Note {note_id} belongs to another video")
        return note_dict(existing), False
    text = str(body.get("text") or "").strip()
    quote = (str(body["quote"]).strip() or None) if body.get("quote") else None
    if not text and not quote:
        raise WeleError("E_VALIDATION", "A note needs text or a quote")
    now = utc_now_iso()
    conn.execute(f"INSERT INTO video_notes ({COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                 (note_id, video_id, _check_time(video, float(body["t_seconds"])), text[:MAX_TEXT], quote[:MAX_TEXT] if quote else None,
                  body.get("thumb") or None, now, now))
    row = conn.execute(f"SELECT {COLUMNS} FROM video_notes WHERE note_id = ?", (note_id,)).fetchone()
    return note_dict(row), True


def update_note(conn: sqlite3.Connection, video_id: str, note_id: str, body: dict[str, Any]) -> dict[str, Any]:
    video = _video(conn, video_id)
    row = conn.execute(f"SELECT {COLUMNS} FROM video_notes WHERE note_id = ? AND video_id = ?", (note_id, video_id)).fetchone()
    if row is None:
        raise WeleError("E_NOT_FOUND", f"No note {note_id}")
    text = str(body["text"]).strip()[:MAX_TEXT] if "text" in body else row["text"]
    if not text and not row["quote"]:
        raise WeleError("E_VALIDATION", "A note needs text or a quote")
    t = _check_time(video, float(body["t_seconds"])) if "t_seconds" in body else row["t_seconds"]
    conn.execute("UPDATE video_notes SET text = ?, t_seconds = ?, updated_at = ? WHERE note_id = ?", (text, t, utc_now_iso(), note_id))
    return note_dict(conn.execute(f"SELECT {COLUMNS} FROM video_notes WHERE note_id = ?", (note_id,)).fetchone())


def delete_note(conn: sqlite3.Connection, video_id: str, note_id: str) -> bool:
    _video(conn, video_id)
    return conn.execute("DELETE FROM video_notes WHERE note_id = ? AND video_id = ?", (note_id, video_id)).rowcount > 0


def save_resume(conn: sqlite3.Connection, video_id: str, resume_s: float) -> None:
    video = _video(conn, video_id)
    conn.execute("UPDATE videos SET resume_s = ?, resume_at = ? WHERE video_id = ?", (_check_time(video, resume_s), utc_now_iso(), video_id))


def notes_for_bundle(conn: sqlite3.Connection, video_id: str) -> list[dict[str, Any]]:
    """The notes of one video as they travel in a bundle (ADR-0025): no video_id, which the bundle path already gives."""
    return [{k: v for k, v in n.items() if k != "video_id"} for n in list_notes(conn, video_id)]


def import_notes(conn: sqlite3.Connection, video_id: str, notes: list[dict[str, Any]]) -> int:
    """Add a bundle's notes to an imported video. Notes whose id exists already are left alone."""
    added = 0
    for note in notes:
        added += conn.execute(f"INSERT OR IGNORE INTO video_notes ({COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                              (note["note_id"], video_id, float(note["t_seconds"]), str(note.get("text") or "")[:MAX_TEXT],
                               note.get("quote"), note.get("thumb"), note.get("created_at") or utc_now_iso(),
                               note.get("updated_at") or utc_now_iso())).rowcount
    return added
