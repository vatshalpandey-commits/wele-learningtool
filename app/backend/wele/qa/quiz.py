"""Quiz cards (ADR-0019): questions the model writes from a lecture, each citing the moment it comes from, and a simple
review schedule.

* Writing a quiz runs on the question thread (:class:`wele.qa.service.QaService`), under the same GPU lease and with the
  same model as answers. The evidence is the lecture's records spread over its length, or the ones within 90 s of
  ``around_s`` for "Quiz me on this".
* An item whose citations are not in the evidence is dropped, exactly as an answer sentence is. A quiz with no valid
  item fails with ``E_INSUFFICIENT_EVIDENCE``.
* Scheduling: not yet → due in 1 day at step 0; got it → step 0→1 due in 3 days, 1→2 due in 7 days, 2→3 learned.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from wele.prompting import fence, with_rule
from wele.storage.db import connect
from wele.timeutil import from_iso, to_iso, utc_now, utc_now_iso

AROUND_WINDOW_S = 90.0
LEARNED = 3
NEXT = {0: (1, timedelta(days=3)), 1: (2, timedelta(days=7)), 2: (LEARNED, None), LEARNED: (LEARNED, None)}
NOT_YET = timedelta(days=1)
MAX_QUIZ_TOKENS = 2048

QUIZ_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "WeLe quiz (model structured output)",
    "type": "object",
    "required": ["items"],
    "additionalProperties": False,
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["question", "answer", "citations"],
                "additionalProperties": False,
                "properties": {
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string", "pattern": "^E[0-9]+$"}, "minItems": 1},
                },
            },
        },
    },
}

QUIZ_INSTRUCTIONS = """You write revision questions for a student about a lecture video, using only the numbered evidence you are given. Answer with JSON only, matching the given schema.

Rules:
1. Each item has one short question, its answer in one or two sentences, and the evidence keys (E1, E2, ...) the answer comes from.
2. Use only facts in the evidence. Never invent a timestamp. Do not write the keys inside the text.
3. Ask about ideas, not trivia: what something means, why it matters, how a step works.
4. No two questions ask the same thing. Write in English."""


def schedule(step: int, result: str, now: datetime | None = None) -> tuple[int, datetime | None]:
    """The new step and due time after a review."""
    moment = now or utc_now()
    if result == "not_yet":
        return 0, moment + NOT_YET
    new_step, wait = NEXT.get(step, (LEARNED, None))
    return new_step, (moment + wait if wait else None)


def quiz_body(model: str, count: int, listing: str, *, temperature: float, num_ctx: int, keep_alive: str) -> dict[str, Any]:
    user = f"Write {count} questions about this lecture.\n\nEvidence:\n{fence(listing)}"
    return {"model": model, "think": False, "keep_alive": keep_alive, "format": QUIZ_SCHEMA,
            "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": MAX_QUIZ_TOKENS},
            "messages": [{"role": "system", "content": with_rule(QUIZ_INSTRUCTIONS)}, {"role": "user", "content": user}]}


def parse_items(content: str) -> list[dict[str, Any]]:
    try:
        value = json.loads(content)
    except ValueError:
        return []
    items = value.get("items") if isinstance(value, dict) else None
    return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []


# Storage --------------------------------------------------------------------------------------------------------

def create(conn: sqlite3.Connection, video_id: str, count: int, around_s: float | None) -> str:
    quiz_id = str(uuid.uuid4())
    conn.execute("INSERT INTO quizzes (quiz_id, video_id, count, around_s) VALUES (?, ?, ?, ?)", (quiz_id, video_id, count, around_s))
    return quiz_id


def add_card(conn: sqlite3.Connection, quiz_id: str, video_id: str, language: str, question: str, answer: str,
             citation: dict[str, Any]) -> str:
    card_id = str(uuid.uuid4())
    conn.execute("INSERT INTO quiz_cards (card_id, quiz_id, video_id, language, question, answer, citation, due_at)"
                 " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                 (card_id, quiz_id, video_id, language, question, answer, json.dumps(citation, ensure_ascii=False), utc_now_iso()))
    return card_id


CARD_SQL = ("SELECT c.*, v.title AS video_title FROM quiz_cards c JOIN videos v ON v.video_id = c.video_id")


def card_dict(row: sqlite3.Row) -> dict[str, Any]:
    """The ``QuizCard`` of api.schema.json."""
    return {
        "card_id": row["card_id"], "quiz_id": row["quiz_id"], "video_id": row["video_id"], "video_title": row["video_title"],
        "language": row["language"], "question": row["question"], "answer": row["answer"], "citation": json.loads(row["citation"]),
        "created_at": row["created_at"], "due_at": row["due_at"], "step": row["step"], "last_result": row["last_result"],
    }


def quiz_dict(conn: sqlite3.Connection, quiz_id: str) -> dict[str, Any] | None:
    """The ``Quiz`` of api.schema.json, or None."""
    row = conn.execute("SELECT * FROM quizzes WHERE quiz_id = ?", (quiz_id,)).fetchone()
    if row is None:
        return None
    cards = conn.execute(CARD_SQL + " WHERE c.quiz_id = ? ORDER BY c.rowid", (quiz_id,)).fetchall()
    error = {"code": row["error_code"], "message": row["error_message"] or "The quiz could not be written"} if row["status"] == "failed" else None
    return {"quiz_id": row["quiz_id"], "video_id": row["video_id"], "status": row["status"], "cards": [card_dict(c) for c in cards],
            "error": error, "created_at": row["created_at"]}


def list_cards(conn: sqlite3.Connection, *, video_id: str | None = None, due: bool = False) -> list[dict[str, Any]]:
    """Cards due now first (oldest due first), then the rest, newest first."""
    where, args = [], []
    if video_id:
        where.append("c.video_id = ?")
        args.append(video_id)
    if due:
        where.append("c.due_at IS NOT NULL AND c.due_at <= ?")
        args.append(utc_now_iso())
    sql = CARD_SQL + (" WHERE " + " AND ".join(where) if where else "") + \
        " ORDER BY c.due_at IS NULL, c.due_at, c.created_at DESC LIMIT 500"
    return [card_dict(r) for r in conn.execute(sql, args).fetchall()]


def review(conn: sqlite3.Connection, card_id: str, result: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT step FROM quiz_cards WHERE card_id = ?", (card_id,)).fetchone()
    if row is None:
        return None
    step, due = schedule(int(row["step"]), result)
    conn.execute("UPDATE quiz_cards SET step = ?, due_at = ?, last_result = ?, reviewed_at = ? WHERE card_id = ?",
                 (step, to_iso(due) if due else None, result, utc_now_iso(), card_id))
    return card_dict(conn.execute(CARD_SQL + " WHERE c.card_id = ?", (card_id,)).fetchone())


def wait(db_path: Path, quiz_id: str, timeout: float = 30.0) -> str:
    """Waits until the quiz has finished (tests and tools). Returns its status."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with closing(connect(db_path)) as conn:
            row = conn.execute("SELECT status FROM quizzes WHERE quiz_id = ?", (quiz_id,)).fetchone()
        if row is not None and row["status"] in ("completed", "failed"):
            return str(row["status"])
        time.sleep(0.05)
    raise TimeoutError(f"quiz {quiz_id} did not finish")


__all__ = ["schedule", "create", "quiz_dict", "list_cards", "review", "wait", "from_iso"]
