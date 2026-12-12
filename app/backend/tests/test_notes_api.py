"""Notes and resume positions on the server (ADR-0025)."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from typing import Any

from fastapi.testclient import TestClient

from wele.contracts.validate import validate


def ok(response: Any, status: int = 200, definition: str | None = None) -> Any:
    assert response.status_code == status, response.text
    body = response.json() if response.content else None
    if definition:
        validate("api.schema.json", definition, body)
    return body


def test_notes_are_created_listed_edited_and_deleted(api_client: TestClient, make_video: Callable[..., str]) -> None:
    video_id = make_video(status="ready", duration_s=600.0)
    base = f"/api/v1/videos/{video_id}/notes"
    first = ok(api_client.post(base, json={"t_seconds": 125.4, "text": "  Remember the FOLLOW sets  "}), 201, "VideoNote")
    assert first["text"] == "Remember the FOLLOW sets" and first["quote"] is None and first["video_id"] == video_id
    quoted = ok(api_client.post(base, json={"note_id": "lmn3k2-ab12cd", "t_seconds": 30, "text": "", "quote": "an augmented grammar",
                                           "thumb": f"/media/frames/{video_id}/kf_00002/thumb"}), 201, "VideoNote")
    again = ok(api_client.post(base, json={"note_id": "lmn3k2-ab12cd", "t_seconds": 31, "text": "changed?"}), 200, "VideoNote")
    assert again == quoted  # the same id again changes nothing: a repeated upload is harmless
    listed = ok(api_client.get(base), 200, "VideoNotePage")["items"]
    assert [n["note_id"] for n in listed] == ["lmn3k2-ab12cd", first["note_id"]]  # by time
    assert [n["note_id"] for n in ok(api_client.get("/api/v1/notes"), 200, "VideoNotePage")["items"]] == [n["note_id"] for n in listed]
    edited = ok(api_client.patch(f"{base}/{first['note_id']}", json={"text": "FOLLOW sets decide the reduce columns"}), 200, "VideoNote")
    assert edited["text"].startswith("FOLLOW") and edited["updated_at"] >= first["updated_at"]
    assert api_client.delete(f"{base}/{first['note_id']}").status_code == 204
    assert api_client.delete(f"{base}/{first['note_id']}").status_code == 404
    assert [n["note_id"] for n in ok(api_client.get(base))["items"]] == ["lmn3k2-ab12cd"]


def test_notes_are_validated(api_client: TestClient, make_video: Callable[..., str]) -> None:
    video_id = make_video(status="ready", duration_s=100.0)
    base = f"/api/v1/videos/{video_id}/notes"
    assert api_client.post(base, json={"t_seconds": 500, "text": "after the end"}).status_code == 422
    assert api_client.post(base, json={"t_seconds": 5, "text": ""}).status_code == 422  # neither text nor a quote
    assert api_client.post(base, json={"t_seconds": 5, "text": "x" * 2001}).status_code == 422
    assert api_client.post(base, json={"t_seconds": 5, "text": "x", "note_id": "../../etc"}).status_code == 422
    assert api_client.post("/api/v1/videos/00000000-0000-4000-8000-000000000000/notes", json={"t_seconds": 5, "text": "x"}).status_code == 404
    other = make_video(status="ready", duration_s=100.0)
    ok(api_client.post(base, json={"note_id": "shared-id", "t_seconds": 5, "text": "mine"}), 201)
    assert api_client.post(f"/api/v1/videos/{other}/notes", json={"note_id": "shared-id", "t_seconds": 5, "text": "x"}).status_code == 409


def test_resume_is_saved_and_notes_go_with_their_video(api_client: TestClient, make_video: Callable[..., str],
                                                       db: sqlite3.Connection) -> None:
    video_id = make_video(status="ready", duration_s=600.0)
    assert api_client.put(f"/api/v1/videos/{video_id}/resume", json={"resume_s": 312.5}).status_code == 204
    summary = ok(api_client.get(f"/api/v1/videos/{video_id}"))
    video = summary.get("video", summary)
    assert video["resume_s"] == 312.5 and video["resume_at"]
    assert api_client.put(f"/api/v1/videos/{video_id}/resume", json={"resume_s": 9999}).status_code == 422
    ok(api_client.post(f"/api/v1/videos/{video_id}/notes", json={"t_seconds": 5, "text": "goes with the lecture"}), 201)
    assert api_client.delete(f"/api/v1/videos/{video_id}").status_code == 204
    assert db.execute("SELECT COUNT(*) FROM video_notes").fetchone()[0] == 0
