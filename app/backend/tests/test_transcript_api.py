"""Transcript API (REST_API "Transcript"): the effective transcript, corrections (I10) and the scoped re-index job."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import closing
from typing import Any

import pytest
from fastapi.testclient import TestClient

from wele.asr.transcript import effective_segments
from wele.contracts.validate import validate
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect
from wele.storage.paths import PathResolver

JSON = {"content-type": "application/json"}
SEGMENTS = [
    {"segment_id": "s_00001", "start": 0.8, "end": 4.2, "language": "en", "script": "Latn", "text": "hello world",
     "engine": "whisper", "confidence": 0.82, "words": [{"w": "hello", "start": 0.9, "end": 1.3}]},
    {"segment_id": "s_00002", "start": 3725.0, "end": 3731.5, "language": "ta", "script": "Taml", "text": "வணக்கம்",
     "engine": "indicconformer", "confidence": None},
]


@pytest.fixture
def resolver(api_client: TestClient) -> PathResolver:
    return api_client.app.state.wele.resolver  # type: ignore[no-any-return,attr-defined]


@pytest.fixture
def video(make_video: Callable[..., str], resolver: PathResolver) -> str:
    video_id = make_video(status="ready", has_audio=1, primary_language="en")
    ArtifactStore(resolver).write(video_id=video_id, artifact_type="asr_segments", data={"segments": SEGMENTS})
    return video_id


def ok(response: Any, status: int, definition: str) -> Any:
    assert response.status_code == status, response.text
    body = response.json()
    validate("api.schema.json", definition, body)
    return body


def error(response: Any, status: int) -> dict[str, Any]:
    assert response.status_code == status, response.text
    return response.json()["error"]  # type: ignore[no-any-return]


def jobs(resolver: PathResolver, video_id: str) -> list[Any]:
    with closing(connect(resolver.db_path)) as conn:
        return conn.execute("SELECT * FROM jobs WHERE video_id = ? ORDER BY created_at", (video_id,)).fetchall()


def put(client: TestClient, video_id: str, segment_id: str, text: Any) -> Any:
    return client.put(f"/api/v1/videos/{video_id}/transcript/segments/{segment_id}", content=json.dumps({"text": text}), headers=JSON)


def test_the_original_transcript(api_client: TestClient, video: str) -> None:
    body = ok(api_client.get(f"/api/v1/videos/{video}/transcript"), 200, "Transcript")
    assert (body["view"], body["status"], body["job_id"]) == ("orig", "ready", None)
    first, second = body["segments"]
    assert first == {"segment_id": "s_00001", "start": 0.8, "end": 4.2, "start_hms": "00:00:00", "language": "en", "script": "Latn",
                     "text": "hello world", "source_text": None, "corrected": False, "confidence": 0.82}
    assert second["start_hms"] == "01:02:05" and second["confidence"] is None


def test_the_english_view_needs_the_pivot_and_unknown_views_are_refused(api_client: TestClient, video: str) -> None:
    assert error(api_client.get(f"/api/v1/videos/{video}/transcript", params={"view": "en"}), 409)["code"] == "E_NOT_READY"
    assert error(api_client.get(f"/api/v1/videos/{video}/transcript", params={"view": "fr"}), 422)["code"] == "E_VALIDATION"


def test_unknown_or_unready_videos(api_client: TestClient, make_video: Callable[..., str]) -> None:
    assert error(api_client.get("/api/v1/videos/nope/transcript"), 404)["code"] == "E_NOT_FOUND"
    busy = make_video(status="transcribing")
    err = error(api_client.get(f"/api/v1/videos/{busy}/transcript"), 409)
    assert err["code"] == "E_NOT_READY" and err["details"]["status"] == "transcribing"
    assert error(put(api_client, busy, "s_00001", "x"), 409)["code"] == "E_NOT_READY"


def test_a_ready_video_without_audio_has_an_empty_transcript(api_client: TestClient, make_video: Callable[..., str]) -> None:
    silent = make_video(status="ready", has_audio=0)
    assert ok(api_client.get(f"/api/v1/videos/{silent}/transcript"), 200, "Transcript")["segments"] == []


def test_a_correction_is_stored_shown_and_reindexed(api_client: TestClient, video: str, resolver: PathResolver) -> None:
    body = ok(put(api_client, video, "s_00001", "  hello, world!  "), 202, "SegmentCorrectionResult")
    assert (body["segment_id"], body["text"], body["warnings"]) == ("s_00001", "hello, world!", [])
    [job] = jobs(resolver, video)
    assert job["job_id"] == body["job_id"] and (job["job_type"], job["status"], job["from_stage"]) == ("rerun_stage", "queued", "pivot_translation")
    assert json.loads(job["params"])["scope"] == {"segment_ids": ["s_00001"]}

    transcript = ok(api_client.get(f"/api/v1/videos/{video}/transcript"), 200, "Transcript")
    assert transcript["segments"][0]["text"] == "hello, world!" and transcript["segments"][0]["corrected"] is True
    assert transcript["segments"][1]["corrected"] is False

    store = ArtifactStore(resolver)
    assert store.read_data(video, "asr_segments")["segments"][0]["text"] == "hello world"  # never rewritten
    assert effective_segments(store, video)[0]["text"] == "hello, world!"  # what later stages read

    listing = ok(api_client.get(f"/api/v1/videos/{video}/transcript/corrections"), 200, "SegmentCorrectionList")
    [entry] = listing["corrections"]
    assert (entry["segment_id"], entry["original_text"], entry["corrected_text"]) == ("s_00001", "hello world", "hello, world!")


def test_corrections_while_the_reindex_is_queued_join_its_scope(api_client: TestClient, video: str, resolver: PathResolver) -> None:
    first = ok(put(api_client, video, "s_00001", "one"), 202, "SegmentCorrectionResult")["job_id"]
    second = ok(put(api_client, video, "s_00002", "வணக்கம் நண்பர்களே"), 202, "SegmentCorrectionResult")["job_id"]
    third = ok(put(api_client, video, "s_00001", "one again"), 202, "SegmentCorrectionResult")["job_id"]
    assert first == second == third
    [job] = jobs(resolver, video)
    assert json.loads(job["params"])["scope"]["segment_ids"] == ["s_00001", "s_00002"]
    listing = ok(api_client.get(f"/api/v1/videos/{video}/transcript/corrections"), 200, "SegmentCorrectionList")
    assert [c["corrected_text"] for c in listing["corrections"]] == ["one", "வணக்கம் நண்பர்களே", "one again"]
    assert listing["corrections"][2]["original_text"] == "hello world"  # the ASR text, not the previous correction
    assert ok(api_client.get(f"/api/v1/videos/{video}/transcript"), 200, "Transcript")["segments"][0]["text"] == "one again"


def test_a_running_job_blocks_corrections(api_client: TestClient, video: str, make_job: Callable[..., str]) -> None:
    make_job("rerun_stage", video, status="running", from_stage="ocr")
    err = error(put(api_client, video, "s_00001", "x"), 409)
    assert err["code"] == "E_CONFLICT"
    assert ok(api_client.get(f"/api/v1/videos/{video}/transcript/corrections"), 200, "SegmentCorrectionList")["corrections"] == []


def test_a_script_mismatch_is_a_warning(api_client: TestClient, video: str) -> None:
    body = ok(put(api_client, video, "s_00002", "vanakkam"), 202, "SegmentCorrectionResult")
    assert body["warnings"] == ["script_mismatch"]


@pytest.mark.parametrize(("text", "status"), [("", 422), ("   ", 422), ("x" * 2001, 422), (5, 422)])
def test_bad_text_is_refused(api_client: TestClient, video: str, text: Any, status: int) -> None:
    assert error(put(api_client, video, "s_00001", text), status)["code"] == "E_VALIDATION"


def test_unknown_segments(api_client: TestClient, video: str) -> None:
    assert error(put(api_client, video, "s_00099", "x"), 404)["code"] == "E_NOT_FOUND"
    assert error(put(api_client, video, "bogus", "x"), 404)["code"] == "E_NOT_FOUND"
    assert error(api_client.get("/api/v1/videos/00000000-0000-4000-8000-000000000000/transcript/corrections"), 404)["code"] == "E_NOT_FOUND"


def test_a_ready_video_without_a_transcript_cannot_be_corrected(api_client: TestClient, make_video: Callable[..., str]) -> None:
    silent = make_video(status="ready", has_audio=0)
    assert error(put(api_client, silent, "s_00001", "x"), 404)["code"] == "E_NOT_FOUND"
