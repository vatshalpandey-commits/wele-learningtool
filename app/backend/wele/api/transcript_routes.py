"""Transcript routes (REST_API "Transcript, frames and chapters"; I10 corrections, WF-03 section 6).

* ``GET /videos/{id}/transcript?view=orig`` returns the effective transcript (ASR segments with the
  corrections applied). ``view=en`` is served from the ``pivot`` artifact (WF-05 section 2): the English text, with
  the original in ``source_text``; a segment whose pivot failed shows its original text.
* ``view=hi|ta|ml`` returns the cached ``transcript_translation`` artifact (200). Without one (or after a correction
  made it stale) a ``translate_transcript`` job is queued at priority 200 and the answer is 202 with
  ``status = translating``, the job's ID and the original segments meanwhile. A transcript that is already in the
  target language is returned as it is. Every translated line keeps its ``segment_id`` and the original times.
* ``GET /videos/{id}/captions.vtt|srt?view=`` build captions from any view (I20, :mod:`wele.captions`); a view that is
  not cached answers 409 ``E_NOT_READY`` with ``details.job_id`` of the translation job that was started.
* ``PUT /videos/{id}/transcript/segments/{segment_id}`` appends a correction and queues a scoped
  ``rerun_stage`` job from ``pivot_translation``. A script mismatch is a warning, not an error.
* ``GET /videos/{id}/transcript/corrections`` lists the corrections (also the bake-off export).
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from typing import Any, Literal
from urllib.parse import quote

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from wele import jobs as job_states
from wele.api.body import validated
from wele.api.errors import ApiError
from wele.api.security import JsonRoute
from wele.api.state import ApiState, get_state
from wele.asr.transcript import (
    SegmentNotFound,
    TranscriptMissing,
    append_correction,
    effective_segments,
    effective_transcript,
    read_corrections,
)
from wele.captions import Cue, build_cues, srt, webvtt
from wele.ids import is_uuid
from wele.library import active_job
from wele.multilingual.transcript_translation import source_language
from wele.multilingual.translation import SCRIPT_OF
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import transaction
from wele.timeutil import utc_now_iso
from wele.worker.events import emit_event

router = APIRouter(prefix="/api/v1", route_class=JsonRoute, tags=["transcript"])

View = Literal["orig", "en", "hi", "ta", "ml"]
SEGMENT_ID = re.compile(r"^s_[0-9]{5,}$")
REINDEX_FROM = "pivot_translation"
TRANSLATION_PRIORITY = 200  # WF-05 section 2
_correction_lock = threading.Lock()
_translation_lock = threading.Lock()


def to_hms(seconds: float) -> str:
    total = int(max(0.0, seconds))
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def _video(conn: sqlite3.Connection, video_id: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone() if is_uuid(video_id) else None
    if row is None:
        raise ApiError("E_NOT_FOUND", f"No video {video_id}")
    return row  # type: ignore[no-any-return]


def _require_ready(video: sqlite3.Row, what: str) -> None:
    if video["status"] != "ready":
        raise ApiError("E_NOT_READY", f"The video is {video['status']}; {what} once it is ready",
                       details={"status": video["status"]})


def api_segment(segment: dict[str, Any]) -> dict[str, Any]:
    return {
        "segment_id": segment["segment_id"], "start": segment["start"], "end": segment["end"],
        "start_hms": to_hms(segment["start"]), "language": segment["language"], "script": segment["script"],
        "text": segment["text"], "source_text": None, "corrected": bool(segment.get("corrected")),
        "confidence": segment["confidence"],
    }


def read_transcript(state: ApiState, video_id: str, view: str) -> dict[str, Any]:
    with state.db() as conn:
        video = _video(conn, video_id)
    _require_ready(video, "the transcript is available")
    if view == "en":
        return english_transcript(state, video_id)
    if view != "orig":
        return translated_transcript(state, video_id, view)
    try:
        segments = effective_segments(ArtifactStore(state.resolver), video_id)
    except TranscriptMissing:
        segments = []  # a video without audio (or speech) has an empty transcript
    return {"video_id": video_id, "view": "orig", "status": "ready", "job_id": None,
            "segments": [api_segment(s) for s in segments]}


def english_view(segment: dict[str, Any], item: dict[str, Any] | None) -> dict[str, Any]:
    out = api_segment(segment)
    if item is None or item["status"] == "failed" or not item["text_en"]:
        return out  # no English for this segment: the original is shown
    if item["status"] == "translated":
        out.update({"text": item["text_en"], "source_text": segment["text"], "language": "en", "script": "Latn"})
    return out


def english_transcript(state: ApiState, video_id: str) -> dict[str, Any]:
    store = ArtifactStore(state.resolver)
    try:
        segments = effective_segments(store, video_id)
    except TranscriptMissing:
        segments = []
    info = store.current(video_id, "pivot") or store.latest(video_id, "pivot")  # stale only while a correction re-indexes
    if info is None and segments:
        raise ApiError("E_NOT_READY", "The English transcript is not available yet",
                       details={"view": "en", "reason": "no_pivot"})
    items = {i["item_id"]: i for i in store.read(info)["data"]["items"] if i["item_kind"] == "segment"} if info else {}
    return {"video_id": video_id, "view": "en", "status": "ready", "job_id": None,
            "segments": [english_view(s, items.get(s["segment_id"])) for s in segments]}


def start_translation(state: ApiState, video_id: str, target: str) -> str:
    """The ID of the active ``translate_transcript`` job for this video and language, queuing one if there is none."""
    with _translation_lock, state.db() as conn, transaction(conn):
        for row in conn.execute("SELECT job_id, params FROM jobs WHERE video_id = ? AND job_type = 'translate_transcript'"
                                " AND status IN ('queued', 'running')", (video_id,)):
            if json.loads(row["params"] or "{}").get("target") == target:
                return str(row["job_id"])
        job_id = str(uuid.uuid4())
        conn.execute("INSERT INTO jobs (job_id, job_type, video_id, status, priority, params, created_at)"
                     " VALUES (?, 'translate_transcript', ?, 'queued', ?, ?, ?)",
                     (job_id, video_id, TRANSLATION_PRIORITY, json.dumps({"target": target}), utc_now_iso()))
        emit_event(conn, "status_changed", "Job translate_transcript queued", job_id=job_id, video_id=video_id,
                   stage="translate_transcript",
                   data={"scope": "job", "old": None, "new": "queued", "job_type": "translate_transcript", "target": target})
        return job_id


def translated_transcript(state: ApiState, video_id: str, view: str) -> dict[str, Any]:
    store = ArtifactStore(state.resolver)
    try:
        transcript = effective_transcript(store, video_id)
        segments, input_ids = transcript.segments, set(transcript.input_ids)
    except TranscriptMissing:
        segments, input_ids = [], set()
    original = {"video_id": video_id, "view": view, "status": "ready", "job_id": None,
                "segments": [api_segment(s) for s in segments]}
    if all(source_language(s) == view for s in segments):
        return original  # nothing to translate: the transcript is already in this language
    info = store.current(video_id, "transcript_translation", view)
    if info is not None:  # fresh only if it was made from the transcript as it is now (a correction changes its inputs)
        with state.db() as conn:
            row = conn.execute("SELECT inputs FROM stage_artifacts WHERE artifact_id = ?", (info.artifact_id,)).fetchone()
        if row is None or set(json.loads(row["inputs"] or "[]")) != input_ids:
            info = None
    if info is None:
        original.update(status="translating", job_id=start_translation(state, video_id, view))
        return original
    lines = {line["segment_id"]: line["text"] for line in store.read(info)["data"]["lines"]}
    out = []
    for segment in segments:
        item = api_segment(segment)
        text = lines.get(segment["segment_id"])
        if text is not None and source_language(segment) != view:
            item.update(text=text, source_text=segment["text"], language=view, script=SCRIPT_OF[view])
        out.append(item)
    original["segments"] = out
    return original


@router.get("/videos/{video_id}/transcript")
async def get_transcript(request: Request, video_id: str, view: View = "orig") -> JSONResponse:
    result = await run_in_threadpool(read_transcript, get_state(request), video_id, view)
    return JSONResponse(result, status_code=202 if result["status"] == "translating" else 200)


# Captions (I20) ---------------------------------------------------------------------------------------------------

def caption_cues(state: ApiState, video_id: str, view: str) -> tuple[list[Cue], str]:
    """The cues of a view and the video's title. A view that is not cached yet: 409 with the translation job's ID."""
    transcript = read_transcript(state, video_id, view)
    if transcript["status"] != "ready":
        raise ApiError("E_NOT_READY", f"The {view} transcript is being translated; captions are available once it is done",
                       details={"view": view, "job_id": transcript["job_id"]})
    with state.db() as conn:
        title = str(_video(conn, video_id)["title"] or "captions")
    return build_cues(transcript["segments"]), title


def _download_name(title: str, view: str, extension: str) -> str:
    stem = re.sub(r"\s+", " ", re.sub(r'[\\/:*?"<>|\x00-\x1f]+', " ", title)).strip()[:80] or "captions"
    return f"{stem}.{view}.{extension}"


@router.get("/videos/{video_id}/captions.vtt")
async def get_captions_vtt(request: Request, video_id: str, view: View = "orig") -> Response:
    cues, _ = await run_in_threadpool(caption_cues, get_state(request), video_id, view)
    return Response(webvtt(cues), media_type="text/vtt", headers={"Content-Type": "text/vtt; charset=utf-8"})


@router.get("/videos/{video_id}/captions.srt")
async def get_captions_srt(request: Request, video_id: str, view: View = "orig") -> Response:
    cues, title = await run_in_threadpool(caption_cues, get_state(request), video_id, view)
    name = _download_name(title, view, "srt")
    ascii_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or f"captions.{view}.srt"
    disposition = 'attachment; filename="' + ascii_name + "\"; filename*=UTF-8''" + quote(name)
    headers = {"Content-Type": "application/x-subrip; charset=utf-8", "Content-Disposition": disposition}
    return Response(srt(cues), media_type="application/x-subrip", headers=headers)


def _queue_reindex(conn: sqlite3.Connection, video_id: str, segment_id: str) -> str:
    """Queue (or extend) the scoped re-index of the corrected segments (WF-01 section 7)."""
    active = active_job(conn, video_id)
    if active is not None:
        params = json.loads(active["params"] or "{}")
        scope = params.get("scope") or {}
        if active["job_type"] == "rerun_stage" and active["status"] == "queued" and active["from_stage"] == REINDEX_FROM \
                and isinstance(scope.get("segment_ids"), list):
            if segment_id not in scope["segment_ids"]:
                scope["segment_ids"].append(segment_id)
                params["scope"] = scope
                conn.execute("UPDATE jobs SET params = ? WHERE job_id = ? AND status = 'queued'", (json.dumps(params), active["job_id"]))
            return str(active["job_id"])
        raise ApiError("E_CONFLICT", "The video is being processed; try the correction again when it finishes",
                       details={"job_id": active["job_id"]})
    job_id = job_states.create_rerun(conn, video_id, REINDEX_FROM,
                                     {"scope": {"segment_ids": [segment_id]}, "reason": "transcript_correction"})
    emit_event(conn, "status_changed", "Job rerun_stage queued", job_id=job_id, video_id=video_id, stage=REINDEX_FROM,
               data={"scope": "job", "old": None, "new": "queued", "job_type": "rerun_stage"})
    return job_id


def correct_segment(state: ApiState, video_id: str, segment_id: str, text: str) -> dict[str, Any]:
    if not text.strip():
        raise ApiError("E_VALIDATION", "text must not be empty",
                       details={"errors": [{"loc": ["body", "text"], "msg": "must not be empty"}]})
    with _correction_lock, state.db() as conn:
        video = _video(conn, video_id)
        if not SEGMENT_ID.match(segment_id):
            raise ApiError("E_NOT_FOUND", f"No segment {segment_id}")
        _require_ready(video, "segments can be corrected")
        active = active_job(conn, video_id)
        if active is not None and not (active["job_type"] == "rerun_stage" and active["status"] == "queued"
                                       and active["from_stage"] == REINDEX_FROM):
            raise ApiError("E_CONFLICT", "The video is being processed; try the correction again when it finishes",
                           details={"job_id": active["job_id"]})
        try:
            result = append_correction(ArtifactStore(state.resolver), video_id, segment_id, text)
        except (SegmentNotFound, TranscriptMissing):
            raise ApiError("E_NOT_FOUND", f"No segment {segment_id} in this transcript") from None
        except ValueError as error:
            raise ApiError("E_VALIDATION", str(error), details={"errors": [{"loc": ["body", "text"], "msg": str(error)}]}) from None
        try:
            with transaction(conn):
                job_id = _queue_reindex(conn, video_id, segment_id)
        except sqlite3.IntegrityError:
            raise ApiError("E_CONFLICT", "The video already has an active job") from None
    return {"segment_id": segment_id, "text": result.text, "warnings": result.warnings, "job_id": job_id}


@router.put("/videos/{video_id}/transcript/segments/{segment_id}", status_code=202)
async def put_segment(request: Request, video_id: str, segment_id: str) -> dict[str, Any]:
    body = await validated(request, "SegmentCorrection")
    return await run_in_threadpool(correct_segment, get_state(request), video_id, segment_id, body["text"])


def list_corrections(state: ApiState, video_id: str) -> dict[str, Any]:
    with state.db() as conn:
        _video(conn, video_id)
    corrections, _ = read_corrections(ArtifactStore(state.resolver), video_id)
    return {"video_id": video_id, "corrections": corrections}


@router.get("/videos/{video_id}/transcript/corrections")
async def get_corrections(request: Request, video_id: str) -> dict[str, Any]:
    return await run_in_threadpool(list_corrections, get_state(request), video_id)
