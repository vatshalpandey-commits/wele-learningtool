"""Frame routes (REST_API "Transcript, frames and chapters").

* ``GET /videos/{id}/frames``: the kept frames for the slide strip (``FrameList``). ``E_NOT_READY`` until the
  video is Ready, like the transcript.
* ``GET /videos/{id}/frames/{frame_id}``: one frame with its description and OCR text (``FrameDetail``).
  ``spoken_context_en`` (I13) comes from the frame's record in the current ``records`` artifact: what was said
  during the frame's first 60 s on screen, in English (null when nothing was said).
"""

from __future__ import annotations

import re
from typing import Any

from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool

from wele.api.errors import ApiError
from wele.api.security import JsonRoute
from wele.api.state import ApiState, get_state
from wele.api.transcript_routes import _require_ready, _video, to_hms
from wele.storage.artifacts import ArtifactStore

router = APIRouter(prefix="/api/v1", route_class=JsonRoute, tags=["frames"])

FRAME_ID = re.compile(r"^kf_[0-9]{5,}$")


def _artifacts(state: ApiState, video_id: str) -> tuple[str, list[dict[str, Any]], dict[str, Any], dict[str, Any]] | None:
    """(frames artifact id, frames, descriptions by frame, OCR by frame), or None before visual_description has run."""
    store = ArtifactStore(state.resolver)
    frames_info = store.current(video_id, "frames")
    descriptions = store.read_data(video_id, "visual_descriptions")
    if frames_info is None or descriptions is None:
        return None
    ocr = store.read_data(video_id, "ocr") or {"frames": []}
    return (frames_info.artifact_id, store.read(frames_info)["data"]["frames"],
            {d["frame_id"]: d for d in descriptions["frames"]}, {o["frame_id"]: o for o in ocr["frames"]})


def frame_summary(video_id: str, artifact_id: str, frame: dict[str, Any], description: dict[str, Any] | None,
                  ocr: dict[str, Any] | None) -> dict[str, Any]:
    version = artifact_id[:8]
    frame_id = frame["frame_id"]
    return {
        "frame_id": frame_id, "span_start": frame["span_start"], "span_end": frame["span_end"],
        "start_hms": to_hms(frame["span_start"]), "end_hms": to_hms(frame["span_end"]),
        "visual_kind": description["visual_kind"] if description else "other",
        "thumb_url": f"/media/frames/{video_id}/{frame_id}/thumb?v={version}",
        "image_url": f"/media/frames/{video_id}/{frame_id}?v={version}",
        "has_ocr": bool(ocr and ocr["full_text"]),
    }


def list_frames(state: ApiState, video_id: str) -> dict[str, Any]:
    with state.db() as conn:
        video = _video(conn, video_id)
    _require_ready(video, "the frames are available")
    found = _artifacts(state, video_id)
    if found is None:
        return {"video_id": video_id, "frames": []}
    artifact_id, frames, descriptions, ocr = found
    return {"video_id": video_id, "frames": [frame_summary(video_id, artifact_id, f, descriptions.get(f["frame_id"]),
                                                            ocr.get(f["frame_id"])) for f in frames]}


def frame_detail(state: ApiState, video_id: str, frame_id: str) -> dict[str, Any]:
    with state.db() as conn:
        _video(conn, video_id)
    found = _artifacts(state, video_id) if FRAME_ID.fullmatch(frame_id) else None
    frame = next((f for f in found[1] if f["frame_id"] == frame_id), None) if found else None
    if found is None or frame is None:
        raise ApiError("E_NOT_FOUND", f"No frame {frame_id}")
    artifact_id, _, descriptions, ocr_by_frame = found
    description = descriptions.get(frame_id)
    ocr = ocr_by_frame.get(frame_id)
    return {
        "frame": frame_summary(video_id, artifact_id, frame, description, ocr),
        "description_en": description["description_en"] if description else "",
        "quoted_terms": description["quoted_terms"] if description else [],
        "code_text": description["code_text"] if description else None,
        "ocr": {"engine": ocr["engine"], "language": ocr["language"], "script": ocr["script"], "text": ocr["full_text"],
                "lines": [{"text": l["text"], "bbox": l["bbox"]} for l in ocr["lines"]]} if ocr and ocr["full_text"] else None,
        "spoken_context_en": spoken_context(state, video_id, frame_id),
    }


def spoken_context(state: ApiState, video_id: str, frame_id: str) -> str | None:
    data = ArtifactStore(state.resolver).read_data(video_id, "records")
    for record in (data or {}).get("records", []):
        if record.get("frame_id") == frame_id and record.get("spoken_context_en"):
            return str(record["spoken_context_en"])
    return None


@router.get("/videos/{video_id}/frames")
async def get_frames(request: Request, video_id: str) -> dict[str, Any]:
    return await run_in_threadpool(list_frames, get_state(request), video_id)


@router.get("/videos/{video_id}/frames/{frame_id}")
async def get_frame(request: Request, video_id: str, frame_id: str) -> dict[str, Any]:
    return await run_in_threadpool(frame_detail, get_state(request), video_id, frame_id)
