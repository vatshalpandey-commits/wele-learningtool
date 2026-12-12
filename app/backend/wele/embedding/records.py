"""The ``chunking`` stage (WF-01 section 6): the record list for Qdrant, written as the ``records`` artifact.

* **Transcript records** (``audio_transcript``): chunks of the effective transcript (:mod:`wele.embedding.chunking`),
  with ``content_text_en`` from the ``pivot`` artifact and the worst member ``pivot_status``.
* **Visual records** (``visual_description``): one per kept frame with a description (English).
* **OCR records** (``ocr_text``): one per kept frame whose OCR text has at least 3 non-space characters.
* **I13**: visual and OCR records get ``spoken_context_en``, the English pivot of the segments overlapping the first
  60 s of the frame's span, joined and capped at 1,200 characters.

``record_id`` = UUIDv5 of ``video_id|content_type|start_ms|seq``, so a re-run reproduces the IDs. A record whose
content is unchanged since the previous ``records`` artifact keeps its ``created_at``. Every payload passes the
schema and the audit rules before the artifact is written.
"""

from __future__ import annotations

import logging
import sqlite3
import uuid
from collections.abc import Sequence
from contextlib import closing
from typing import Any

from wele import PIPELINE_VERSION
from wele.asr.guards import detect_script
from wele.asr.transcript import TranscriptMissing, effective_transcript
from wele.embedding.bge_m3 import EMBED_KEY
from wele.embedding.chunking import (
    ChunkPolicy,
    cap_text,
    chunk_language_shares,
    chunk_segments,
    language_of,
    text_language_shares,
)
from wele.ids import record_id_for
from wele.multilingual.translation import SCRIPT_OF
from wele.registry import UNRESOLVED_REVISION, model_ref
from wele.storage.db import connect
from wele.timeutil import utc_now_iso
from wele.vectordb.audit import hms, payload_problems
from wele.worker.stages import StageContext, StageError

log = logging.getLogger("wele.embedding")

SPOKEN_WINDOW_S = 60.0
SPOKEN_MAX_CHARS = 1200
CONTENT_MAX_CHARS = 6000
OCR_MIN_CHARS = 3
STATUS_ORDER = {"source_en": 0, "translated": 1, "failed": 2}
ENGINE_KEYS = {"whisper": "asr.whisper-large-v3", "indicconformer": "asr.indicconformer-600m", "tesseract": "ocr.tesseract",
               "surya": "ocr.surya"}
# Fields that do not describe the content: a record with only these changed is "unchanged".
VOLATILE = ("artifact_id", "created_at", "pipeline_version", "embed_model")


def _ref_for(conn: sqlite3.Connection, key: str, fallback: str | None) -> str:
    row = conn.execute("SELECT revision FROM models WHERE model_key = ?", (key,)).fetchone()
    if row is not None and row["revision"] and row["revision"] != UNRESOLVED_REVISION:
        return model_ref(key, row["revision"])
    return fallback or f"{key}@{UNRESOLVED_REVISION}"


def embed_model_ref(ctx: StageContext) -> str:
    from wele.embedding.stages import backends_for

    try:
        return backends_for(ctx).resolve(EMBED_KEY).ref
    except Exception:
        with closing(connect(ctx.resolver.db_path)) as conn:
            return _ref_for(conn, EMBED_KEY, None)


class _Inputs:
    def __init__(self, ctx: StageContext) -> None:
        video_id = ctx.video_id or ""
        store = ctx.artifacts
        try:
            transcript = effective_transcript(store, video_id)
            self.segments = sorted(transcript.segments, key=lambda s: (float(s["start"]), s["segment_id"]))
            self.asr = transcript.asr_artifact
            ids = transcript.input_ids
        except TranscriptMissing:
            self.segments, self.asr, ids = [], None, []
        self.pivot_info = store.current(video_id, "pivot")
        self.frames_info = store.current(video_id, "frames")
        self.ocr_info = store.current(video_id, "ocr")
        self.desc_info = store.current(video_id, "visual_descriptions")
        for info in (self.pivot_info, self.frames_info, self.ocr_info, self.desc_info):
            if info is not None:
                ids.append(info.artifact_id)
        self.input_ids = ids
        self.pivot = {(i["item_kind"], i["item_id"]): i for i in store.read(self.pivot_info)["data"]["items"]} if self.pivot_info else {}
        self.frames = store.read(self.frames_info)["data"]["frames"] if self.frames_info else []
        self.ocr = {f["frame_id"]: f for f in store.read(self.ocr_info)["data"]["frames"]} if self.ocr_info else {}
        self.descriptions = {d["frame_id"]: d for d in store.read(self.desc_info)["data"]["frames"]} if self.desc_info else {}


def chunking_params(ctx: StageContext, inputs: _Inputs, embed_ref: str) -> dict[str, Any]:
    return {"policy": ChunkPolicy.from_settings(ctx.settings).as_dict(), "inputs": inputs.input_ids, "embed_model": embed_ref,
            "spoken_window_s": SPOKEN_WINDOW_S, "spoken_max_chars": SPOKEN_MAX_CHARS, "pipeline_version": PIPELINE_VERSION}


def chunking_reuse(ctx: StageContext) -> str | None:
    inputs = _Inputs(ctx)
    found = ctx.artifacts.matching(ctx.video_id or "", "records", "", None, chunking_params(ctx, inputs, embed_model_ref(ctx)))
    return found.artifact_id if found else None


def _pivot_text(inputs: _Inputs, segment: dict[str, Any]) -> tuple[str, str]:
    item = inputs.pivot.get(("segment", segment["segment_id"]))
    if item is None:
        if segment["language"] == "en":
            return str(segment["text"]), "source_en"
        return "", "failed"  # no pivot yet: original-language vectors only
    return str(item["text_en"]), str(item["status"])


def spoken_context(inputs: _Inputs, span_start: float, span_end: float) -> str | None:
    """I13: the English pivot of the segments overlapping the frame's first 60 s on screen."""
    window_end = min(span_end, span_start + SPOKEN_WINDOW_S)
    texts: list[str] = []
    for segment in inputs.segments:
        if float(segment["end"]) <= span_start or float(segment["start"]) >= window_end:
            continue
        text, status = _pivot_text(inputs, segment)
        if status != "failed" and text.strip():
            texts.append(text.strip())
    joined = " ".join(texts).strip()
    return cap_text(joined, SPOKEN_MAX_CHARS) if joined else None


def _languages(language: str, text: str, share_min: float) -> tuple[str, list[str]]:
    """An OCR frame's language; a ``mixed`` frame is split by the scripts of its text (Latin counts as ``en``)."""
    if language != "mixed":
        return language, [language]
    return language_of(text_language_shares(text), "en", share_min)


def build_records(ctx: StageContext, inputs: _Inputs, video: sqlite3.Row, artifact_id: str, embed_ref: str) -> list[dict[str, Any]]:
    policy = ChunkPolicy.from_settings(ctx.settings)
    video_id = str(video["video_id"])
    duration = float(video["duration_s"]) if video["duration_s"] is not None else None
    video_ref = video["playback_path"] or video["original_path"]
    now = utc_now_iso()
    out: list[dict[str, Any]] = []
    seen: dict[tuple[str, int], int] = {}

    def clamp(t: float) -> float:
        t = round(max(0.0, float(t)), 3)
        return min(t, round(duration, 3)) if duration is not None else t

    def base(content_type: str, start: float, end: float, chunk_index: int) -> dict[str, Any]:
        start, end = clamp(start), clamp(end)
        end = max(start, end)
        key = (content_type, round(start * 1000))
        seq = seen.get(key, 0)
        seen[key] = seq + 1
        record_id = record_id_for(video_id, content_type, start, seq)
        return {"record_id": record_id, "video_id": video_id, "content_type": content_type, "start_timestamp": start,
                "start_timestamp_hms": hms(start), "end_timestamp": end, "end_timestamp_hms": hms(end),
                "video_ref": video_ref, "chunk_index": chunk_index, "embed_model": embed_ref, "artifact_id": artifact_id,
                "pipeline_version": PIPELINE_VERSION, "created_at": now}

    with closing(connect(ctx.resolver.db_path)) as conn:
        asr_fallback = inputs.asr.model_ref if inputs.asr else None
        refs = {engine: _ref_for(conn, key, None) for engine, key in ENGINE_KEYS.items()}
        pivot_ref = inputs.pivot_info.model_ref if inputs.pivot_info else None
        ocr_ref = inputs.ocr_info.model_ref if inputs.ocr_info else None
        vlm_ref = inputs.desc_info.model_ref if inputs.desc_info else None

    # Transcript chunks.
    slides = [float(f["span_start"]) for f in inputs.frames]
    for index, members in enumerate(chunk_segments(inputs.segments, slides, policy)):
        segs = [inputs.segments[i] for i in members]
        text = cap_text(" ".join(str(s["text"]).strip() for s in segs), CONTENT_MAX_CHARS)
        pivots = [_pivot_text(inputs, s) for s in segs]
        status = max((p[1] for p in pivots), key=lambda s: STATUS_ORDER[s])
        text_en = "" if status == "failed" else cap_text(" ".join(p[0].strip() for p in pivots if p[0].strip()), CONTENT_MAX_CHARS)
        language, languages = language_of(chunk_language_shares(segs), segs[0]["language"], policy.language_share_min)
        engines = {s.get("engine") for s in segs}
        engine = engines.pop() if len(engines) == 1 else None
        producer = refs.get(str(engine)) if engine else None
        if producer is None or producer.endswith(UNRESOLVED_REVISION):
            producer = asr_fallback or producer or f"{ENGINE_KEYS['whisper']}@{UNRESOLVED_REVISION}"
        confidences = [float(s["confidence"]) for s in segs if s.get("confidence") is not None]
        record = base("audio_transcript", float(segs[0]["start"]), float(segs[-1]["end"]), index)
        record.update({
            "language": language, "languages": languages, "script": detect_script(text) or SCRIPT_OF.get(language, "mixed"),
            "content_text": text, "content_text_en": text_en if status != "source_en" else text, "pivot_status": status,
            "source_reference": video["original_path"], "segment_refs": [s["segment_id"] for s in segs],
            "confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
            "producer_model": producer, "pivot_model": pivot_ref if status == "translated" else None,
        })
        out.append(record)

    # Visual and OCR records, one of each per kept frame.
    for frame in inputs.frames:
        frame_id = frame["frame_id"]
        number = int(frame_id[3:])
        spoken = spoken_context(inputs, float(frame["span_start"]), float(frame["span_end"]))
        common = {"frame_id": frame_id, "frame_ref": frame["image_ref"], "source_reference": frame["image_ref"],
                  "spoken_context_en": spoken}
        description = inputs.descriptions.get(frame_id)
        if description is not None:
            text = str(description["description_en"]).strip()
            if description.get("code_text"):
                text = f"{text}\n\n{description['code_text']}"
            text = cap_text(text, CONTENT_MAX_CHARS)
            record = base("visual_description", float(frame["span_start"]), float(frame["span_end"]), number)
            record.update({"language": "en", "languages": ["en"], "script": detect_script(text) or "Latn",
                           "content_text": text, "content_text_en": text, "pivot_status": "source_en",
                           "visual_kind": description["visual_kind"], "confidence": None,
                           "producer_model": vlm_ref or f"vlm.qwen3.5-9b@{UNRESOLVED_REVISION}", "pivot_model": None, **common})
            out.append(record)
        ocr = inputs.ocr.get(frame_id)
        if ocr is not None and len("".join(str(ocr["full_text"]).split())) >= OCR_MIN_CHARS:
            text = cap_text(str(ocr["full_text"]).strip(), CONTENT_MAX_CHARS)
            language, languages = _languages(str(ocr["language"]), text, policy.language_share_min)
            item = inputs.pivot.get(("ocr_frame", frame_id))
            if language == "en" and (item is None or item["status"] == "source_en"):
                status, text_en = "source_en", text
            elif item is None:
                status, text_en = "failed", ""
            else:
                status, text_en = str(item["status"]), str(item["text_en"])
                if status == "source_en":
                    text_en = text
            confidences = [float(l["confidence"]) for l in ocr["lines"] if l.get("confidence") is not None]
            producer = refs["tesseract"] if ocr["engine"] == "tesseract" else (ocr_ref or refs["surya"])
            record = base("ocr_text", float(frame["span_start"]), float(frame["span_end"]), number)
            record.update({"language": language, "languages": languages, "script": ocr["script"],
                           "content_text": text, "content_text_en": cap_text(text_en, CONTENT_MAX_CHARS), "pivot_status": status,
                           "confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
                           "producer_model": producer, "pivot_model": pivot_ref if status == "translated" else None, **common})
            out.append(record)
    return out


def _content(record: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k not in VOLATILE}


def keep_created_at(records: Sequence[dict[str, Any]], previous: Sequence[dict[str, Any]]) -> int:
    """Unchanged records keep the ``created_at`` of the previous artifact. Returns how many were unchanged."""
    old = {r["record_id"]: r for r in previous}
    same = 0
    for record in records:
        prior = old.get(record["record_id"])
        if prior is not None and _content(prior) == _content(record):
            record["created_at"] = prior["created_at"]
            same += 1
    return same


def chunking_stage(ctx: StageContext) -> None:
    video_id = ctx.video_id or ""
    with closing(connect(ctx.resolver.db_path)) as conn:
        video = conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()
    if video is None:
        raise StageError("E_INTERNAL", "The video of this job no longer exists", retryable=False)
    inputs = _Inputs(ctx)
    embed_ref = embed_model_ref(ctx)
    artifact_id = str(uuid.uuid4())
    records = build_records(ctx, inputs, video, artifact_id, embed_ref)
    previous = ctx.artifacts.latest(video_id, "records")
    unchanged = keep_created_at(records, ctx.artifacts.read(previous)["data"]["records"]) if previous else 0
    duration = float(video["duration_s"]) if video["duration_s"] is not None else None
    for record in records:  # I6, AC-10: nothing invalid reaches the artifact or Qdrant
        problems = payload_problems(record, duration, ctx.resolver)
        if problems:
            raise StageError("E_INTERNAL", f"Record {record['record_id']} ({record['content_type']} at "
                             f"{record['start_timestamp_hms']}) is invalid: {'; '.join(problems[:3])}", retryable=False)
    ctx.artifacts.write(video_id=video_id, artifact_type="records", artifact_id=artifact_id,
                        data={"chunking": chunking_params(ctx, inputs, embed_ref), "records": records},
                        params=chunking_params(ctx, inputs, embed_ref), inputs=inputs.input_ids)
    ctx.progress(1, 1)
    counts: dict[str, int] = {}
    for record in records:
        counts[record["content_type"]] = counts.get(record["content_type"], 0) + 1
    log.info("chunking %s: %s records (%d unchanged since the last run)", video_id, counts, unchanged)
