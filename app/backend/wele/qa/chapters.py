"""Chapters and summaries at ingest (I15): the ``chaptering`` stage (WF-01 section 5) and chapter translations.

The stage runs after ``vector_upsert``, so the video is already Ready and questions never wait for it. Under the GPU
lease ``qwen3.5:9b`` (structured output, thinking off) reads the English pivot of the transcript chunks and the slide
descriptions in 10-minute windows and proposes topic boundaries, chosen among the slide changes. Each chapter gets a
title (at most 80 characters) and a two-line summary; a last call writes the whole-video summary. Everything is in
English, in the ``chapters`` artifact (variant ``''``). Boundaries are snapped to the nearest slide change (± 30 s),
chapters shorter than 20 s merge into the one before, and neighbours with the same title merge.

A failure only logs a warning (``W_CHAPTERS_FAILED``): the video stays Ready and the job succeeds.

``GET /videos/{id}/chapters?lang=hi|ta|ml`` translates the English chapters on the CPU the first time and caches
them as the ``chapters`` variant of that language (:func:`chapters_in`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from typing import Any

from wele.prompting import fence, with_rule
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect
from wele.worker.stages import JobLeaseLost, StageContext, StageError, StopRequested

log = logging.getLogger("wele.chapters")

WINDOW_S = 600.0
SNAP_S = 30.0
MIN_CHAPTER_S = 20.0
MIN_LAST_CHAPTER_S = 10.0  # a chapter that starts in the last seconds of the video joins the one before
TITLE_MAX = 80
SUMMARY_MAX = 600
LINE_MAX = 280
NUM_CTX = 16384
TEMPERATURE = 0.2
KEEP_ALIVE = "5m"
# Output caps: a window has one to three chapters (about 150 tokens each) and the summary is a few sentences. Without
# them qwen3.5 sometimes keeps adding chapters until Ollama gives up (seen with 5,600 tokens and a 500 error).
WINDOW_MAX_TOKENS = 1024
SUMMARY_MAX_TOKENS = 512

WINDOW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["chapters"],
    "additionalProperties": False,
    "properties": {
        "chapters": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["start", "title", "summary"],
                "additionalProperties": False,
                "properties": {
                    "start": {"type": "number", "minimum": 0},
                    "title": {"type": "string", "minLength": 1, "maxLength": TITLE_MAX},
                    # The length limit is enforced while the model writes (Ollama turns the schema into a grammar). Without
                    # it the 9B model sometimes thought aloud inside the summary of a short lecture until the reply was
                    # cut off mid-JSON, and the lecture got no chapters at all (real-media acceptance, 2026-11-13).
                    "summary": {"type": "string", "minLength": 1, "maxLength": SUMMARY_MAX},
                },
            },
        },
    },
}
# Titles and summaries that run long are cut (to 80 and 600 characters) rather than thrown away.
LENIENT_WINDOW_SCHEMA: dict[str, Any] = json.loads(json.dumps(WINDOW_SCHEMA).replace(f', "maxLength": {TITLE_MAX}', "")
                                                   .replace(f', "maxLength": {SUMMARY_MAX}', ""))
SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["video_summary"],
    "additionalProperties": False,
    "properties": {"video_summary": {"type": "string", "minLength": 1}},
}

WINDOW_INSTRUCTIONS = """You split one part of a lecture video into chapters. Answer with JSON only, matching the given schema.
- Each chapter is one topic. Start a new chapter only where the topic changes; most 10-minute parts have one to three chapters.
- start: the chapter's start in seconds. Choose it from the candidate start times you are given (they are slide changes).
- title: at most 80 characters, in English, naming the topic.
- summary: exactly two short lines in English, separated by a line break: what is explained, then the key point.
- Use only what the transcript and the slide descriptions say."""

SUMMARY_INSTRUCTIONS = """You write the summary of a whole lecture video from its chapters. Answer with JSON only, matching the given schema.
video_summary: three to five sentences in English covering the main topics in order. Use only the chapters given."""

PROMPT_VERSION = hashlib.sha256((WINDOW_INSTRUCTIONS + SUMMARY_INSTRUCTIONS + json.dumps([WINDOW_SCHEMA, SUMMARY_SCHEMA],
                                                                                         sort_keys=True)).encode()).hexdigest()[:12]


def to_hms(seconds: float) -> str:
    total = int(max(0.0, seconds))
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


# Planning the calls ---------------------------------------------------------------------------------------

@dataclass
class Window:
    start: float
    end: float
    lines: list[str]
    candidates: list[float]


def make_windows(records: Sequence[dict[str, Any]], slide_starts: Sequence[float], duration: float,
                 window_s: float = WINDOW_S) -> list[Window]:
    """The English transcript and slide descriptions in ``window_s`` windows, with the slide changes as candidates."""
    out = []
    n = max(1, int(-(-duration // window_s)))
    for i in range(n):
        lo, hi = i * window_s, min(duration, (i + 1) * window_s)
        lines = []
        for r in sorted(records, key=lambda r: (r["start_timestamp"], r["content_type"])):
            if not lo <= float(r["start_timestamp"]) < hi:
                continue
            text = str(r.get("content_text_en") or r.get("content_text") or "").strip()
            if not text:
                continue
            if r["content_type"] == "audio_transcript":
                lines.append(f"[{to_hms(r['start_timestamp'])}–{to_hms(r['end_timestamp'])}] {text}")
            elif r["content_type"] == "visual_description":
                lines.append(f"[{to_hms(r['start_timestamp'])}] Slide {r.get('frame_id', '')}: {text}")
        candidates = sorted({lo, *(s for s in slide_starts if lo <= s < hi)})
        if lines:
            out.append(Window(lo, hi, lines, candidates))
    return out


def window_body(model: str, window: Window) -> dict[str, Any]:
    starts = ", ".join(f"{s:.1f} ({to_hms(s)})" for s in window.candidates)
    content = (f"This part runs from {to_hms(window.start)} to {to_hms(window.end)}.\n"
               f"Candidate start times in seconds: {starts}\n\nTranscript (English) and slides:\n"
               + fence("\n".join(window.lines), "lecture"))
    return {"model": model, "stream": False, "think": False, "keep_alive": KEEP_ALIVE, "format": WINDOW_SCHEMA,
            "options": {"temperature": TEMPERATURE, "num_ctx": NUM_CTX, "num_predict": WINDOW_MAX_TOKENS},
            "messages": [{"role": "system", "content": with_rule(WINDOW_INSTRUCTIONS, "lecture")}, {"role": "user", "content": content}]}


def summary_body(model: str, chapters: Sequence[dict[str, Any]]) -> dict[str, Any]:
    listing = "\n".join(f"{to_hms(c['start'])} {c['title']}: {c['summary']}" for c in chapters)
    return {"model": model, "stream": False, "think": False, "keep_alive": KEEP_ALIVE, "format": SUMMARY_SCHEMA,
            "options": {"temperature": TEMPERATURE, "num_ctx": NUM_CTX, "num_predict": SUMMARY_MAX_TOKENS},
            "messages": [{"role": "system", "content": with_rule(SUMMARY_INSTRUCTIONS, "lecture")},
                         {"role": "user", "content": f"Chapters:\n{fence(listing, 'lecture')}"}]}


def _parse(content: str, schema: dict[str, Any]) -> dict[str, Any] | None:
    import jsonschema

    try:
        value = json.loads(content)
        jsonschema.validate(value, schema)
    except (ValueError, TypeError, jsonschema.ValidationError):
        return None
    return value  # type: ignore[no-any-return]


def _salvage_chapters(content: str) -> dict[str, Any] | None:
    """The complete chapter objects of a reply that was cut off (or otherwise not valid JSON as a whole). None when
    there is none."""
    import jsonschema

    item_schema = LENIENT_WINDOW_SCHEMA["properties"]["chapters"]["items"]
    start = content.find("[", content.find('"chapters"'))
    if start < 0:
        return None
    decoder, at, found = json.JSONDecoder(), start + 1, []
    while True:
        at = content.find("{", at)
        if at < 0:
            break
        try:
            value, end = decoder.raw_decode(content, at)
        except ValueError:
            break  # the cut-off object, and nothing complete after it
        try:
            jsonschema.validate(value, item_schema)
            found.append(value)
        except jsonschema.ValidationError:
            pass
        at = end
    return {"chapters": found} if found else None


def _parse_window(content: str) -> dict[str, Any] | None:
    return _parse(content, LENIENT_WINDOW_SCHEMA) or _salvage_chapters(content)


def _clean_summary(text: str) -> str:
    lines = [" ".join(line.split()) for line in str(text).replace("\r", "").split("\n") if line.strip()]
    if len(lines) > 2:
        lines = [lines[0], " ".join(lines[1:])]
    return "\n".join(line[:LINE_MAX] for line in lines)[:SUMMARY_MAX].strip()


def assemble(proposed: Sequence[dict[str, Any]], slide_starts: Sequence[float], duration: float,
             frames: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Snap, order, merge and number the proposed chapters; ends are the next start, the last ends with the video."""
    def snap(t: float) -> float:
        near = [s for s in slide_starts if abs(s - t) <= SNAP_S]
        return min(near, key=lambda s: abs(s - t)) if near else t

    items: list[dict[str, Any]] = sorted(({"start": max(0.0, min(duration, snap(float(p["start"])))), "title": " ".join(str(p["title"]).split())[:TITLE_MAX],
                     "summary": _clean_summary(p["summary"])} for p in proposed if str(p.get("title", "")).strip()),
                   key=lambda c: c["start"])
    merged: list[dict[str, Any]] = []
    for item in items:
        if not item["summary"]:
            continue
        if not merged:
            item["start"] = 0.0
            merged.append(item)
        elif item["start"] - merged[-1]["start"] < MIN_CHAPTER_S or item["title"].lower() == merged[-1]["title"].lower():
            continue
        else:
            merged.append(item)
    if len(merged) > 1 and duration - merged[-1]["start"] < MIN_LAST_CHAPTER_S:
        merged.pop()  # a chapter in the last seconds of the video (seen: 3 s of an 8-minute lecture) joins the one before
    out = []
    for n, item in enumerate(merged, 1):
        end = merged[n]["start"] if n < len(merged) else duration
        out.append({"chapter_id": f"ch_{n:03d}", "start": round(item["start"], 3), "end": round(max(end, item["start"]), 3),
                    "title": item["title"], "summary": item["summary"],
                    "frame_ids": [f["frame_id"] for f in frames if item["start"] <= float(f["span_start"]) < end
                                  or (n == len(merged) and float(f["span_start"]) == end)]})
    return out


# The stage ------------------------------------------------------------------------------------------------

def _duration(ctx: StageContext, records: Sequence[dict[str, Any]]) -> float:
    with closing(connect(ctx.resolver.db_path)) as conn:
        row = conn.execute("SELECT duration_s FROM videos WHERE video_id = ?", (ctx.video_id,)).fetchone()
    if row is not None and row["duration_s"]:
        return float(row["duration_s"])
    return max((float(r["end_timestamp"]) for r in records), default=0.0)


def chapter_params(records_id: str) -> dict[str, Any]:
    return {"records": records_id, "prompt": PROMPT_VERSION, "window_s": WINDOW_S, "temperature": TEMPERATURE}


def chaptering_reuse(ctx: StageContext) -> str | None:
    info = ctx.artifacts.current(ctx.video_id or "", "records")
    current = ctx.artifacts.current(ctx.video_id or "", "chapters")
    if info is None or current is None:
        return None
    try:
        from wele.vision.stages import _vlm_model, backends_for

        _, ref = _vlm_model(ctx, backends_for(ctx).vlm())
    except Exception:
        return None
    found = ctx.artifacts.matching(ctx.video_id or "", "chapters", "", ref, chapter_params(info.artifact_id))
    return found.artifact_id if found else None


def chaptering_stage(ctx: StageContext) -> None:
    try:
        build_chapters(ctx)
    except (StopRequested, JobLeaseLost):
        raise
    except Exception as error:
        message = f"Chapters could not be made; the video stays ready: {getattr(error, 'message', None) or error}"[:400]
        log.warning("chaptering %s: %s", ctx.video_id, message)
        ctx.emit("error", message, level="warning",
                 data={"code": "W_CHAPTERS_FAILED", "message": message, "stage": "chaptering", "retryable": False})
        ctx.progress(1, 1)


def build_chapters(ctx: StageContext) -> None:
    from wele.asr.stages import GpuSlot, run_gpu_batches
    from wele.vision import describe as vlm
    from wele.vision.stages import _vlm_model, backends_for

    video_id = ctx.video_id or ""
    info = ctx.artifacts.current(video_id, "records")
    if info is None:
        raise StageError("E_INTERNAL", "There is no records artifact: chunking has not run", retryable=False)
    records = list(ctx.artifacts.read(info)["data"]["records"])
    frames_data = ctx.artifacts.read_data(video_id, "frames") or {"frames": []}
    frames = list(frames_data.get("frames", []))
    slide_starts = sorted({float(f["span_start"]) for f in frames})
    duration = _duration(ctx, records)
    windows = make_windows(records, slide_starts, duration)
    if not windows or duration <= 0:
        raise StageError("E_INTERNAL", "The video has no transcript or slide text to make chapters from", retryable=False)

    client = backends_for(ctx).vlm()
    name, ref = _vlm_model(ctx, client)
    proposed: list[dict[str, Any]] = []
    result: dict[str, Any] = {}

    def load() -> Any:
        try:
            client.load(name)
        except vlm.OllamaUnavailable as error:
            raise StageError("E_OLLAMA_UNAVAILABLE", str(error), retryable=True) from None

        class Loaded:
            def close(self) -> None:
                client.unload(name)
        return Loaded()

    def ask(body: dict[str, Any], parse: Callable[[str], dict[str, Any] | None]) -> dict[str, Any] | None:
        for attempt in range(2):
            try:
                parsed = parse(client.chat(body))
            except vlm.OllamaUnavailable:
                raise
            except Exception as error:
                log.warning("chaptering %s: request failed (attempt %d): %s", video_id, attempt + 1, error)
                continue
            if parsed is not None:
                return parsed
            body = {**body, "options": {**body["options"], "temperature": 0.0}}
        return None

    def work(_engine: Any, item: tuple[str, int]) -> None:
        kind, i = item
        if kind == "window":
            parsed = ask(window_body(name, windows[i]), _parse_window)
            if parsed:
                proposed.extend(c for c in parsed["chapters"] if windows[i].start - SNAP_S <= float(c["start"]) < windows[i].end)
            return
        chapters = assemble(proposed, slide_starts, duration, frames)
        if not chapters:
            raise StageError("E_INTERNAL", "The model proposed no usable chapters", retryable=False)
        parsed = ask(summary_body(name, chapters), lambda content: _parse(content, SUMMARY_SCHEMA))
        summary = " ".join(str((parsed or {}).get("video_summary", "")).split())
        if not summary:
            summary = " ".join(c["title"] + "." for c in chapters)
        result.update(chapters=chapters, video_summary=summary)

    items = [("window", i) for i in range(len(windows))] + [("summary", 0)]
    run_gpu_batches(ctx, "chaptering", GpuSlot(load), [[item] for item in items], work)
    data = {"language": "en", "video_summary": result["video_summary"], "chapters": result["chapters"]}
    ctx.artifacts.write(video_id=video_id, artifact_type="chapters", data=data, model_ref=ref,
                        params=chapter_params(info.artifact_id), inputs=[info.artifact_id])
    log.info("chaptering %s: %d chapters from %d windows", video_id, len(data["chapters"]), len(windows))


def register_chaptering(registry: Any) -> None:
    registry.register("chaptering", chaptering_stage, gpu=True, reuse=chaptering_reuse)


# Chapters in another language (the chapters endpoint) ----------------------------------------------------------

_translate_locks: dict[tuple[str, str], threading.Lock] = {}
_locks_guard = threading.Lock()


def chapters_status(db_path: Any, video_id: str) -> str:
    """``pending`` while chaptering has not finished for the video's latest run of it, ``failed`` when it finished
    without chapters."""
    with closing(connect(db_path)) as conn:
        row = conn.execute("SELECT s.status, j.status AS job_status FROM job_stages s JOIN jobs j ON j.job_id = s.job_id"
                           " WHERE s.video_id = ? AND s.stage = 'chaptering' ORDER BY s.started_at DESC LIMIT 1",
                           (video_id,)).fetchone()
    if row is not None and row["status"] in ("succeeded", "skipped", "failed") and row["job_status"] in ("succeeded", "failed", "cancelled"):
        return "failed"
    return "pending"


def chapters_in(store: ArtifactStore, video_id: str, language: str,
                translate: Callable[[Sequence[str], str, str], list[str | None]]) -> dict[str, Any] | None:
    """The chapters in ``language`` (None when there are no English chapters). Translations are made once and cached
    as the ``chapters`` variant; a piece that fails to translate stays in English."""
    english_info = store.current(video_id, "chapters")
    if english_info is None:
        return None
    if language == "en":
        return dict(store.read(english_info)["data"])
    cached = store.current(video_id, "chapters", language)
    if cached is not None:
        return dict(store.read(cached)["data"])
    with _locks_guard:
        lock = _translate_locks.setdefault((video_id, language), threading.Lock())
    with lock:
        cached = store.current(video_id, "chapters", language)
        if cached is not None:
            return dict(store.read(cached)["data"])
        english = store.read(english_info)["data"]
        pieces: list[str] = [english["video_summary"]]
        for chapter in english["chapters"]:
            pieces.append(chapter["title"])
            pieces.extend(line for line in chapter["summary"].split("\n") if line.strip())
        done = translate(pieces, "en", language)
        out_pieces = [d if d else p for p, d in zip(pieces, done)]
        it = iter(out_pieces)
        summary = next(it)
        chapters = []
        for chapter in english["chapters"]:
            title = next(it)[:120]
            lines = [next(it) for line in chapter["summary"].split("\n") if line.strip()]
            chapters.append({**chapter, "title": title, "summary": "\n".join(lines)[:SUMMARY_MAX] or chapter["summary"]})
        data = {"language": language, "video_summary": summary, "chapters": chapters}
        store.write(video_id=video_id, artifact_type="chapters", variant=language, data=data,
                    params={"from": english_info.artifact_id, "translated": sum(1 for d in done if d)},
                    inputs=[english_info.artifact_id])
        return data


def api_chapters(video_id: str, data: dict[str, Any]) -> dict[str, Any]:
    """The ``Chapters`` response of api.schema.json."""
    return {"video_id": video_id, "language": data["language"], "video_summary": data["video_summary"],
            "chapters": [{"chapter_id": c["chapter_id"], "start": c["start"], "end": c["end"], "start_hms": to_hms(c["start"]),
                          "title": c["title"], "summary": c["summary"], "frame_ids": list(c["frame_ids"])}
                         for c in data["chapters"]]}
