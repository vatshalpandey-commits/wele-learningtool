"""The ``translate_transcript`` stage (WF-05 section 2, AC-11): a transcript in Hindi, Tamil or Malayalam.

``GET /videos/{id}/transcript?view=hi|ta|ml`` returns the cached ``transcript_translation`` artifact (variant = the
target language) or queues a ``translate_transcript`` job at priority 200. The job:

* translates an English segment with IndicTrans2 en-indic and an Indian-language segment (``mixed`` uses its dominant
  Indian language) directly with indic-indic, with no English step; a segment already in the target language keeps its
  text;
* keeps every line's ``segment_id`` and the segment's original start and end, so click-to-seek and highlighting work;
* reuses the lines of the previous artifact whose source text and language did not change, so after an I10 correction
  only the corrected segments are translated again;
* runs on the GPU in batches of 32 sentences under the lease, like the ingest pivot.

A line that cannot be translated (placeholder lost, wrong script, odd length) keeps the original text and raises a
``W_TRANSLATION_FAILED`` warning, so the transcript never has a gap.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
from contextlib import closing
from typing import Any

from wele.asr.engines import ModelMissing, ResolvedModel, gpu_device
from wele.asr.stages import GpuSlot, run_gpu_batches
from wele.asr.transcript import TranscriptMissing, effective_transcript, overlay
from wele.multilingual import translation as mt
from wele.multilingual.pivot import TranslationBackends, backends_for
from wele.storage.db import connect
from wele.worker.stages import StageContext, StageError

log = logging.getLogger("wele.multilingual")

TARGETS = ("hi", "ta", "ml")
MAX_FAILED_EVENTS = 20


def source_language(segment: dict[str, Any]) -> str:
    """``en``, ``hi``, ``ta`` or ``ml``: ``mixed`` uses the dominant Indian language of the text."""
    language = segment["language"]
    return mt.dominant_indic(str(segment["text"])) if language == "mixed" else str(language)


def source_hash(segment: dict[str, Any], target: str) -> str:
    """Identifies what a line was translated from: a changed (corrected) segment gets a new hash."""
    return hashlib.sha256(f"{source_language(segment)}>{target}\n{segment['text']}".encode()).hexdigest()[:16]


def _params(input_ids: list[str], refs: dict[str, str | None], segments: list[dict[str, Any]], target: str) -> dict[str, Any]:
    return {"target": target, "inputs": list(input_ids), "models": refs, "beam": mt.BEAM, "max_tokens": mt.MAX_TOKENS,
            "sources": {s["segment_id"]: source_hash(s, target) for s in segments}}


def _model_keys(segments: list[dict[str, Any]], target: str) -> dict[str, str]:
    """``{source language: model key}`` of the translations this transcript needs."""
    return {src: mt.model_key(src, target) for src in {source_language(s) for s in segments} if src != target}


def _refs(backends: TranslationBackends, keys: dict[str, str]) -> dict[str, str | None]:
    refs: dict[str, str | None] = {}
    for key in sorted(set(keys.values())):
        try:
            refs[key] = backends.resolve(key).ref
        except ModelMissing:
            refs[key] = None
    return refs


def _target(ctx: StageContext) -> str:
    target = json.loads(ctx.job.get("params") or "{}").get("target")
    if target not in TARGETS:
        raise StageError("E_VALIDATION", f"A translate_transcript job needs params.target (one of {', '.join(TARGETS)})",
                         retryable=False)
    return str(target)


def _inputs(ctx: StageContext) -> tuple[list[dict[str, Any]], list[str]]:
    try:
        transcript = effective_transcript(ctx.artifacts, ctx.video_id or "")
    except TranscriptMissing:
        return [], []
    return transcript.segments, transcript.input_ids


def transcript_translation_reuse(ctx: StageContext) -> str | None:
    target = _target(ctx)
    segments, ids = _inputs(ctx)
    refs = _refs(backends_for(ctx), _model_keys(segments, target))
    found = ctx.artifacts.matching(ctx.video_id or "", "transcript_translation", target,
                                   _artifact_ref(refs), _params(ids, refs, segments, target))
    return found.artifact_id if found else None


def _engine_on_gpu(backends: TranslationBackends, model: Any) -> Any:
    """The translation engine for ``model`` on the GPU (loaded inside the GPU slot)."""
    return backends.engine(model, device=gpu_device())


def _artifact_ref(refs: dict[str, str | None]) -> str | None:
    return next((r for r in refs.values() if r), None)


def _previous_lines(ctx: StageContext, target: str, model_ref: str | None) -> dict[str, tuple[str, str]]:
    """``{segment_id: (source hash, translated text)}`` of the newest artifact (stale or not) for this target.

    The source of each old line is rebuilt from the artifacts that artifact was made from (its ASR segments and the
    corrections as they were then), so a segment corrected since gets a different hash and is translated again."""
    video_id = ctx.video_id or ""
    info = ctx.artifacts.latest(video_id, "transcript_translation", target)
    if info is None or info.model_ref != model_ref:
        return {}
    try:
        lines = {line["segment_id"]: line["text"] for line in ctx.artifacts.read(info)["data"]["lines"]}
        with closing(connect(ctx.resolver.db_path)) as conn:
            row = conn.execute("SELECT inputs FROM stage_artifacts WHERE artifact_id = ?", (info.artifact_id,)).fetchone()
            ids = json.loads(row["inputs"] or "[]") if row else []
            found = {r["artifact_type"]: r["path"] for r in conn.execute(
                f"SELECT artifact_type, path FROM stage_artifacts WHERE artifact_id IN ({','.join('?' * len(ids))})", ids)} if ids else {}
        segments = json.loads(ctx.resolver.physical(found["asr_segments"]).read_text(encoding="utf-8"))["data"]["segments"]
        corrections: list[dict[str, Any]] = []
        if "asr_corrections" in found:
            corrections = json.loads(ctx.resolver.physical(found["asr_corrections"]).read_text(encoding="utf-8"))["data"]["corrections"]
    except (OSError, ValueError, KeyError):
        return {}
    return {s["segment_id"]: (source_hash(s, target), lines[s["segment_id"]])
            for s in overlay(segments, corrections) if s["segment_id"] in lines}


def transcript_translation_stage(ctx: StageContext) -> None:
    video_id = ctx.video_id or ""
    target = _target(ctx)
    backends = backends_for(ctx)
    segments, input_ids = _inputs(ctx)
    keys = _model_keys(segments, target)
    refs = _refs(backends, keys)
    previous = _previous_lines(ctx, target, _artifact_ref(refs))

    lines: dict[str, str] = {}
    pending: dict[str, list[dict[str, Any]]] = {}  # source language -> segments to translate
    for segment in segments:
        sid, src = segment["segment_id"], source_language(segment)
        old = previous.get(sid)
        if src == target:
            lines[sid] = str(segment["text"])
        elif old is not None and old[0] == source_hash(segment, target):
            lines[sid] = old[1]  # unchanged since the last translation
        else:
            pending.setdefault(src, []).append(segment)

    failed: list[str] = []
    todo = sum(len(v) for v in pending.values())
    done = 0
    for src in sorted(pending):
        key = keys[src]
        try:
            model: ResolvedModel = backends.resolve(key)
        except ModelMissing:
            raise StageError("E_MODEL_LOAD", f"{key} is not in the local model cache. Run `wele setup models`.",
                             retryable=False) from None
        size = ctx.batch_size(mt.GPU_BATCH)
        group = pending[src]
        batches = [[group[i:i + size]] for i in range(0, len(group), size)]

        def work(engine: mt.TranslationEngine, batch: list[dict[str, Any]], src: str = src, size: int = size) -> None:
            results = mt.Translator(engine, batch_size=size).translate([str(s["text"]) for s in batch], src, target)
            for segment, result in zip(batch, results):
                if result.ok:
                    lines[segment["segment_id"]] = result.text
                else:
                    lines[segment["segment_id"]] = str(segment["text"])  # keep the original: no gaps in the transcript
                    failed.append(segment["segment_id"])

        slot = GpuSlot(functools.partial(_engine_on_gpu, backends, model))
        run_gpu_batches(ctx, f"transcript translation ({src} to {target})", slot, batches, work,
                        done_before=done, total=todo)
        done += len(group)

    data = {"target_language": target,
            "lines": [{"segment_id": s["segment_id"], "start": s["start"], "end": s["end"], "text": lines[s["segment_id"]]}
                      for s in segments]}
    params = _params(input_ids, refs, segments, target)
    info = ctx.artifacts.write(video_id=video_id, artifact_type="transcript_translation", variant=target, data=data,
                               model_ref=_artifact_ref(refs), params=params, inputs=input_ids)
    for sid in failed[:MAX_FAILED_EVENTS]:
        message = f"Segment {sid} could not be translated to {target}; the original text is shown"
        ctx.emit("error", message, level="warning",
                 data={"code": "W_TRANSLATION_FAILED", "message": message, "stage": "translate_transcript", "retryable": False})
    ctx.progress(1, 1)
    log.info("transcript %s -> %s: %d lines (%d translated now, %d failed) -> %s", video_id, target, len(data["lines"]), todo,
             len(failed), info.artifact_id)


def register_translation(registry: Any) -> None:
    """Registers the ``translate_transcript`` stage (like ``register_speech``/``register_indexing``)."""
    registry.register("translate_transcript", transcript_translation_stage, gpu=True, reuse=transcript_translation_reuse)
