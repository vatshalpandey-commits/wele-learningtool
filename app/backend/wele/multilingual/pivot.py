"""The ``pivot_translation`` stage (WF-05 section 1, I3): the English pivot of the transcript and the slide text.

Items: every segment of the effective transcript (I10 corrections applied) and every OCR frame with text.

* ``en`` items are copied unchanged (``source_en``).
* ``hi``/``ta``/``ml`` items are translated with IndicTrans2 indic-en on the GPU (fp16, beam 4, 32 sentences per
  batch, at most 256 tokens), one GPU lease per batch.
* ``mixed`` segments use their dominant Indian language as the source.
* OCR text is split into lines. Each line is translated from the language of its own script; Latin lines are kept.
* A failed item (placeholder lost, wrong script, odd length) gets ``status = failed`` and an empty ``text_en``.

A scoped re-run (``params.scope.segment_ids``, queued by a transcript correction) translates only those segments
again and copies every other item from the newest ``pivot`` artifact made by the same model.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from typing import Any, Protocol

from wele.asr.engines import GpuOutOfMemory, ModelMissing, ResolvedModel, gpu_device, resolve_local
from wele.asr.stages import GpuSlot, run_gpu_batches
from wele.asr.transcript import TranscriptMissing, effective_transcript
from wele.multilingual import translation as mt
from wele.storage.db import connect
from wele.worker.stages import StageContext, StageError

log = logging.getLogger("wele.multilingual")

MAX_FAILED_EVENTS = 20


# Backends (the tests swap in fakes through ``worker.translation_backends``) -----------------------------------

class TranslationBackends(Protocol):
    def resolve(self, model_key: str) -> ResolvedModel: ...
    def engine(self, model: ResolvedModel, *, device: str) -> mt.TranslationEngine: ...


class DefaultTranslationBackends:
    def __init__(self, settings: Any) -> None:
        self.settings = settings

    def resolve(self, model_key: str) -> ResolvedModel:
        return resolve_local(model_key, self.settings)

    def engine(self, model: ResolvedModel, *, device: str) -> mt.TranslationEngine:
        try:
            return mt.IndicTrans2Engine(model.path, model.ref, device=device)
        except Exception as error:
            from wele.asr.engines import is_oom

            if is_oom(error):
                raise GpuOutOfMemory(str(error)) from None
            raise ModelMissing(f"{model.model_id} could not be loaded: {type(error).__name__}: {error}"[:300]) from None


def backends_for(ctx: StageContext) -> TranslationBackends:
    return getattr(ctx.worker, "translation_backends", None) or DefaultTranslationBackends(ctx.settings)


# Items --------------------------------------------------------------------------------------------------------

@dataclass
class _Line:
    text: str
    language: str | None  # None: kept as is (English, or no letters)
    out: str | None = None
    ok: bool = True


@dataclass
class _Item:
    kind: str  # segment | ocr_frame
    item_id: str
    source_language: str
    lines: list[_Line]
    reused: dict[str, Any] | None = None

    def result(self) -> dict[str, Any]:
        if self.reused is not None:
            return dict(self.reused)
        if self.source_language == "en":
            return self._entry("\n".join(line.text for line in self.lines), "source_en")
        translated = [line for line in self.lines if line.language is not None]
        if not translated:  # e.g. an OCR frame tagged mixed whose lines are all Latin
            return self._entry("\n".join(line.text for line in self.lines), "source_en")
        if any(not line.ok for line in translated):
            return self._entry("", "failed")
        text = ("\n" if self.kind == "ocr_frame" else " ").join(
            (line.out if line.language is not None else line.text) or "" for line in self.lines)
        return self._entry(text.strip(), "translated")

    def _entry(self, text: str, status: str) -> dict[str, Any]:
        return {"item_kind": self.kind, "item_id": self.item_id, "source_language": self.source_language,
                "text_en": text, "status": status}


def segment_item(segment: dict[str, Any]) -> _Item:
    language = segment["language"]
    text = str(segment["text"])
    if language == "en":
        return _Item("segment", segment["segment_id"], "en", [_Line(text, None)])
    source = mt.dominant_indic(text) if language == "mixed" else language
    return _Item("segment", segment["segment_id"], language, [_Line(text, source)])


def ocr_item(frame: dict[str, Any]) -> _Item:
    language = frame["language"]
    lines = [line for line in str(frame["full_text"]).split("\n") if line.strip()]
    if language == "en":
        return _Item("ocr_frame", frame["frame_id"], "en", [_Line(line, None) for line in lines])
    out: list[_Line] = []
    for line in lines:
        lang = mt.line_language(line)
        out.append(_Line(line, lang if lang in mt.INDIC else None))
    return _Item("ocr_frame", frame["frame_id"], language, out)


# The stage -------------------------------------------------------------------------------------------------

def _inputs(ctx: StageContext) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    video_id = ctx.video_id or ""
    try:
        transcript = effective_transcript(ctx.artifacts, video_id)
        segments, ids = transcript.segments, transcript.input_ids
    except TranscriptMissing:
        segments, ids = [], []
    ocr_info = ctx.artifacts.current(video_id, "ocr")
    frames: list[dict[str, Any]] = []
    if ocr_info is not None:
        frames = [f for f in ctx.artifacts.read(ocr_info)["data"]["frames"] if f["full_text"].strip()]
        ids.append(ocr_info.artifact_id)
    return segments, frames, ids


def _model_ref(backends: TranslationBackends) -> tuple[ResolvedModel | None, str | None]:
    try:
        model = backends.resolve(mt.INDIC_EN_KEY)
    except ModelMissing:
        return None, None
    return model, model.ref


def pivot_params(input_ids: Sequence[str], model_ref: str | None) -> dict[str, Any]:
    return {"inputs": list(input_ids), "model": model_ref, "beam": mt.BEAM, "max_tokens": mt.MAX_TOKENS,
            "length_ratio": [mt.MIN_LENGTH_RATIO, mt.MAX_LENGTH_RATIO]}


def pivot_reuse(ctx: StageContext) -> str | None:
    _, _, ids = _inputs(ctx)
    _, ref = _model_ref(backends_for(ctx))
    found = ctx.artifacts.matching(ctx.video_id or "", "pivot", "", ref, pivot_params(ids, ref))
    return found.artifact_id if found else None


def _scope(ctx: StageContext) -> set[str] | None:
    params = json.loads(ctx.job.get("params") or "{}")
    ids = (params.get("scope") or {}).get("segment_ids")
    return {str(i) for i in ids} if isinstance(ids, list) else None


def _previous(ctx: StageContext, model_ref: str | None) -> dict[tuple[str, str], dict[str, Any]]:
    info = ctx.artifacts.latest(ctx.video_id or "", "pivot")
    if info is None or info.model_ref != model_ref:
        return {}
    try:
        items = ctx.artifacts.read(info)["data"]["items"]
    except (OSError, ValueError, KeyError):
        return {}
    return {(i["item_kind"], i["item_id"]): i for i in items}


def pivot_translation_stage(ctx: StageContext) -> None:
    video_id = ctx.video_id or ""
    backends = backends_for(ctx)
    segments, frames, input_ids = _inputs(ctx)
    items = [segment_item(s) for s in segments] + [ocr_item(f) for f in frames]
    model, ref = _model_ref(backends)

    scope = _scope(ctx)
    if scope is not None:  # a correction: everything outside the scope keeps its previous translation
        previous = _previous(ctx, ref)
        for item in items:
            old = previous.get((item.kind, item.item_id))
            if old is not None and not (item.kind == "segment" and item.item_id in scope) \
                    and old["source_language"] == item.source_language:
                item.reused = old

    pending = [(item, line) for item in items if item.reused is None for line in item.lines if line.language is not None]
    if pending and model is None:
        raise StageError("E_MODEL_LOAD", f"{mt.INDIC_EN_KEY} is not in the local model cache. Run `wele setup models`.",
                         retryable=False)
    if pending and model is not None:
        size = ctx.batch_size(mt.GPU_BATCH)
        by_language: dict[str, list[_Line]] = {}
        for _, line in pending:
            by_language.setdefault(str(line.language), []).append(line)
        batches = [[(lang, lines[i:i + size])] for lang, lines in sorted(by_language.items()) for i in range(0, len(lines), size)]

        def work(engine: mt.TranslationEngine, batch: tuple[str, list[_Line]]) -> None:
            lang, lines = batch
            results = mt.Translator(engine, batch_size=size).translate([line.text for line in lines], lang, "en")
            for line, result in zip(lines, results):
                line.out, line.ok = result.text, result.ok

        slot = GpuSlot(lambda: backends.engine(model, device=gpu_device()))
        run_gpu_batches(ctx, "translation (pivot)", slot, batches, work)

    entries = [item.result() for item in items]
    info = ctx.artifacts.write(video_id=video_id, artifact_type="pivot", data={"items": entries}, model_ref=ref,
                               params=pivot_params(input_ids, ref), inputs=input_ids)
    failed = [e for e in entries if e["status"] == "failed"]
    for entry in failed[:MAX_FAILED_EVENTS]:
        message = f"The English pivot of {entry['item_id']} failed; it is searchable in its own language only"
        ctx.emit("error", message, level="warning",
                 data={"code": "W_PIVOT_FAILED", "message": message, "stage": "pivot_translation", "retryable": False})
    ctx.progress(1, 1)
    log.info("pivot %s: %d items (%d translated now, %d reused, %d failed) -> %s", video_id, len(entries),
             len({id(i) for i, _ in pending}), sum(1 for i in items if i.reused is not None), len(failed), info.artifact_id)


def pivot_lookup(ctx_or_store: Any, video_id: str) -> dict[tuple[str, str], dict[str, Any]]:
    """``{(item_kind, item_id): item}`` of the current pivot artifact (empty when there is none)."""
    store = getattr(ctx_or_store, "artifacts", ctx_or_store)
    data = store.read_data(video_id, "pivot")
    return {(i["item_kind"], i["item_id"]): i for i in (data or {}).get("items", [])}


def video_row(ctx: StageContext) -> Any:
    with closing(connect(ctx.resolver.db_path)) as conn:
        return conn.execute("SELECT * FROM videos WHERE video_id = ?", (ctx.video_id,)).fetchone()
