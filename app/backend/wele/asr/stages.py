"""The ``vad_lid`` and ``asr`` stages (WF-03 sections 2 to 5, WF-01 section 3).

``vad_lid``
    Silero VAD on the CPU gives speech regions and chunks of at most 15 s. Whisper large-v3 (float16) gives
    each chunk's language probabilities under the GPU lease, one lease per ~5 minutes of audio. The language
    rules of :mod:`wele.asr.lid` pick each chunk's language. Writes the ``vad_lid`` artifact and fills
    ``videos.primary_language`` and ``language_shares``. Whisper stays loaded for ``asr`` (handed over).

``asr``
    1. Whisper transcribes the ``en`` chunks (beam 5, language forced, no conditioning on previous text,
       word timestamps on, its own VAD off), then it is unloaded.
    2. IndicConformer transcribes the ``hi``/``ta``/``ml``/``mixed`` chunks, 16 per batch (RNNT; CTC when the
       stage is retried after a lease timeout).
    3. The guards of :mod:`wele.asr.guards` turn the output into the ``asr_segments`` artifact.

Both stages are skipped when the video has no audio. Every GPU use is inside ``ctx.gpu_lease``; between
batches, a model is unloaded when someone else is waiting for the GPU.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from wele.asr import lid
from wele.asr.chunking import FRAME_S, SAMPLE_RATE, ChunkParams, Span, VadParams, chunk_id, make_chunks, speech_regions
from wele.asr.engines import (
    INDIC_KEY,
    LID_KEY,
    WHISPER_KEY,
    AsrBackends,
    DefaultBackends,
    GpuOutOfMemory,
    ModelMissing,
    ResolvedModel,
    batched_by_duration,
    gpu_device,
    is_oom,
    vad_model_ref,
)
from wele.asr.guards import GuardParams, RawSegment, apply_guards
from wele.storage.db import connect
from wele.worker.gpu_lease import LeaseError
from wele.worker.stages import (
    JobLeaseLost,
    StageContext,
    StageError,
    StageRegistry,
    StopRequested,
    cap_torch_gpu_memory,
    release_gpu_cache,
)

log = logging.getLogger("wele.asr")

BATCH_AUDIO_S = 300.0  # about 5 minutes of audio per GPU lease (WF-03 section 4)
INDIC_BATCH = 16
VAD_BLOCK_S = 30.0
WHISPER_BEAM = 5
HANDOFF_TTL_S = 120.0
MAX_MISMATCH_EVENTS = 20


# Audio ----------------------------------------------------------------------------------------------------

class AudioFile:
    """The 16 kHz mono WAV from ``audio_extract``, read a piece at a time."""

    def __init__(self, path: Path) -> None:
        import soundfile

        self._sf = soundfile
        self.path = path
        info = soundfile.info(str(path))
        if info.samplerate != SAMPLE_RATE or info.channels != 1:
            raise StageError("E_INTERNAL", f"The speech audio must be 16 kHz mono, not {info.samplerate} Hz x{info.channels}",
                             retryable=False)
        self.frames = int(info.frames)

    @property
    def duration(self) -> float:
        return self.frames / SAMPLE_RATE

    def read(self, start_s: float, end_s: float) -> np.ndarray:
        start = max(0, int(round(start_s * SAMPLE_RATE)))
        stop = min(self.frames, int(round(end_s * SAMPLE_RATE)))
        if stop <= start:
            return np.zeros(0, dtype=np.float32)
        data, _ = self._sf.read(str(self.path), start=start, stop=stop, dtype="float32", always_2d=False)
        return np.ascontiguousarray(data, dtype=np.float32)

    def blocks(self, seconds: float) -> Iterator[tuple[float, np.ndarray]]:
        step = int(seconds * SAMPLE_RATE)
        step -= step % 512  # whole VAD windows, so the model state carries over cleanly
        for start in range(0, self.frames, step):
            yield start / SAMPLE_RATE, self.read(start / SAMPLE_RATE, (start + step) / SAMPLE_RATE)


# Helpers --------------------------------------------------------------------------------------------------

def _video(ctx: StageContext) -> Any:
    with closing(connect(ctx.resolver.db_path)) as conn:
        row = conn.execute("SELECT * FROM videos WHERE video_id = ?", (ctx.video_id,)).fetchone()
    if row is None:
        raise StageError("E_INTERNAL", "The video of this job no longer exists", retryable=False)
    return row


def backends_for(ctx: StageContext) -> AsrBackends:
    return getattr(ctx.worker, "asr_backends", None) or DefaultBackends(ctx.settings)


def _audio(ctx: StageContext, video: Any) -> AudioFile:
    try:
        path = ctx.resolver.physical(video["audio_path"])
    except Exception:
        path = None
    if path is None or not path.is_file():
        path = _restore_audio(ctx, video)
    return AudioFile(path)


def _restore_audio(ctx: StageContext, video: Any) -> Path:
    """The speech audio was deleted to free space (I12 reclaim): extract it again from the original, in seconds."""
    from wele.storage.originals import ArchiveUnavailableError, original_file
    from wele.system import find_executable
    from wele.video import media

    if not video["audio_path"] or not video["has_audio"]:
        raise StageError("E_INTERNAL", "The speech audio is missing: audio_extract has not run", retryable=False)
    ffmpeg = find_executable("ffmpeg", ctx.settings.ffmpeg_path)
    if ffmpeg is None:
        raise StageError("E_INTERNAL", "ffmpeg was not found. Run `wele doctor` for the fix.", retryable=False)
    try:
        source = original_file(ctx.resolver, video)
    except ArchiveUnavailableError as error:
        raise StageError("E_ARCHIVE_UNAVAILABLE", str(error), retryable=False) from None
    target = ctx.resolver.physical(video["audio_path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = ctx.tmp_path(".wav")
    try:
        media.extract_audio(ffmpeg, source, tmp, float(video["duration_s"]))
    except media.MediaError as error:
        raise StageError(error.code, error.message, retryable=False) from None
    tmp.replace(target)
    return target


def _resolve(backends: AsrBackends, key: str) -> ResolvedModel:
    try:
        return backends.resolve(key)
    except ModelMissing as error:
        raise StageError("E_MODEL_LOAD", f"{error}", retryable=False) from None


def _stop_point(ctx: StageContext) -> None:
    """A batch boundary: a cancel or lost job lease raises; a worker shutdown re-queues the job."""
    ctx.check_job_lease()
    if ctx.should_stop():
        raise StopRequested()


def _someone_waiting(ctx: StageContext) -> bool:
    try:
        return int(ctx.worker.gpu.state().waiting) > 0
    except Exception:
        return False


class GpuSlot:
    """One model on the GPU, loaded lazily under the lease and unloaded on request."""

    def __init__(self, loader: Callable[[], Any], engine: Any = None) -> None:
        self._loader = loader
        self.engine = engine

    def get(self) -> Any:
        if self.engine is None:
            self.engine = self._loader()
            cap_torch_gpu_memory()  # once a model is on the GPU (see TORCH_VRAM_FRACTION)
        return self.engine

    def unload(self) -> None:
        engine, self.engine = self.engine, None
        if engine is not None:
            try:
                engine.close()
            except Exception:
                log.exception("Unloading a model failed")


def run_gpu_batches(ctx: StageContext, purpose: str, slot: GpuSlot, batches: Sequence[Sequence[Any]],
                    work: Callable[[Any, Any], None], *, done_before: int = 0, total: int | None = None,
                    keep_loaded: bool = False) -> None:
    """Run ``work(engine, item)`` for every item, one GPU lease per batch. Out of memory -> ``E_GPU_OOM``
    (retried at half the batch size); a model that cannot load -> ``E_MODEL_LOAD``. The model is unloaded
    at the end unless ``keep_loaded``, and between batches when another request is waiting for the GPU."""
    total = total if total is not None else done_before + sum(len(b) for b in batches)
    done = done_before
    finished = False
    oom: str | None = None
    try:
        for batch in batches:
            _stop_point(ctx)
            with ctx.gpu_lease(purpose) as held:
                held.check()
                engine = slot.get()
                for item in batch:
                    work(engine, item)
                    done += 1
                if _someone_waiting(ctx):  # free VRAM before handing the GPU over (WF-06 section 4)
                    slot.unload()
            ctx.progress(done, total)
        finished = True
    except GpuOutOfMemory as error:
        oom = str(error)
    except ModelMissing as error:
        raise StageError("E_MODEL_LOAD", str(error), retryable=False) from None
    except (StageError, StopRequested, JobLeaseLost, LeaseError):
        raise
    except Exception as error:
        if not is_oom(error):
            raise
        oom = str(error)
    finally:
        if not (finished and keep_loaded):
            slot.unload()
    if oom is not None:
        # Raised outside the except block: an exception raised inside it would keep the out-of-memory error as its
        # context, and with it the frames that hold the batch's tensors, so the cache below could not be freed.
        release_gpu_cache()
        raise StageError("E_GPU_OOM", f"Out of VRAM during {purpose}: {oom}"[:300], retryable=True)


# Whisper hand-over from vad_lid to asr ------------------------------------------------------------------

@dataclass
class _Handoff:
    job_id: str
    model_ref: str
    engine: Any
    timer: threading.Timer


_handoff: _Handoff | None = None
_handoff_lock = threading.Lock()


def files_key(model: ResolvedModel) -> str:
    """lid.whisper-large-v3 and asr.whisper-large-v3 share files: the hand-over matches on the files, not the key."""
    return f"{model.model_id}@{model.revision}"


def handoff_put(job_id: str, model_ref: str, engine: Any, ttl_s: float = HANDOFF_TTL_S) -> None:
    """Keep Whisper loaded for this job's ``asr`` stage. Unloaded after ``ttl_s`` if nobody takes it."""
    global _handoff
    handoff_drop()
    timer = threading.Timer(ttl_s, handoff_drop)
    timer.daemon = True
    with _handoff_lock:
        _handoff = _Handoff(job_id, model_ref, engine, timer)
    timer.start()


def handoff_take(job_id: str, model_ref: str) -> Any | None:
    """The handed-over Whisper if it belongs to this job; any other hand-over is unloaded."""
    global _handoff
    with _handoff_lock:
        held, _handoff = _handoff, None
    if held is None:
        return None
    held.timer.cancel()
    if held.job_id == job_id and held.model_ref == model_ref:
        return held.engine
    _close(held.engine)
    return None


def handoff_drop() -> None:
    global _handoff
    with _handoff_lock:
        held, _handoff = _handoff, None
    if held is not None:
        held.timer.cancel()
        _close(held.engine)


def handoff_active() -> bool:
    return _handoff is not None


def _close(engine: Any) -> None:
    try:
        engine.close()
    except Exception:
        log.exception("Unloading Whisper failed")


# vad_lid --------------------------------------------------------------------------------------------------

def vad_lid_params(ctx: StageContext) -> dict[str, Any]:
    return {
        "vad": VadParams.from_settings(ctx.settings).__dict__, "vad_model": vad_model_ref(),
        "chunks": ChunkParams.from_settings(ctx.settings).__dict__, "lid": {
            **{k: v for k, v in lid.LidParams.from_settings(ctx.settings).__dict__.items() if k != "smoothing"},
            "smoothing": list(lid.LidParams.from_settings(ctx.settings).smoothing)},
        "languages": list(lid.LANGUAGES),
    }


def vad_lid_reuse(ctx: StageContext) -> str | bool | None:
    video = _video(ctx)
    if not video["has_audio"]:
        return True
    model = _resolve(backends_for(ctx), LID_KEY)
    found = ctx.artifacts.matching(ctx.video_id or "", "vad_lid", "", model.ref, vad_lid_params(ctx))
    return found.artifact_id if found and video["primary_language"] else None


def detect_speech(ctx: StageContext, audio: AudioFile, backends: AsrBackends) -> tuple[list[Span], list[Span], list[float]]:
    """Speech regions, chunks and the per-frame probabilities (CPU)."""
    vad = backends.vad()
    vad.reset()
    probs: list[float] = []
    blocks = max(1, int(np.ceil(audio.duration / VAD_BLOCK_S)))
    for i, (_, block) in enumerate(audio.blocks(VAD_BLOCK_S)):
        if i % 20 == 0:
            _stop_point(ctx)
        probs.extend(vad.frame_probs(block))
        ctx.progress(i + 1, blocks * 2)  # VAD is the first half of the stage's progress
    regions = speech_regions(probs, VadParams.from_settings(ctx.settings), total_s=audio.duration)
    chunks = make_chunks(regions, ChunkParams.from_settings(ctx.settings), probs, frame_s=FRAME_S)
    return regions, chunks, probs


def vad_lid_stage(ctx: StageContext) -> None:
    handoff_drop()  # a hand-over from an earlier job that never reached asr
    video = _video(ctx)
    if not video["has_audio"]:
        ctx.progress(1, 1)
        return
    backends = backends_for(ctx)
    model = _resolve(backends, LID_KEY)
    audio = _audio(ctx, video)
    regions, chunks, _ = detect_speech(ctx, audio, backends)

    raw_probs: list[dict[str, float]] = [{} for _ in chunks]
    indexed = list(enumerate(chunks))
    batches = batched_by_duration(indexed, BATCH_AUDIO_S, lambda item: item[1].duration)

    def detect(engine: Any, item: tuple[int, Span]) -> None:
        index, span = item
        raw_probs[index] = lid.renormalize(engine.detect(audio.read(span.start, span.end)))

    slot = GpuSlot(lambda: backends.whisper(model, device=gpu_device(), compute_type="float16"))
    run_gpu_batches(ctx, "language detection", slot, batches, detect, done_before=len(chunks), total=len(chunks) * 2 or 1,
                    keep_loaded=True)
    decision = lid.decide(raw_probs, [(c.start, c.end) for c in chunks], lid.LidParams.from_settings(ctx.settings))
    data = {
        "speech_regions": [{"start": r.start, "end": r.end} for r in regions],
        "chunks": [
            {"chunk_id": chunk_id(i), "start": c.start, "end": c.end, "language": decision.languages[i],
             "language_probs": {k: round(v, 6) for k, v in raw_probs[i].items()}}
            for i, c in enumerate(chunks)
        ],
        "language_shares": decision.shares,
    }
    probe = ctx.artifacts.current(video["video_id"], "probe")
    try:
        ctx.artifacts.write(video_id=video["video_id"], artifact_type="vad_lid", data=data, model_ref=model.ref,
                            params=vad_lid_params(ctx), inputs=[probe.artifact_id] if probe else [])
        ctx.update_video(primary_language=decision.primary,
                         language_shares=json.dumps(decision.shares) if decision.primary else None)
    except BaseException:
        slot.unload()
        raise
    if slot.engine is not None and any(lang == "en" for lang in decision.languages) and not _someone_waiting(ctx):
        handoff_put(ctx.job_id, files_key(model), slot.engine)  # asr transcribes the en chunks with no reload
        slot.engine = None
    else:
        slot.unload()
    ctx.progress(1, 1)
    log.info("vad_lid %s: %d regions, %d chunks, primary %s, shares %s", video["video_id"], len(regions), len(chunks),
             decision.primary, decision.shares)


# asr ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    start: float
    end: float
    language: str
    probs: dict[str, float]

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def engine_language(self) -> str:
        """The language passed to the engine: a ``mixed`` chunk uses its dominant Indian language."""
        return lid.top_indic(self.probs) if self.language == "mixed" else self.language


def _chunks(ctx: StageContext) -> tuple[list[Chunk], Any]:
    info = ctx.artifacts.current(ctx.video_id or "", "vad_lid")
    if info is None:
        raise StageError("E_INTERNAL", "There is no language-detection result: vad_lid has not run", retryable=False)
    data = ctx.artifacts.read(info)["data"]
    return [Chunk(c["chunk_id"], c["start"], c["end"], c["language"], c["language_probs"]) for c in data["chunks"]], info


def asr_decoder(ctx: StageContext) -> str:
    """RNNT, or CTC when this stage is retried after a lease timeout (WF-03 section 4)."""
    with closing(connect(ctx.resolver.db_path)) as conn:
        row = conn.execute(
            "SELECT error_code FROM job_stages WHERE job_id = ? AND stage = 'asr' AND attempt < ? AND status = 'failed'"
            " ORDER BY attempt DESC, rowid DESC LIMIT 1", (ctx.job_id, ctx.attempt)).fetchone()
    return "ctc" if row is not None and row["error_code"] == "E_LEASE_TIMEOUT" else "rnnt"


def asr_params(ctx: StageContext, vad_lid_id: str, refs: dict[str, str], decoder: str) -> dict[str, Any]:
    return {"vad_lid": vad_lid_id, "models": refs, "decoder": decoder, "whisper_beam": WHISPER_BEAM,
            "guards": GuardParams.from_settings(ctx.settings).__dict__}


def _needed(chunks: Sequence[Chunk]) -> tuple[bool, bool]:
    return any(c.language == "en" for c in chunks), any(c.language != "en" for c in chunks)


def _refs(backends: AsrBackends, chunks: Sequence[Chunk]) -> tuple[dict[str, str], ResolvedModel | None, ResolvedModel | None]:
    need_whisper, need_indic = _needed(chunks)
    whisper = _resolve(backends, WHISPER_KEY) if need_whisper else None
    indic = _resolve(backends, INDIC_KEY) if need_indic else None
    refs = {k: m.ref for k, m in ((WHISPER_KEY, whisper), (INDIC_KEY, indic)) if m is not None}
    return refs, whisper, indic


def _main_ref(refs: dict[str, str]) -> str | None:
    return refs.get(INDIC_KEY) or refs.get(WHISPER_KEY)


def asr_reuse(ctx: StageContext) -> str | bool | None:
    video = _video(ctx)
    if not video["has_audio"]:
        handoff_drop()
        return True
    chunks, info = _chunks(ctx)
    refs, _, _ = _refs(backends_for(ctx), chunks)
    for decoder in ("rnnt", "ctc"):
        found = ctx.artifacts.matching(video["video_id"], "asr_segments", "", _main_ref(refs), asr_params(ctx, info.artifact_id, refs, decoder))
        if found:
            handoff_drop()  # the stage will not run: Whisper must not stay loaded
            return found.artifact_id
    return None


def asr_stage(ctx: StageContext) -> None:
    video = _video(ctx)
    if not video["has_audio"]:
        handoff_drop()
        ctx.progress(1, 1)
        return
    backends = backends_for(ctx)
    chunks, vad_info = _chunks(ctx)
    try:
        refs, whisper_model, indic_model = _refs(backends, chunks)
    except StageError:
        handoff_drop()
        raise
    decoder = asr_decoder(ctx)
    audio = _audio(ctx, video)
    english = [c for c in chunks if c.language == "en"]
    indic = [c for c in chunks if c.language != "en"]
    total = len(chunks) or 1
    raw: list[RawSegment] = []

    # 1. Whisper for en, still loaded from language detection when possible; then unloaded.
    handed = handoff_take(ctx.job_id, files_key(whisper_model)) if whisper_model is not None else None
    if handed is None:
        handoff_drop()
    if english and whisper_model is not None:
        scale = ctx.batch_size(INDIC_BATCH) / INDIC_BATCH  # an OOM retry halves the audio per batch too
        batches = batched_by_duration(english, BATCH_AUDIO_S * scale, lambda c: c.duration)

        def transcribe_en(engine: Any, chunk: Chunk) -> None:
            for seg in engine.transcribe(audio.read(chunk.start, chunk.end), language="en", beam_size=WHISPER_BEAM, word_timestamps=True):
                raw.append(_offset(seg, chunk))

        slot = GpuSlot(lambda: backends.whisper(whisper_model, device=gpu_device(), compute_type="float16"), handed)
        run_gpu_batches(ctx, "speech recognition (en)", slot, batches, transcribe_en, total=total)
    elif handed is not None:
        _close(handed)

    # 2. IndicConformer for hi, ta, ml and mixed.
    if indic and indic_model is not None:
        size = ctx.batch_size(INDIC_BATCH)
        batches = [indic[i:i + size] for i in range(0, len(indic), size)]

        def transcribe_indic(engine: Any, chunk: Chunk) -> None:
            text = engine.transcribe(audio.read(chunk.start, chunk.end), language=chunk.engine_language, decoder=decoder)
            raw.append(RawSegment(chunk.start, chunk.end, text, chunk.language, "indicconformer", chunk_id=chunk.chunk_id))

        slot = GpuSlot(lambda: backends.indic(indic_model, device=gpu_device()))
        run_gpu_batches(ctx, "speech recognition (indic)", slot, batches, transcribe_indic, done_before=len(english), total=total)

    # 3. Guards and the artifact.
    segments, report = apply_guards(raw, GuardParams.from_settings(ctx.settings))
    ctx.artifacts.write(video_id=video["video_id"], artifact_type="asr_segments", data={"segments": segments},
                        model_ref=_main_ref(refs), params=asr_params(ctx, vad_info.artifact_id, refs, decoder),
                        inputs=[vad_info.artifact_id])
    ctx.update_video(segment_count=len(segments))
    for mismatch in report.script_mismatches[:MAX_MISMATCH_EVENTS]:
        message = (f"Segment {mismatch['segment_id']} at {mismatch['start']:.1f} s is not in the script of "
                   f"{mismatch['language']}; its confidence was set to {GuardParams.from_settings(ctx.settings).mismatch_confidence}")
        ctx.emit("error", message, level="warning", data={"code": "W_SCRIPT_MISMATCH", "message": message, "stage": "asr", "retryable": False})
    ctx.progress(total, total)
    log.info("asr %s: %d segments (%d en chunks, %d indic chunks, decoder %s); dropped %d repetitive, %d no-speech; %d script mismatches",
             video["video_id"], len(segments), len(english), len(indic), decoder, report.dropped_repetition,
             report.dropped_no_speech, len(report.script_mismatches))


def _offset(seg: RawSegment, chunk: Chunk) -> RawSegment:
    """Whisper times are relative to the chunk: add its start, and keep them inside the chunk."""
    def at(t: float) -> float:
        return round(min(chunk.end, chunk.start + max(0.0, t)), 3)

    words = [{"w": w["w"], "start": at(w["start"]), "end": at(w["end"])} for w in seg.words] if seg.words is not None else None
    return RawSegment(at(seg.start), at(seg.end), seg.text, "en", "whisper", avg_logprob=seg.avg_logprob,
                      no_speech_prob=seg.no_speech_prob, words=words, chunk_id=chunk.chunk_id)


# Registration ---------------------------------------------------------------------------------------------

def register_speech(registry: StageRegistry) -> None:
    registry.register("vad_lid", vad_lid_stage, gpu=True, reuse=vad_lid_reuse)
    registry.register("asr", asr_stage, gpu=True, reuse=asr_reuse)
