"""The visual stages: ``frame_candidates`` (with the I9 check), ``frame_gating`` (I1), ``ocr`` and
``visual_description`` (WF-02, WF-01 sections 2 and 4).

``frame_candidates`` and ``frame_gating`` run on the CPU. ``ocr`` (Surya) and ``visual_description`` (Ollama)
use the GPU, one GPU lease per batch through :func:`wele.asr.stages.run_gpu_batches`.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Protocol

from wele.asr.stages import GpuSlot, run_gpu_batches
from wele.registry import effective_model_id, get_spec, model_ref
from wele.storage import app_settings
from wele.storage.db import connect, transaction
from wele.video import media
from wele.vision import candidates as cand
from wele.vision import describe as vlm
from wele.vision import neardup
from wele.vision import ocr as ocr_rules
from wele.vision.gating import GateParams, KeptFrame, gate
from wele.worker.builtin import _tool
from wele.worker.stages import AwaitingInput, JobLeaseLost, StageContext, StageError, StageRegistry, StopRequested

log = logging.getLogger("wele.vision")

OCR_BATCH = 8
DESCRIBE_FRAMES_PER_LEASE = 8
THUMB_WIDTH = 320
FRAME_PNG = "local-storage/frames/{video_id}/kf_{seq:05d}_{ms:09d}.png"
FRAME_THUMB = "local-storage/frames/{video_id}/thumbs/kf_{seq:05d}.webp"


# Helpers --------------------------------------------------------------------------------------------------

def _video(ctx: StageContext) -> Any:
    with closing(connect(ctx.resolver.db_path)) as conn:
        row = conn.execute("SELECT * FROM videos WHERE video_id = ?", (ctx.video_id,)).fetchone()
    if row is None:
        raise StageError("E_INTERNAL", "The video of this job no longer exists", retryable=False)
    return row


def _stop_point(ctx: StageContext) -> None:
    ctx.check_job_lease()
    if ctx.should_stop():
        raise StopRequested()


def _interrupted(ctx: StageContext) -> bool:
    if ctx.should_stop():
        return True
    try:
        ctx.check_job_lease()
    except JobLeaseLost:
        return True
    return False


def _source(ctx: StageContext, video: Any) -> Path:
    source = ctx.resolver.physical(video["original_path"])
    if not source.is_file():
        raise StageError("E_INTERNAL", "The original file is missing", retryable=False)
    return source


def _duration(video: Any) -> float:
    if not video["duration_s"]:
        raise StageError("E_INTERNAL", "The duration is not known: probe has not run", retryable=False)
    return float(video["duration_s"])


# frame_candidates -----------------------------------------------------------------------------------------

def candidate_params(ctx: StageContext, video: Any) -> dict[str, Any]:
    width, height = cand.analysis_size(video["width"], video["height"])
    return {"fps": cand.ANALYSIS_FPS, "width": width, "height": height, "interval_s": ctx.settings.frame_interval_s,
            "scene_detector": cand.SCENE_DETECTOR, "source": video["sha256"]}


def build_candidates(ctx: StageContext, video: Any, progress_share: float = 1.0) -> cand.CandidateSet:
    """Decode the analysis stream and store the candidates in tmp/. Returns them with the fingerprint."""
    params = candidate_params(ctx, video)
    duration = _duration(video)
    expected = max(1, int(duration * cand.ANALYSIS_FPS))
    store = cand.CandidateStore(ctx.resolver.tmp_dir, video["video_id"])
    frames = cand.decode_frames(_tool(ctx, "ffmpeg"), _source(ctx, video), (params["width"], params["height"]),
                                should_stop=lambda: _interrupted(ctx))
    try:
        result = cand.extract(frames, duration_s=duration, interval_s=ctx.settings.frame_interval_s, write_image=store.writer(),
                              on_progress=lambda n: ctx.progress(int(min(n, expected) * progress_share), expected))
        if result.frames_decoded == 0:
            raise StageError("E_UNSUPPORTED_CODEC", "No video frames could be decoded", retryable=False)
        store.commit(result, params)
    except cand.Interrupted:
        store.discard()
        _stop_point(ctx)
        raise StopRequested() from None
    except cand.DecodeError as error:
        store.discard()
        raise StageError("E_UNSUPPORTED_CODEC", str(error), retryable=False) from None
    except BaseException:
        store.discard()
        raise
    return result


def frame_candidates_stage(ctx: StageContext) -> None:
    video = _video(ctx)
    result = build_candidates(ctx, video)
    duration = _duration(video)
    with closing(connect(ctx.resolver.db_path)) as conn, transaction(conn):
        neardup.store_fingerprint(conn, video["video_id"], result.fingerprint, duration)
    log.info("frame_candidates %s: %d analysis frames, %d candidates (%d scene cuts), fingerprint of %d hashes",
             video["video_id"], result.frames_decoded, len(result.candidates),
             sum(1 for c in result.candidates if c.origin == "scene"), len(result.fingerprint))
    ctx.progress(1, 1)
    near_duplicate_check(ctx, video, result.fingerprint, duration)


def near_duplicate_check(ctx: StageContext, video: Any, hashes: list[int], duration: float) -> None:
    """I9: on a strong match the job pauses in ``awaiting_input`` before any GPU work."""
    params = json.loads(ctx.job.get("params") or "{}")
    if ctx.job["job_type"] != "ingest" or params.get("near_duplicate_decision") == "keep_both":
        return
    with closing(connect(ctx.resolver.db_path)) as conn:
        threshold = float(app_settings.get_value(conn, "near_duplicate_threshold"))
        match = neardup.find_match(conn, video["video_id"], hashes, duration, threshold=threshold,
                                   min_coverage=ctx.settings.neardup_min_coverage)
    if match is None:
        return
    near = {"matched_video_id": match.video_id, "matched_title": match.title, "similarity": round(match.similarity, 4)}
    message = f"Looks like a copy of \"{match.title}\" (similarity {match.similarity:.2f})"
    raise AwaitingInput("frame_gating", {"near_duplicate": near}, [
        ("near_duplicate_detected", message, {**near, "coverage": match.coverage, "offset_s": match.offset_s}),
        ("awaiting_input", "Keep both videos, or skip the new one?", {"reason": "near_duplicate", **near}),
    ], message)


# frame_gating ---------------------------------------------------------------------------------------------

def gating_params(ctx: StageContext, video: Any) -> dict[str, Any]:
    return {"gate": GateParams.from_settings(ctx.settings).as_dict(), "candidates": candidate_params(ctx, video)}


def frames_reuse(ctx: StageContext) -> str | None:
    video = _video(ctx)
    found = ctx.artifacts.matching(video["video_id"], "frames", "", None, gating_params(ctx, video))
    if found is None:
        return None
    frames = ctx.artifacts.read(found)["data"]["frames"]
    for frame in frames:
        for ref in (frame["image_ref"], frame["thumb_ref"]):
            if not ctx.resolver.physical(ref).is_file():
                return None
    cand.CandidateStore.remove(ctx.resolver.tmp_dir, video["video_id"])
    return found.artifact_id


def _write_frame_files(ctx: StageContext, video: Any, kept: list[KeptFrame], folder: Path) -> list[dict[str, Any]]:
    from PIL import Image

    ffmpeg = _tool(ctx, "ffmpeg")
    source = _source(ctx, video)
    (folder / "thumbs").mkdir(parents=True, exist_ok=True)
    video_id = video["video_id"]
    items: list[dict[str, Any]] = []
    for seq, frame in enumerate(kept, 1):
        if seq % 10 == 0:
            _stop_point(ctx)
        capture = frame.rep.t
        image_ref = FRAME_PNG.format(video_id=video_id, seq=seq, ms=int(round(capture * 1000)))
        thumb_ref = FRAME_THUMB.format(video_id=video_id, seq=seq)
        png = folder / Path(image_ref).name
        try:
            media._ffmpeg(ffmpeg, ["-ss", f"{capture:.3f}", "-i", str(source), "-map", "0:v:0", "-frames:v", "1",
                                   "-c:v", "png", "-f", "image2"], png, what="keyframe extraction")
        except media.MediaError as error:
            raise StageError(error.code, error.message, retryable=False) from None
        if not png.is_file():
            raise StageError("E_INTERNAL", f"No keyframe could be extracted at {capture:.1f} s", retryable=False)
        with Image.open(png) as image:
            thumb = image.convert("RGB")
            height = max(1, int(round(thumb.height * THUMB_WIDTH / thumb.width)))
            thumb = thumb.resize((THUMB_WIDTH, height), Image.Resampling.LANCZOS)
            thumb.save(folder / "thumbs" / Path(thumb_ref).name, format="WEBP", quality=80)
        items.append({
            "frame_id": f"kf_{seq:05d}", "capture_ts": capture, "span_start": frame.span_start, "span_end": frame.span_end,
            "image_ref": image_ref, "thumb_ref": thumb_ref, "phash": cand.phash_hex(frame.rep.phash),
            "ssim_to_previous": frame.ssim_to_previous, "origin": frame.rep.origin,
        })
        ctx.progress(len(kept) + seq, len(kept) * 2)
    return items


def _swap_in(ctx: StageContext, building: Path, video_id: str) -> None:
    """Replace ``frames/<video_id>/`` with the new set (re-runs build in tmp/ first)."""
    final = ctx.resolver.physical(f"local-storage/frames/{video_id}")
    final.parent.mkdir(parents=True, exist_ok=True)
    old = ctx.resolver.tmp_dir / f"frames_old_{video_id}_{int(time.time() * 1000)}"
    for attempt in range(5):
        try:
            if final.exists():
                os.replace(final, old)
            os.replace(building, final)
            break
        except OSError:
            if attempt == 4:
                raise
            time.sleep(0.3)  # Windows: a frame being served can hold the folder for a moment
    shutil.rmtree(old, ignore_errors=True)


def frame_gating_stage(ctx: StageContext) -> None:
    video = _video(ctx)
    video_id = video["video_id"]
    duration = _duration(video)
    params = candidate_params(ctx, video)
    candidates = cand.CandidateStore.load(ctx.resolver.tmp_dir, video_id, params)
    if candidates is None:  # tmp/ was emptied (worker restart) or the parameters changed
        log.info("frame_gating %s: rebuilding the candidate frames", video_id)
        build_candidates(ctx, video, progress_share=0.0)
        candidates = cand.CandidateStore.load(ctx.resolver.tmp_dir, video_id, params)
        if candidates is None:
            raise StageError("E_INTERNAL", "The candidate frames could not be rebuilt", retryable=True)
    gate_params = GateParams.from_settings(ctx.settings)

    def progress(done: int, total: int) -> None:
        ctx.progress(done, total * 2)
        if done % 200 == 0:
            _stop_point(ctx)

    kept = gate(candidates, duration, gate_params, on_progress=progress)
    building = ctx.tmp_path("")
    building.mkdir(parents=True, exist_ok=True)
    items = _write_frame_files(ctx, video, kept, building)
    _swap_in(ctx, building, video_id)
    probe = ctx.artifacts.current(video_id, "probe")
    ctx.artifacts.write(video_id=video_id, artifact_type="frames",
                        data={"gating": {"interval_s": gate_params.interval_s, "scene_detector": cand.SCENE_DETECTOR,
                                         **{k: v for k, v in gate_params.as_dict().items() if k != "interval_s"},
                                         "analysis_fps": cand.ANALYSIS_FPS, "analysis_width": cand.ANALYSIS_WIDTH,
                                         "candidates": len(candidates), "budget": max(1, int(gate_params.max_frames_per_hour * duration / 3600))},
                              "frames": items},
                        params=gating_params(ctx, video), inputs=[probe.artifact_id] if probe else [])
    ctx.update_video(frame_count=len(items))
    cand.CandidateStore.remove(ctx.resolver.tmp_dir, video_id)  # never keep candidate images after gating
    ctx.progress(1, 1)
    log.info("frame_gating %s: %d candidates -> %d kept frames", video_id, len(candidates), len(items))


# Backends (fakes in tests: worker.vision_backends) --------------------------------------------------------

class VisionBackends(Protocol):
    def surya_ref(self) -> str: ...
    def surya(self, device: str) -> ocr_rules.OcrEngine: ...
    def tesseract(self) -> ocr_rules.Tesseract | None: ...
    def vlm(self) -> vlm.VlmClient: ...


class DefaultVisionBackends:
    def __init__(self, ctx: StageContext) -> None:
        self.settings, self.worker = ctx.settings, ctx.worker

    def surya_ref(self) -> str:
        if not ocr_rules.surya_complete():
            raise StageError("E_MODEL_LOAD", "The Surya OCR models are not downloaded. Run `wele setup models`.", retryable=False)
        return model_ref(ocr_rules.SURYA_KEY, ocr_rules.surya_revision())

    def surya(self, device: str) -> ocr_rules.OcrEngine:
        try:
            return ocr_rules.SuryaOcr(device)
        except ocr_rules.SuryaMissing as error:
            raise StageError("E_MODEL_LOAD", str(error), retryable=False) from None

    def tesseract(self) -> ocr_rules.Tesseract | None:
        path = self.settings.tesseract_path
        try:
            return ocr_rules.PyTesseract(path if path is not None and Path(path).is_file() else None)
        except Exception:
            log.exception("Tesseract is not available")
            return None

    def vlm(self) -> vlm.VlmClient:
        import httpx

        guard = getattr(self.worker, "guard", None)
        http = guard.http_client("ollama", timeout=vlm.REQUEST_TIMEOUT_S) if guard is not None else httpx.Client(trust_env=False)
        return vlm.OllamaClient(http, self.settings.ollama_url)


def backends_for(ctx: StageContext) -> VisionBackends:
    return getattr(ctx.worker, "vision_backends", None) or DefaultVisionBackends(ctx)


def _frames(ctx: StageContext) -> tuple[list[dict[str, Any]], Any]:
    info = ctx.artifacts.current(ctx.video_id or "", "frames")
    if info is None:
        raise StageError("E_INTERNAL", "There are no kept frames: frame_gating has not run", retryable=False)
    return ctx.artifacts.read(info)["data"]["frames"], info


# ocr ------------------------------------------------------------------------------------------------------

def ocr_params(ctx: StageContext, frames_id: str) -> dict[str, Any]:
    return {"frames": frames_id, "rules": ocr_rules.OcrParams.from_settings(ctx.settings).__dict__,
            "crosscheck_langs": ocr_rules.TESSERACT_LANGS}


def ocr_reuse(ctx: StageContext) -> str | None:
    _, info = _frames(ctx)
    ref = backends_for(ctx).surya_ref()
    found = ctx.artifacts.matching(ctx.video_id or "", "ocr", "", ref, ocr_params(ctx, info.artifact_id))
    return found.artifact_id if found else None


def _load_rgb(ctx: StageContext, frame: dict[str, Any]) -> Any:
    from PIL import Image

    with Image.open(ctx.resolver.physical(frame["image_ref"])) as image:
        return image.convert("RGB")


def ocr_stage(ctx: StageContext) -> None:
    from wele.asr.engines import gpu_device

    frames, info = _frames(ctx)
    backends = backends_for(ctx)
    ref = backends.surya_ref()
    rules = ocr_rules.OcrParams.from_settings(ctx.settings)
    size = ctx.batch_size(OCR_BATCH)
    batches = [frames[i:i + size] for i in range(0, len(frames), size)]
    results: dict[str, ocr_rules.FrameOcr] = {}

    def recognize(engine: Any, batch: list[dict[str, Any]]) -> None:
        images = [_load_rgb(ctx, f) for f in batch]
        for frame, lines in zip(batch, engine.recognize(images)):
            results[frame["frame_id"]] = ocr_rules.build_frame(lines, "surya", rules)

    slot = GpuSlot(lambda: backends.surya(gpu_device()))
    run_gpu_batches(ctx, "OCR", slot, [[b] for b in batches], recognize, total=len(batches) + 1)

    # The Malayalam cross-check runs on the CPU, after the GPU is released.
    checks = [f for f in frames if ocr_rules.needs_crosscheck(results[f["frame_id"]], rules)]
    tesseract = backends.tesseract() if checks else None
    for frame in checks:
        _stop_point(ctx)
        if tesseract is None:
            log.warning("Tesseract is not available: frame %s keeps Surya's text without a cross-check", frame["frame_id"])
            continue
        try:
            lines = tesseract.read(_load_rgb(ctx, frame), ocr_rules.TESSERACT_LANGS)
        except Exception as error:
            log.warning("Tesseract failed on %s: %s", frame["frame_id"], error)
            continue
        results[frame["frame_id"]] = ocr_rules.apply_crosscheck(results[frame["frame_id"]], lines, rules)
    data = {"frames": [results[f["frame_id"]].as_artifact(f["frame_id"]) for f in frames]}
    ctx.artifacts.write(video_id=ctx.video_id or "", artifact_type="ocr", data=data, model_ref=ref,
                        params=ocr_params(ctx, info.artifact_id), inputs=[info.artifact_id])
    ctx.progress(1, 1)
    log.info("ocr %s: %d frames, %d with text, %d cross-checked", ctx.video_id, len(frames),
             sum(1 for r in results.values() if r.full_text), len(checks))


# visual_description ---------------------------------------------------------------------------------------

def _vlm_model(ctx: StageContext, client: vlm.VlmClient) -> tuple[str, str]:
    name = effective_model_id(get_spec(vlm.VLM_KEY), ctx.settings)
    try:
        found = client.find(name)
    except vlm.OllamaUnavailable as error:
        raise StageError("E_OLLAMA_UNAVAILABLE", str(error), retryable=True) from None
    if found is None:  # never pulled at runtime
        raise StageError("E_MODEL_LOAD", f"{name} is not in Ollama. Run `wele setup models`.", retryable=False)
    return found.name, model_ref(vlm.VLM_KEY, found.digest or "unknown0")


def description_params(frames_id: str, ocr_id: str) -> dict[str, Any]:
    return {"frames": frames_id, "ocr": ocr_id, "prompt": vlm.PROMPT_VERSION, "temperature": vlm.TEMPERATURE,
            "retry_temperature": vlm.RETRY_TEMPERATURE, "num_ctx": vlm.NUM_CTX, "max_side": vlm.MAX_IMAGE_SIDE}


def _ocr(ctx: StageContext) -> tuple[dict[str, str], Any]:
    info = ctx.artifacts.current(ctx.video_id or "", "ocr")
    if info is None:
        raise StageError("E_INTERNAL", "There is no OCR result: ocr has not run", retryable=False)
    return {f["frame_id"]: f["full_text"] for f in ctx.artifacts.read(info)["data"]["frames"]}, info


def description_reuse(ctx: StageContext) -> str | None:
    _, frames_info = _frames(ctx)
    _, ocr_info = _ocr(ctx)
    _, ref = _vlm_model(ctx, backends_for(ctx).vlm())
    found = ctx.artifacts.matching(ctx.video_id or "", "visual_descriptions", "", ref,
                                   description_params(frames_info.artifact_id, ocr_info.artifact_id))
    return found.artifact_id if found else None


class _LoadedVlm:
    def __init__(self, client: vlm.VlmClient, name: str) -> None:
        self.client, self.name = client, name

    def close(self) -> None:
        self.client.unload(self.name)


def visual_description_stage(ctx: StageContext) -> None:
    frames, frames_info = _frames(ctx)
    texts, ocr_info = _ocr(ctx)
    client = backends_for(ctx).vlm()
    name, ref = _vlm_model(ctx, client)
    described: dict[str, dict[str, Any]] = {}
    outcomes = {"ok": 0, "retried": 0, "fallback": 0}

    def load() -> _LoadedVlm:
        try:
            client.load(name)
        except vlm.OllamaUnavailable as error:
            raise StageError("E_OLLAMA_UNAVAILABLE", str(error), retryable=True) from None
        return _LoadedVlm(client, name)

    def work(_engine: Any, frame: dict[str, Any]) -> None:
        image = vlm.image_payload(ctx.resolver.physical(frame["image_ref"]))
        try:
            result, outcome = vlm.describe(client, name, image, texts.get(frame["frame_id"], ""))
        except vlm.OllamaUnavailable as error:
            raise StageError("E_OLLAMA_UNAVAILABLE", str(error), retryable=True) from None
        outcomes[outcome] += 1
        if outcome == "fallback":
            log.warning("visual_description %s: %s fell back to its OCR text", ctx.video_id, frame["frame_id"])
        described[frame["frame_id"]] = {"frame_id": frame["frame_id"], **result}

    batches = [frames[i:i + DESCRIBE_FRAMES_PER_LEASE] for i in range(0, len(frames), DESCRIBE_FRAMES_PER_LEASE)]
    run_gpu_batches(ctx, "visual descriptions", GpuSlot(load), batches, work, total=len(frames) + 1)
    ctx.artifacts.write(video_id=ctx.video_id or "", artifact_type="visual_descriptions",
                        data={"frames": [described[f["frame_id"]] for f in frames]}, model_ref=ref,
                        params=description_params(frames_info.artifact_id, ocr_info.artifact_id),
                        inputs=[frames_info.artifact_id, ocr_info.artifact_id])
    ctx.progress(1, 1)
    log.info("visual_description %s: %d frames (%d first try, %d retried, %d from OCR text)", ctx.video_id, len(frames),
             outcomes["ok"], outcomes["retried"], outcomes["fallback"])


# Registration ---------------------------------------------------------------------------------------------

def register_visual(registry: StageRegistry) -> None:
    registry.register("frame_candidates", frame_candidates_stage, gpu=False)
    registry.register("frame_gating", frame_gating_stage, gpu=False, reuse=frames_reuse)
    registry.register("ocr", ocr_stage, gpu=True, reuse=ocr_reuse)
    registry.register("visual_description", visual_description_stage, gpu=True, reuse=description_reuse)
