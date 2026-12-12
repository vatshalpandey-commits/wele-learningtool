"""A seeded WeLe backend for the browser end-to-end test: ``uv run python tests/e2e_server.py <port> <media-dir>``.

It is the real API (``create_app``) and the real worker, with the real FFmpeg stages (probe, playback copy, audio), the real
indexing stages and a real Qdrant, but with fake models, so it needs no GPU and starts in seconds:

* ``frame_candidates``, ``vad_lid``, ``asr``, ``ocr`` and ``visual_description`` write the canned 75 s lecture of the backend
  tests (an English opening, a Hindi middle, three slides) whatever video was uploaded;
* translation and embedding are the deterministic fakes of the indexing tests, and answers come from the scripted LLM of
  the QA tests, so a question is grounded in the seeded lecture and every citation resolves.

It writes ``<media-dir>/lecture.mp4`` (75 s, with sound) for the test to upload, prints ``READY <port>`` when it serves, and
stops on Ctrl+C. Data lives in a temporary folder that is deleted on exit.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def make_lecture(path: Path, ffmpeg: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=75:size=320x180:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=75", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", str(path)], check=True)


def main() -> None:
    port = int(sys.argv[1])
    media = Path(sys.argv[2])
    import uvicorn
    from indexing_fixtures import DESCRIPTIONS, FRAMES, OCR, SEGMENTS, FakeEmbedding, FakeTranslation
    from PIL import Image
    from qa_fixtures import FakeLlm, FakeQaBackends
    from qdrant_fixtures import QdrantServer, qdrant_exe

    from wele.api.app import create_app
    from wele.api.frontend import default_frontend_dir
    from wele.asr.guards import segment_script
    from wele.config import load_settings
    from wele.offline_guard import OfflineGuard
    from wele.storage.artifacts import ArtifactStore
    from wele.storage.db import connect
    from wele.storage.paths import PathResolver
    from wele.system import find_executable
    from wele.vectordb.register import register_indexing
    from wele.worker.builtin import register_builtin
    from wele.worker.runner import Worker
    from wele.worker.stages import StageRegistry

    ffmpeg = find_executable("ffmpeg", None)
    if ffmpeg is None:
        sys.exit("FFmpeg is not installed")
    if qdrant_exe() is None:
        sys.exit("Qdrant is not installed")
    make_lecture(media / "lecture.mp4", str(ffmpeg))

    work = Path(tempfile.mkdtemp(prefix="wele-e2e-"))
    qdrant = QdrantServer(work / "q")
    token_file = work / "api.token"  # the same fixed token as app/frontend/playwright.config.ts (ADR-0017)
    token_file.write_text("e2e-token-0123456789abcdefghijklmnopqrstuv", encoding="ascii")
    settings = load_settings(env_file=None, data_root=work / "local-storage", api_port=port, qdrant_url=qdrant.url, token_file=token_file,
                             worker_poll_interval_s=0.1, job_heartbeat_s=1, job_lease_ttl_s=30,
                             ffmpeg_path=ffmpeg, ffprobe_path=find_executable("ffprobe", None))
    resolver = PathResolver.from_settings(settings)
    app = create_app(settings, guard=OfflineGuard(enabled=True, db_path=resolver.db_path), frontend_dir=default_frontend_dir())
    state = app.state.wele
    class SlowWhenAsked(FakeLlm):
        """A question that says "take your time" streams slowly, so the browser test can press Stop mid-answer (ADR-0020)."""

        def stream(self, body):  # type: ignore[no-untyped-def]
            slow = "take your time" in body["messages"][-1]["content"].lower()
            for chunk in super().stream(body):
                if slow:
                    time.sleep(0.25)
                yield chunk

    llm = SlowWhenAsked(resolver.db_path)
    state.qa_backends = FakeQaBackends(qdrant.client, llm)
    # A PC that is already set up (the fake models are not in any cache): the first-run wizard must not open mid-flow (I21).
    from wele.operations.setup import StatusCache

    state.setup_cache = StatusCache(settings, ttl_s=3600, builder=lambda s: {"setup_complete": True, "checks": [], "models": []})

    # The analysis stages write the canned lecture for whatever video was uploaded.
    def seed_analysis(ctx) -> None:  # type: ignore[no-untyped-def]
        video_id = ctx.video_id
        store = ArtifactStore(ctx.resolver)
        if store.current(video_id, "asr_segments") is not None:
            return
        segments = [{"segment_id": f"s_{i:05d}", "start": s, "end": e, "language": lang, "script": segment_script(lang, text),
                     "text": text, "engine": engine, "confidence": 0.9} for i, (s, e, lang, text, engine) in enumerate(SEGMENTS)]
        store.write(video_id=video_id, artifact_type="asr_segments", data={"segments": segments}, model_ref="asr.indicconformer-600m@3f9c2a1b7d4e")
        frames = []
        for n, (frame_id, start, end) in enumerate(FRAMES, 1):
            image = f"local-storage/frames/{video_id}/{frame_id}_{int(start * 1000):09d}.png"
            thumb = f"local-storage/frames/{video_id}/thumbs/{frame_id}.webp"
            for logical, fmt in ((image, "PNG"), (thumb, "WEBP")):
                target = ctx.resolver.physical(logical)
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (640, 360) if fmt == "PNG" else (160, 90), (40 + n * 60, 90, 160)).save(target, format=fmt)
            frames.append({"frame_id": frame_id, "capture_ts": start + 1.0, "span_start": start, "span_end": end, "image_ref": image,
                           "thumb_ref": thumb, "phash": f"{n:016x}", "ssim_to_previous": None if n == 1 else 0.5,
                           "origin": "scene" if n > 1 else "interval"})
        store.write(video_id=video_id, artifact_type="frames", data={"gating": {"interval_s": 2.0, "scene_detector": "fake"}, "frames": frames})
        ocr = [{"frame_id": fid, "engine": "surya", "full_text": text, "language": lang, "script": script,
                "lines": [{"text": line, "bbox": [0, 10 * i, 100, 10 * i + 8], "confidence": 0.9} for i, line in enumerate(text.split("\n")) if line],
                "cross_check": None} for fid, (lang, script, text) in OCR.items()]
        store.write(video_id=video_id, artifact_type="ocr", data={"frames": ocr}, model_ref="ocr.surya@d93aaeb66ca3")
        described = [{"frame_id": fid, "visual_kind": kind, "description_en": text, "quoted_terms": [],
                      "code_text": "learning_rate = 0.01" if kind == "code" else None} for fid, (kind, text) in DESCRIPTIONS.items()]
        store.write(video_id=video_id, artifact_type="visual_descriptions", data={"frames": described}, model_ref="vlm.qwen3.5-9b@56671c2ab938")
        with closing(connect(ctx.resolver.db_path)) as conn:
            conn.execute("UPDATE videos SET segment_count = ?, frame_count = ?, primary_language = 'en' WHERE video_id = ?",
                         (len(segments), len(frames), video_id))
            conn.commit()

    def nothing(ctx) -> None:  # type: ignore[no-untyped-def]
        return None

    def chapters(ctx) -> None:  # type: ignore[no-untyped-def]
        ArtifactStore(ctx.resolver).write(video_id=ctx.video_id, artifact_type="chapters", data={
            "language": "en", "video_summary": "A short lecture on gradient descent and the learning rate.",
            "chapters": [{"chapter_id": f"ch_{i + 1:03d}", "start": s, "end": e, "title": t, "summary": f"{t} in a few words.", "frame_ids": []}
                         for i, (s, e, t) in enumerate([(0.0, 25.0, "Introduction"), (25.0, 60.0, "A worked example"), (60.0, 75.0, "Summary")])]},
            model_ref="vlm.qwen3.5-9b@56671c2ab938")

    registry = StageRegistry()
    register_builtin(registry)
    registry.register("frame_candidates", seed_analysis, gpu=False)
    for name in ("frame_gating", "vad_lid", "asr", "ocr", "visual_description"):
        registry.register(name, nothing, gpu=False)
    register_indexing(registry)
    registry.register("chaptering", chapters, gpu=False)
    # The rest of the real worker's stages (wele.worker.main), so sharing, freeing space, caption translation and backups
    # work in the browser test too. Transcript translation uses the fake translation backend below.
    from wele.multilingual.transcript_translation import register_translation
    from wele.operations.backup_jobs import register_backup
    from wele.storage.maintenance import register_maintenance
    register_translation(registry)
    register_maintenance(registry)
    register_backup(registry)
    worker = Worker(settings, resolver, registry=registry, worker_id="worker-e2e", sampler=None)
    worker.translation_backends = FakeTranslation(worker)  # type: ignore[attr-defined]
    worker.embedding_backends = FakeEmbedding(worker)  # type: ignore[attr-defined]
    worker.qdrant_factory = qdrant.client  # type: ignore[attr-defined]
    worker.startup()
    threading.Thread(target=worker.run, name="worker", daemon=True).start()

    # WELE_E2E_SEED_LECTURES=200: a library of that many ready lectures, for the home screen speed check (ADR-0018 P-8).
    seed = int(os.environ.get("WELE_E2E_SEED_LECTURES", "0") or 0)
    if seed:
        import hashlib

        with closing(connect(resolver.db_path)) as conn:
            for n in range(seed):
                conn.execute(
                    "INSERT INTO videos (video_id, sha256, source_type, original_filename, title, size_bytes, duration_s, original_path,"
                    " primary_language, status, progress, ready_at) VALUES (?, ?, 'upload', ?, ?, ?, ?, ?, 'en', 'ready', 1, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))",
                    (str(uuid.uuid5(uuid.NAMESPACE_URL, f"seed-{n}")), hashlib.sha256(f"seed-{n}".encode()).hexdigest(), f"seed-{n}.mp4",
                     f"Seeded lecture {n + 1}", 1000, 3600.0, f"local-storage/videos/seed-{n}/original.mp4"))
            conn.commit()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(target=lambda: (time.sleep(1.0), print(f"READY {port}", flush=True)), daemon=True).start()
    try:
        server.run()
    finally:
        worker.request_stop()
        qdrant.stop()


if __name__ == "__main__":
    main()
