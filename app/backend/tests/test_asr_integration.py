"""integration tests with the real models and real media. They skip cleanly unless both are present.

Media: ``WELE_TEST_MEDIA_DIR`` (from the environment or ``.env``) holds one clip per language, named after
the language code: ``en.mp4``, ``ta_lecture.mkv`` and so on (the file name starts with ``en``, ``hi``,
``ta`` or ``ml`` followed by ``.``, ``_`` or ``-``). A clip of a few minutes is enough.
Models: ``wele setup models`` must have put Whisper large-v3 and IndicConformer in the local cache.
"""

from __future__ import annotations

import os
import re
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from test_stages import FFMPEG

from wele.asr import stages as asr_stages
from wele.asr.engines import INDIC_KEY, VOICE_KEY, WHISPER_KEY, ModelMissing, resolve_local
from wele.config import Settings, load_settings
from wele.storage.artifacts import ArtifactStore
from wele.storage.db import connect
from wele.video import media
from wele.worker.runner import Worker
from wele.worker.stages import StageRegistry

MEDIA_SUFFIXES = {".mp4", ".mkv", ".webm", ".mov", ".m4a", ".mp3", ".wav", ".opus", ".ogg"}


def _media_dir() -> Path | None:  # read at import: the test fixtures clear WELE_* variables
    try:
        configured = load_settings().test_media_dir
    except Exception:
        configured = None
    value = configured or os.environ.get("WELE_TEST_MEDIA_DIR")
    path = Path(value) if value else None
    return path if path is not None and path.is_dir() else None


def _models() -> dict[str, bool]:
    found = {}
    for key in (WHISPER_KEY, VOICE_KEY, INDIC_KEY):
        try:
            resolve_local(key)
            found[key] = True
        except ModelMissing:
            found[key] = False
    return found


MEDIA_DIR = _media_dir()
MODELS = _models()


def clip_for(language: str) -> Path | None:
    if MEDIA_DIR is None:
        return None
    pattern = re.compile(rf"^{language}([._-]|$)", re.IGNORECASE)
    return next((p for p in sorted(MEDIA_DIR.iterdir()) if p.suffix.lower() in MEDIA_SUFFIXES and pattern.match(p.stem + p.suffix)), None)


def needs(language: str, *keys: str) -> pytest.MarkDecorator:
    missing = [k for k in keys if not MODELS.get(k)]
    if MEDIA_DIR is None:
        return pytest.mark.skip(reason="WELE_TEST_MEDIA_DIR is not set or not a folder")
    if clip_for(language) is None:
        return pytest.mark.skip(reason=f"no {language} clip in {MEDIA_DIR}")
    if missing:
        return pytest.mark.skip(reason=f"models not in the local cache: {', '.join(missing)} (run `wele setup models`)")
    if FFMPEG is None:
        return pytest.mark.skip(reason="FFmpeg is not installed")
    return pytest.mark.skipif(False, reason="everything is present")


@pytest.fixture
def real_settings(tmp_path: Path) -> Settings:
    return load_settings(env_file=None, data_root=tmp_path / "local-storage", dev_allow_missing_stages=True, ffmpeg_path=FFMPEG)


@pytest.fixture
def real_worker(real_settings: Settings) -> Worker:
    from wele.storage.bootstrap import prepare_storage

    resolver = prepare_storage(real_settings).resolver
    registry = StageRegistry()
    asr_stages.register_speech(registry)
    return Worker(real_settings, resolver, registry=registry, worker_id="worker-it", sampler=None)


def transcribe(worker: Worker, clip: Path) -> tuple[str, dict[str, Any], dict[str, Any]]:
    resolver = worker.resolver
    video_id = str(uuid.uuid4())
    logical = f"local-storage/audio/{video_id}/speech_16k_mono.wav"
    target = resolver.physical(logical)
    target.parent.mkdir(parents=True, exist_ok=True)
    duration = float(media.parse_probe(media.run_ffprobe(Path(str(FFMPEG).replace("ffmpeg", "ffprobe")), clip),
                                       size_bytes=clip.stat().st_size, extension=clip.suffix).data["duration_s"]) \
        if clip.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov") else 600.0
    media.extract_audio(FFMPEG, clip, target, duration)  # type: ignore[arg-type]
    job_id = str(uuid.uuid4())
    with closing(connect(resolver.db_path)) as conn:
        conn.execute("INSERT INTO videos (video_id, sha256, source_type, original_filename, title, size_bytes, original_path, has_audio,"
                     " audio_path, status) VALUES (?, ?, 'upload', ?, ?, 1, ?, 1, ?, 'transcribing')",
                     (video_id, uuid.uuid4().hex * 2, clip.name, clip.stem, f"local-storage/videos/{video_id}/source{clip.suffix}", logical))
        conn.execute("INSERT INTO jobs (job_id, job_type, video_id, from_stage) VALUES (?, 'rerun_stage', ?, 'vad_lid')", (job_id, video_id))
    worker.poll_once()
    with closing(connect(resolver.db_path)) as conn:
        statuses = {r["stage"]: (r["status"], r["error_message"]) for r in conn.execute("SELECT * FROM job_stages WHERE job_id = ?", (job_id,))}
    assert statuses["vad_lid"][0] == "succeeded" and statuses["asr"][0] == "succeeded", statuses
    store = ArtifactStore(resolver)
    return video_id, store.read_data(video_id, "vad_lid") or {}, store.read_data(video_id, "asr_segments") or {}


@needs("ta", WHISPER_KEY, INDIC_KEY)
def test_a_tamil_clip_gives_tamil_script_segments_with_vad_times(real_worker: Worker) -> None:
    _, vad, asr = transcribe(real_worker, clip_for("ta"))  # type: ignore[arg-type]
    tamil = [s for s in asr["segments"] if s["language"] in ("ta", "mixed")]
    assert tamil, asr["segments"][:3]
    assert sum(1 for s in tamil if s["script"] == "Taml") >= 0.8 * len(tamil)
    starts = {(c["start"], c["end"]) for c in vad["chunks"]}
    assert all((s["start"], s["end"]) in starts or s["engine"] == "whisper" for s in tamil)  # IndicConformer: the chunk's VAD times
    assert not asr_stages.handoff_active()


@needs("en", WHISPER_KEY)
def test_an_english_clip_gives_whisper_segments_with_word_timings(real_worker: Worker) -> None:
    _, vad, asr = transcribe(real_worker, clip_for("en"))  # type: ignore[arg-type]
    english = [s for s in asr["segments"] if s["language"] == "en"]
    assert english and all(s["engine"] == "whisper" and s["script"] == "Latn" for s in english)
    assert any(s.get("words") for s in english)
    for s in english:
        for w in s.get("words", []):
            assert s["start"] - 0.5 <= w["start"] <= w["end"] <= s["end"] + 0.5


@pytest.mark.parametrize("language", ["hi", "ml"])
def test_hindi_and_malayalam_clips_give_their_own_scripts(real_worker: Worker, language: str) -> None:
    mark = needs(language, WHISPER_KEY, INDIC_KEY)
    if mark.name == "skip":
        pytest.skip(mark.kwargs["reason"])
    _, _, asr = transcribe(real_worker, clip_for(language))  # type: ignore[arg-type]
    expected = {"hi": "Deva", "ml": "Mlym"}[language]
    own = [s for s in asr["segments"] if s["language"] == language]
    assert own and sum(1 for s in own if s["script"] == expected) >= 0.8 * len(own)


@needs("en", VOICE_KEY)
@pytest.mark.parametrize(("pin", "limit_s"), [("en", 3.0), (None, 4.0)], ids=["pinned", "auto"])
def test_a_warm_10_second_voice_question_meets_its_target(real_settings: Settings, pin: str | None, limit_s: float) -> None:
    """ADR-0013: <= 3 s with the language pin, <= 4 s in Auto, warm (the first call after loading is excluded)."""
    from wele.asr.voice import VoiceTranscriber, decode_clip

    clip = clip_for("en")
    audio = decode_clip(clip.read_bytes(), FFMPEG)  # type: ignore[arg-type,union-attr]
    speech = np.ascontiguousarray(audio[5 * 16000: 15 * 16000] if len(audio) >= 15 * 16000 else audio[: 10 * 16000])
    transcriber = VoiceTranscriber(real_settings)
    transcriber.warm_up(indic=False)
    transcriber.transcribe(speech, language_pin=pin)  # the first call after loading is excluded
    started = time.perf_counter()
    outcome = transcriber.transcribe_full(speech, language_pin=pin)
    elapsed = time.perf_counter() - started
    transcriber.close()
    assert outcome.result["text"] and outcome.result["language"] == "en"
    assert outcome.language_detected is (pin is None)
    assert elapsed <= limit_s, f"{elapsed:.2f} s"


def test_the_bundled_silero_vad_runs_on_the_cpu_only() -> None:
    """Silero ships with its package (no download), so this one always runs: CPU provider only, one probability
    per 512-sample window, and silence scores low."""
    from wele.asr.engines import SileroVad

    vad = SileroVad()
    assert vad._model.session.get_providers() == ["CPUExecutionProvider"]
    probs = vad.frame_probs(np.zeros(16000, dtype=np.float32))
    assert len(probs) == 32 and max(probs) < 0.5


@pytest.mark.skipif(not MODELS.get(INDIC_KEY), reason="IndicConformer is not in the local cache (run `wele setup models`)")
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_indicconformer_loads_from_the_snapshot_on_the_requested_device(device: str) -> None:
    """Its own code would pick CUDA whenever it exists; the CPU load must not touch the GPU, and the GPU load must
    really run on CUDA (an ONNX Runtime built for another CUDA version silently falls back to the CPU)."""
    import torch

    from wele.asr.engines import IndicConformer

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    engine = IndicConformer(resolve_local(INDIC_KEY), device=device)
    try:
        sessions = [s for s in engine._model.models.values() if hasattr(s, "get_providers")]
        expected = "CPUExecutionProvider" if device == "cpu" else "CUDAExecutionProvider"
        assert sessions and all(s.get_providers()[0] == expected for s in sessions)
        assert str(engine._model.d) == device
        tone = (0.1 * np.sin(2 * np.pi * 220 * np.arange(3 * 16000) / 16000)).astype(np.float32)
        for decoder in ("ctc", "rnnt"):
            assert isinstance(engine.transcribe(tone, language="ta", decoder=decoder), str)
    finally:
        engine.close()
