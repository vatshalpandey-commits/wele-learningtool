"""The vad_lid and asr stages with fake engines (no models): chunking on real audio, language routing,
Whisper hand-over, GPU lease use, guards, artifacts, video columns and the failure codes."""

from __future__ import annotations

import json
import math
import uuid
import wave
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wele.asr import stages as asr_stages
from wele.asr.engines import ModelMissing, ResolvedModel
from wele.asr.guards import RawSegment
from wele.config import Settings, load_settings
from wele.contracts.validate import validate
from wele.storage.db import connect
from wele.storage.paths import PathResolver
from wele.worker.runner import Worker
from wele.worker.stages import StageRegistry

SR = 16_000
FREQ_LANG = {440: "en", 660: "ta", 880: "hi", 990: "ml"}
TEXT = {"ta": "வணக்கம் எல்லோருக்கும்", "hi": "नमस्ते सब को", "ml": "എല്ലാവർക്കും നമസ്കാരം"}


def write_wav(path: Path, parts: list[tuple[float, int | None]]) -> Path:
    """(seconds, frequency or None for silence) -> a 16 kHz mono 16-bit WAV."""
    pieces = []
    for seconds, freq in parts:
        t = np.arange(int(seconds * SR)) / SR
        pieces.append(0.5 * np.sin(2 * np.pi * freq * t) if freq else np.zeros(len(t)))
    samples = (np.concatenate(pieces) * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(samples.tobytes())
    return path


def dominant_freq(audio: np.ndarray) -> int:
    spectrum = np.abs(np.fft.rfft(audio))
    peak = float(np.fft.rfftfreq(len(audio), 1 / SR)[int(np.argmax(spectrum))])
    return min(FREQ_LANG, key=lambda f: abs(f - peak))


class FakeVad:
    def reset(self) -> None:
        pass

    def frame_probs(self, audio: np.ndarray) -> list[float]:
        out = []
        for i in range(0, len(audio), 512):
            out.append(0.95 if np.abs(audio[i:i + 512]).mean() > 0.05 else 0.02)
        return out


class Log:
    def __init__(self) -> None:
        self.loaded: list[str] = []
        self.closed: list[str] = []
        self.calls: list[tuple[str, Any]] = []

    @property
    def live(self) -> int:
        return len(self.loaded) - len(self.closed)


class FakeWhisper:
    def __init__(self, log: Log, device: str, compute_type: str, *, oom: bool = False) -> None:
        self.log, self.device, self.compute_type, self.oom = log, device, compute_type, oom
        log.loaded.append(f"whisper:{device}:{compute_type}")

    def detect(self, audio: np.ndarray) -> list[tuple[str, float]]:
        self.log.calls.append(("detect", len(audio) / SR))
        lang = FREQ_LANG[dominant_freq(audio)]
        return [(lang, 0.8), ("ur", 0.15)] + [(other, 0.01) for other in FREQ_LANG.values() if other != lang]

    def transcribe(self, audio: np.ndarray, *, language: str, beam_size: int, word_timestamps: bool) -> list[RawSegment]:
        if self.oom:
            raise RuntimeError("CUDA failed with error out of memory")
        self.log.calls.append(("whisper", (language, beam_size, word_timestamps)))
        n = len(audio) / SR
        return [RawSegment(0.1, n - 0.1, " hello world ", language, "whisper", avg_logprob=-0.2, no_speech_prob=0.05,
                           words=[{"w": "hello", "start": 0.1, "end": 0.6}, {"w": "world", "start": 0.7, "end": n + 5}])]

    def close(self) -> None:
        self.log.closed.append("whisper")


class FakeIndic:
    def __init__(self, log: Log, device: str) -> None:
        self.log, self.device = log, device
        log.loaded.append(f"indic:{device}")

    def transcribe(self, audio: np.ndarray, *, language: str, decoder: str) -> str:
        self.log.calls.append(("indic", (language, decoder)))
        return TEXT[language]

    def close(self) -> None:
        self.log.closed.append("indic")


class FakeBackends:
    def __init__(self, *, missing: tuple[str, ...] = (), oom: bool = False) -> None:
        self.log = Log()
        self.missing, self.oom = missing, oom

    def vad(self) -> FakeVad:
        return FakeVad()

    def resolve(self, model_key: str) -> ResolvedModel:
        if model_key in self.missing:
            raise ModelMissing(f"{model_key} is not in the local model cache. Run `wele setup models`.")
        from wele.registry import default_model_id

        return ResolvedModel(model_key, default_model_id(model_key), Path("."), "0123456789abcdef")

    def whisper(self, model: ResolvedModel, *, device: str, compute_type: str) -> FakeWhisper:
        return FakeWhisper(self.log, device, compute_type, oom=self.oom)

    def indic(self, model: ResolvedModel, *, device: str) -> FakeIndic:
        return FakeIndic(self.log, device)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return load_settings(env_file=None, data_root=tmp_path / "local-storage", job_heartbeat_s=1, job_lease_ttl_s=30,
                         worker_poll_interval_s=0.05, dev_allow_missing_stages=True)


@pytest.fixture
def backends() -> FakeBackends:
    return FakeBackends()


@pytest.fixture
def worker(settings: Settings, storage: PathResolver, backends: FakeBackends) -> Worker:
    registry = StageRegistry()
    asr_stages.register_speech(registry)
    w = Worker(settings, storage, registry=registry, worker_id="worker-test", sampler=None)
    w.asr_backends = backends  # type: ignore[attr-defined]
    return w


@pytest.fixture(autouse=True)
def _no_handoff_left() -> Any:
    yield
    asr_stages.handoff_drop()


AddVideo = Callable[..., tuple[str, str]]


@pytest.fixture
def add_audio_video(storage: PathResolver, make_video: Callable[..., str], make_job: Callable[..., str]) -> AddVideo:
    def add(parts: list[tuple[float, int | None]], *, has_audio: int = 1, **job: object) -> tuple[str, str]:
        video_id = str(uuid.uuid4())
        logical = f"local-storage/audio/{video_id}/speech_16k_mono.wav"
        if has_audio:
            write_wav(storage.physical(logical), parts)
        make_video(video_id, has_audio=has_audio, audio_path=logical if has_audio else None,
                   duration_s=sum(p[0] for p in parts), status="transcribing")
        return video_id, make_job("rerun_stage", video_id, from_stage="vad_lid", **job)

    return add


def rows(storage: PathResolver, query: str, *params: object) -> list[Any]:
    with closing(connect(storage.db_path)) as conn:
        return conn.execute(query, params).fetchall()


def artifact(storage: PathResolver, video_id: str, kind: str) -> dict[str, Any]:
    [row] = rows(storage, "SELECT path FROM stage_artifacts WHERE video_id = ? AND artifact_type = ? AND is_current = 1", video_id, kind)
    envelope = json.loads(storage.physical(row["path"]).read_text(encoding="utf-8"))
    validate("stage_artifacts.schema.json", None, envelope)
    return envelope  # type: ignore[no-any-return]


def stages_of(storage: PathResolver, job_id: str) -> dict[str, tuple[str, str | None]]:
    return {r["stage"]: (r["status"], r["error_code"]) for r in rows(storage, "SELECT stage, status, error_code FROM job_stages WHERE job_id = ?", job_id)}


# Two chunks per language: a lone chunk between two other languages is smoothed below 0.6 (WF-03 section 3).
MIXED_AUDIO = [(1.0, None), (6.0, 440), (2.0, None), (5.0, 440), (2.0, None), (5.0, 660), (2.0, None), (5.0, 660),
               (2.0, None), (4.0, 880), (2.0, None), (4.0, 880), (1.5, None)]


def test_a_mixed_language_video_is_chunked_routed_and_transcribed(worker: Worker, storage: PathResolver, backends: FakeBackends,
                                                                  add_audio_video: AddVideo) -> None:
    video_id, job_id = add_audio_video(MIXED_AUDIO)
    assert worker.poll_once() is True
    assert stages_of(storage, job_id)["vad_lid"] == ("succeeded", None)
    assert stages_of(storage, job_id)["asr"] == ("succeeded", None)

    vad = artifact(storage, video_id, "vad_lid")
    chunks = vad["data"]["chunks"]
    assert [c["chunk_id"] for c in chunks] == [f"c_0000{i}" for i in range(1, 7)]
    assert [c["language"] for c in chunks] == ["en", "en", "ta", "ta", "hi", "hi"]
    assert chunks[0]["start"] == pytest.approx(0.8, abs=0.05) and chunks[0]["end"] == pytest.approx(7.2, abs=0.05)
    assert sum(chunks[2]["language_probs"].values()) == pytest.approx(1.0, abs=1e-4)  # renormalized over 4 languages
    assert vad["producer"]["model_ref"] == "lid.whisper-large-v3@0123456789ab"
    shares = vad["data"]["language_shares"]
    assert max(shares, key=shares.get) == "en"

    video = rows(storage, "SELECT * FROM videos WHERE video_id = ?", video_id)[0]
    assert video["primary_language"] == "en" and json.loads(video["language_shares"]) == shares

    asr = artifact(storage, video_id, "asr_segments")
    segments = asr["data"]["segments"]
    assert asr["inputs"] == [vad["artifact_id"]]
    assert [(s["language"], s["engine"], s["script"]) for s in segments] == [
        ("en", "whisper", "Latn")] * 2 + [("ta", "indicconformer", "Taml")] * 2 + [("hi", "indicconformer", "Deva")] * 2
    assert [s["segment_id"] for s in segments] == [f"s_0000{i}" for i in range(1, 7)]
    en, ta = segments[0], segments[2]
    assert en["text"] == "hello world" and en["start"] == pytest.approx(chunks[0]["start"] + 0.1, abs=1e-3)
    assert en["words"][0]["start"] == pytest.approx(chunks[0]["start"] + 0.1, abs=1e-3)
    assert en["words"][1]["end"] == chunks[0]["end"]  # word times are kept inside the chunk
    assert en["confidence"] == pytest.approx(math.exp(-0.2), abs=1e-4)
    assert (ta["start"], ta["end"], ta["text"], ta["confidence"]) == (chunks[2]["start"], chunks[2]["end"], TEXT["ta"], None)
    assert video["segment_count"] == 6

    # Whisper: loaded once (float16 on the GPU), handed from language ID to ASR, then unloaded. Nothing stays loaded.
    assert backends.log.loaded == ["whisper:cuda:float16", "indic:cuda"]
    assert backends.log.live == 0 and not asr_stages.handoff_active()
    assert ("whisper", ("en", 5, True)) in backends.log.calls
    assert sorted(c[1] for c in backends.log.calls if c[0] == "indic") == [("hi", "rnnt")] * 2 + [("ta", "rnnt")] * 2

    # Every GPU batch went through the lease, and it is free again.
    assert worker.gpu.state().free
    leases = rows(storage, "SELECT purpose FROM gpu_lease_requests WHERE granted_at IS NOT NULL ORDER BY rowid")
    assert [r["purpose"] for r in leases] == ["language detection", "speech recognition (en)", "speech recognition (indic)"]


def test_a_rerun_of_asr_reuses_language_detection_and_mixed_chunks_use_their_indian_language(
    worker: Worker, storage: PathResolver, backends: FakeBackends, add_audio_video: AddVideo, make_job: Callable[..., str],
) -> None:
    video_id, _ = add_audio_video([(0.5, None), (5.0, 660), (0.5, None)])
    worker.poll_once()
    vad = artifact(storage, video_id, "vad_lid")
    # Make the chunk "mixed": en and ta both above 0.3.
    vad["data"]["chunks"][0].update(language="mixed", language_probs={"en": 0.45, "hi": 0.05, "ta": 0.45, "ml": 0.05})
    from wele.storage.artifacts import ArtifactStore

    ArtifactStore(storage).write(video_id=video_id, artifact_type="vad_lid", data=vad["data"], model_ref=vad["producer"]["model_ref"])
    backends.log.calls.clear()
    job = make_job("rerun_stage", video_id, from_stage="asr")
    worker.poll_once()
    assert stages_of(storage, job)["asr"] == ("succeeded", None)
    [segment] = artifact(storage, video_id, "asr_segments")["data"]["segments"]
    assert (segment["language"], segment["engine"], segment["script"]) == ("mixed", "indicconformer", "Taml")
    assert [c for c in backends.log.calls if c[0] == "indic"] == [("indic", ("ta", "rnnt"))]


def test_an_unchanged_video_reuses_both_stages(worker: Worker, storage: PathResolver, backends: FakeBackends,
                                              add_audio_video: AddVideo, make_job: Callable[..., str]) -> None:
    video_id, _ = add_audio_video([(0.5, None), (3.0, 440), (0.5, None)])
    worker.poll_once()
    loaded = list(backends.log.loaded)
    job = make_job("rerun_stage", video_id, from_stage="probe")
    worker.poll_once()
    assert stages_of(storage, job)["vad_lid"][0] == "skipped" and stages_of(storage, job)["asr"][0] == "skipped"
    assert backends.log.loaded == loaded and not asr_stages.handoff_active()


def test_a_video_without_audio_skips_both_stages(worker: Worker, storage: PathResolver, backends: FakeBackends,
                                                add_audio_video: AddVideo) -> None:
    video_id, job_id = add_audio_video([(1.0, None)], has_audio=0)
    worker.poll_once()
    assert stages_of(storage, job_id)["vad_lid"][0] == "succeeded" and stages_of(storage, job_id)["asr"][0] in ("succeeded", "skipped")
    assert rows(storage, "SELECT COUNT(*) AS n FROM stage_artifacts WHERE video_id = ?", video_id)[0]["n"] == 0
    assert backends.log.loaded == []


def test_silence_gives_an_empty_transcript(worker: Worker, storage: PathResolver, backends: FakeBackends, add_audio_video: AddVideo) -> None:
    video_id, job_id = add_audio_video([(3.0, None)])
    worker.poll_once()
    assert artifact(storage, video_id, "vad_lid")["data"]["chunks"] == []
    assert artifact(storage, video_id, "asr_segments")["data"]["segments"] == []
    assert rows(storage, "SELECT primary_language FROM videos WHERE video_id = ?", video_id)[0]["primary_language"] is None
    assert backends.log.loaded == []  # nothing to detect: no model was loaded


def test_a_missing_model_fails_with_e_model_load(storage: PathResolver, add_audio_video: AddVideo, worker: Worker) -> None:
    worker.asr_backends = FakeBackends(missing=("asr.indicconformer-600m",))  # type: ignore[attr-defined]
    video_id, job_id = add_audio_video([(0.5, None), (4.0, 660), (0.5, None)])
    worker.poll_once()
    assert stages_of(storage, job_id)["asr"] == ("failed", "E_MODEL_LOAD")
    [job] = rows(storage, "SELECT status, error_code, error_message FROM jobs WHERE job_id = ?", job_id)
    assert job["status"] == "failed" and "wele setup models" in job["error_message"]
    assert worker.asr_backends.log.live == 0 and not asr_stages.handoff_active()  # type: ignore[attr-defined]


def test_out_of_memory_is_e_gpu_oom_and_halves_the_batch(storage: PathResolver, add_audio_video: AddVideo, worker: Worker) -> None:
    worker.asr_backends = FakeBackends(oom=True)  # type: ignore[attr-defined]
    video_id, job_id = add_audio_video([(0.5, None), (4.0, 440), (0.5, None)])
    worker.poll_once()
    assert stages_of(storage, job_id)["asr"] == ("failed", "E_GPU_OOM")
    [job] = rows(storage, "SELECT params FROM jobs WHERE job_id = ?", job_id)
    assert json.loads(job["params"])["batch_sizes"]["asr"] == 8
    assert worker.asr_backends.log.live == 0  # type: ignore[attr-defined]


def test_a_retry_after_a_lease_timeout_decodes_with_ctc(storage: PathResolver, add_audio_video: AddVideo, worker: Worker,
                                                       backends: FakeBackends) -> None:
    video_id, job_id = add_audio_video([(0.5, None), (4.0, 990), (0.5, None)], attempt=2)
    with closing(connect(storage.db_path)) as conn:
        conn.execute("INSERT INTO job_stages (stage_run_id, job_id, video_id, stage, attempt, status, error_code)"
                     " VALUES (?, ?, ?, 'asr', 1, 'failed', 'E_LEASE_TIMEOUT')", (str(uuid.uuid4()), job_id, video_id))
    worker.poll_once()
    assert [c[1] for c in backends.log.calls if c[0] == "indic"] == [("ml", "ctc")]


def test_a_script_mismatch_lowers_confidence_and_warns(storage: PathResolver, add_audio_video: AddVideo, worker: Worker,
                                                      backends: FakeBackends, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(TEXT, "ta", "नमस्ते सब को")  # Devanagari for a Tamil chunk
    video_id, job_id = add_audio_video([(0.5, None), (4.0, 660), (0.5, None)])
    worker.poll_once()
    [segment] = artifact(storage, video_id, "asr_segments")["data"]["segments"]
    assert segment["confidence"] == 0.2 and segment["script"] == "Deva"
    events = rows(storage, "SELECT level, data FROM job_events WHERE job_id = ? AND event_type = 'error'", job_id)
    assert any(e["level"] == "warning" and json.loads(e["data"])["code"] == "W_SCRIPT_MISMATCH" for e in events)


def test_long_speech_is_cut_into_chunks_of_at_most_15_s_and_batched_per_lease(storage: PathResolver, add_audio_video: AddVideo,
                                                                             worker: Worker, backends: FakeBackends,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asr_stages, "BATCH_AUDIO_S", 20.0)
    video_id, job_id = add_audio_video([(0.5, None), (40.0, 440), (0.5, None)])
    worker.poll_once()
    chunks = artifact(storage, video_id, "vad_lid")["data"]["chunks"]
    assert len(chunks) == 3 and all(c["end"] - c["start"] <= 15.0 + 1e-6 for c in chunks)
    detections = [c for c in backends.log.calls if c[0] == "detect"]
    assert len(detections) == 3
    granted = rows(storage, "SELECT purpose FROM gpu_lease_requests WHERE granted_at IS NOT NULL")
    assert sum(1 for r in granted if r["purpose"] == "language detection") == 3  # one lease per ~20 s of audio here


def test_a_waiting_request_makes_the_stage_unload_between_batches(storage: PathResolver, add_audio_video: AddVideo,
                                                                 worker: Worker, backends: FakeBackends,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asr_stages, "BATCH_AUDIO_S", 10.0)
    monkeypatch.setattr(asr_stages, "_someone_waiting", lambda ctx: True)
    video_id, job_id = add_audio_video([(0.5, None), (14.0, 440), (2.0, None), (14.0, 440), (0.5, None)])
    worker.poll_once()
    whisper_loads = [x for x in backends.log.loaded if x.startswith("whisper")]
    assert len(whisper_loads) == 4  # LID x2 and ASR x2: unloaded after every batch, no hand-over
    assert backends.log.live == 0 and not asr_stages.handoff_active()


def test_the_handoff_is_dropped_for_another_job_and_after_its_ttl() -> None:
    log = Log()
    asr_stages.handoff_put("job-a", "ref", FakeWhisper(log, "cuda", "float16"))
    assert asr_stages.handoff_take("job-b", "ref") is None and log.closed == ["whisper"]
    asr_stages.handoff_put("job-a", "ref", FakeWhisper(log, "cuda", "float16"), ttl_s=0.05)
    import time

    time.sleep(0.3)
    assert not asr_stages.handoff_active() and log.closed == ["whisper", "whisper"]


def test_an_out_of_memory_batch_frees_its_memory_before_the_stage_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """The E_GPU_OOM must not keep the original error as its context: that error's frames hold the batch's tensors,
    so PyTorch's cache could not be emptied and every later GPU stage of the worker ran out of memory too."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from wele.worker.stages import StageError

    class Held:
        def check(self) -> None:
            pass

    @contextmanager
    def lease(purpose: str) -> Any:
        yield Held()

    ctx = SimpleNamespace(check_job_lease=lambda: None, should_stop=lambda: False, gpu_lease=lease,
                          progress=lambda done, total: None,
                          worker=SimpleNamespace(gpu=SimpleNamespace(state=lambda: SimpleNamespace(waiting=0))))
    events: list[str] = []
    monkeypatch.setattr(asr_stages, "release_gpu_cache", lambda: events.append("released"))

    class Engine:
        def close(self) -> None:
            events.append("unloaded")

    def work(engine: Any, item: Any) -> None:
        big = bytearray(1024)  # stands in for the batch's tensors, alive in this frame
        raise RuntimeError(f"CUDA error: out of memory ({len(big)})")

    with pytest.raises(StageError) as raised:
        asr_stages.run_gpu_batches(ctx, "translation (pivot)", asr_stages.GpuSlot(Engine), [[1]], work)  # type: ignore[arg-type]
    assert raised.value.code == "E_GPU_OOM" and "out of memory" in raised.value.message
    assert raised.value.__context__ is None and raised.value.__cause__ is None
    assert events == ["unloaded", "released"]


def test_the_worker_caps_pytorch_once_a_model_is_on_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows lets CUDA spill into system RAM, so without a cap PyTorch's cache fragments far past the card's size."""
    import sys
    from types import SimpleNamespace

    from wele.worker import stages as worker_stages

    calls: list[float] = []
    state = {"initialized": False}
    cuda = SimpleNamespace(is_available=lambda: True, is_initialized=lambda: state["initialized"],
                           set_per_process_memory_fraction=calls.append)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(worker_stages, "_torch_capped", False)

    asr_stages.GpuSlot(lambda: "cpu-only engine").get()
    assert calls == []  # PyTorch has not touched the GPU: no CUDA context is created

    state["initialized"] = True
    asr_stages.GpuSlot(lambda: "gpu engine").get()
    asr_stages.GpuSlot(lambda: "another gpu engine").get()
    assert calls == [worker_stages.TORCH_VRAM_FRACTION] == [0.9]
