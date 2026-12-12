"""The stage registry and the pipelines (WF-01, WF-06, SQLITE_METADATA_SCHEMA "Stages").

Stages register by name. Each later prompt registers the stages it builds::

    from wele.worker.stages import StageContext, stage

    @stage("probe")
    def probe(ctx: StageContext) -> None:
        ...

The worker looks a stage up by name when it reaches it in a job's pipeline. A stage that is not
registered yet fails the job, unless ``WELE_DEV_ALLOW_MISSING_STAGES=1``: then it is recorded as
``skipped`` and a warning event is emitted, so a video can move through the stages that exist.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

from wele.config import Settings
from wele.contracts import common
from wele.storage.artifacts import ArtifactStore
from wele.storage.paths import PathResolver
from wele.worker.gpu_lease import HeldLease

if TYPE_CHECKING:
    from wele.worker.runner import Worker

# The user-facing order of an ingest job (SQLITE_METADATA_SCHEMA "Stages and user-facing status").
# The I9 near-duplicate check runs inside frame_candidates. chaptering (I15) runs after the video is ready.
INGEST_STAGES: tuple[str, ...] = (
    "probe", "playback_proxy", "audio_extract", "frame_candidates", "frame_gating", "vad_lid", "asr", "ocr",
    "visual_description", "pivot_translation", "chunking", "embedding", "vector_upsert", "chaptering",
)

# Stages that load a model on the GPU take the GPU lease for each batch. playback_proxy only uses NVENC,
# which does not compete for VRAM, so it does not.
GPU_STAGES: frozenset[str] = frozenset({
    "vad_lid", "asr", "ocr", "visual_description", "pivot_translation", "embedding", "chaptering",
    "translate_transcript", "bundle_import",
})

# Single-stage jobs. rerun_stage starts anywhere in the ingest pipeline; reindex rebuilds the vectors;
# storage_reclaim has no stage in the contract.
_FIXED_PIPELINES: dict[str, tuple[str, ...]] = {
    "youtube_fetch": ("download",),
    "reindex": ("embedding", "vector_upsert"),
    "translate_transcript": ("translate_transcript",),
    "bundle_export": ("bundle_export",),
    "bundle_import": ("bundle_import",),
    "model_setup": ("model_download",),
    "backup": ("backup",),
    "storage_reclaim": (),
}


def valid_stage_names() -> tuple[str, ...]:
    return tuple(get_args(common.Stage.__value__))  # the stage enum of common.schema.json


def pipeline_for(job_type: str, from_stage: str | None = None) -> list[str]:
    """The stages a job runs, in order, starting at ``from_stage`` (a retry or a re-run)."""
    if job_type in ("ingest", "rerun_stage"):
        stages = list(INGEST_STAGES)
    elif job_type in _FIXED_PIPELINES:
        stages = list(_FIXED_PIPELINES[job_type])
    else:
        raise ValueError(f"Unknown job type {job_type!r}")
    if from_stage is None:
        return stages
    if from_stage not in stages:
        raise ValueError(f"A {job_type} job cannot start at stage {from_stage!r} (stages: {', '.join(stages)})")
    return stages[stages.index(from_stage):]


class StageError(Exception):
    """Raise from a stage to fail the job with an error code from the SQLite schema's error table."""

    def __init__(self, code: str, message: str, *, retryable: bool | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable


# PyTorch may reserve at most this share of the GPU's memory in the worker. Windows' CUDA driver lets allocations spill
# into system RAM when the card is full ("sysmem fallback"), so without a cap PyTorch's caching allocator never hits
# the limit that makes it free its cached blocks: an IndicTrans2 beam search whose cache grows one token per step
# then fragments it until it holds 28 GB for 7 GB of tensors, and fails. With the cap it reuses its blocks (11 GB).
TORCH_VRAM_FRACTION = 0.9
_torch_capped = False


def cap_torch_gpu_memory(fraction: float = TORCH_VRAM_FRACTION) -> None:
    """Apply :data:`TORCH_VRAM_FRACTION` once PyTorch is using the GPU. Does nothing before that, so a stage that
    never touches PyTorch (or a test with fake engines) does not create a CUDA context."""
    global _torch_capped
    import sys

    torch = sys.modules.get("torch")
    if _torch_capped or torch is None:
        return
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.set_per_process_memory_fraction(fraction)
            _torch_capped = True
    except Exception:
        pass


def release_gpu_cache() -> None:
    """Hand the memory PyTorch keeps cached back to the GPU. After an out-of-memory error that cache can hold
    almost all of the VRAM, which Whisper (CTranslate2) and IndicConformer (ONNX Runtime) cannot use, so every
    later GPU stage would fail too. Does nothing when PyTorch was never imported."""
    import gc
    import sys

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except Exception:
        pass


class StopRequested(Exception):
    """Raise from a stage, at a batch boundary, after ``ctx.should_stop()`` turned true. The job is put
    back in the queue and resumes at this stage the next time the worker runs."""


class AwaitingInput(Exception):
    """Raise from a stage to pause the job for a user decision (I9). The stage counts as succeeded; the job moves
    to ``awaiting_input`` without a lease, resumes at ``next_stage`` once the API puts it back in the queue, and
    ``params`` is merged into the job's params. ``events`` are ``(event_type, message, data)`` to emit."""

    def __init__(self, next_stage: str, params: dict[str, Any], events: list[tuple[str, str, dict[str, Any]]], message: str) -> None:
        super().__init__(message)
        self.next_stage, self.params, self.events, self.message = next_stage, params, events, message


class JobLeaseLost(Exception):
    """The job's lease was taken over or expired (another worker owns the job now). Stop at once."""


class JobCancelled(JobLeaseLost):
    """The user cancelled the job. Raised at a batch boundary by ``ctx.check_job_lease()``: stop, discard partial output."""


@dataclass
class StageContext:
    """What a stage gets: the job, the configuration, and the few things every stage needs."""

    settings: Settings
    resolver: PathResolver
    job: dict[str, Any]
    stage: str
    attempt: int
    worker: Worker
    _last_progress: float = field(default=0.0, repr=False)
    _tmp_paths: list[Path] = field(default_factory=list, repr=False)
    _batch_used: int | None = field(default=None, repr=False)

    @property
    def artifacts(self) -> ArtifactStore:
        return ArtifactStore(self.resolver)

    def tmp_path(self, suffix: str = ".part") -> Path:
        """A fresh file name in ``tmp/``. Write the output there, then rename it into place; if the stage fails or
        the job is cancelled the worker deletes what was left (partial outputs are discarded)."""
        path = self.resolver.new_tmp_path(suffix)
        self._tmp_paths.append(path)
        return path

    def batch_size(self, default: int) -> int:
        """The batch size for this stage: ``default``, or a smaller one stored after an out-of-memory failure (WF-06 section 3)."""
        stored = json.loads(self.job.get("params") or "{}").get("batch_sizes", {}).get(self.stage)
        self._batch_used = int(stored) if stored else default
        return self._batch_used

    def update_video(self, **columns: Any) -> None:
        """Set columns of this job's video (probe results, paths)."""
        self.worker.update_video(self.job, **columns)

    @property
    def video_id(self) -> str | None:
        return self.job["video_id"]

    @property
    def job_id(self) -> str:
        return self.job["job_id"]

    def emit(self, event_type: str, message: str, *, level: str = "info", data: dict[str, Any] | None = None) -> None:
        self.worker.emit(self.job, event_type, message, level=level, stage=self.stage, data=data)

    def should_stop(self) -> bool:
        """True once the worker was asked to shut down. Check at every batch boundary; then raise StopRequested."""
        return self.worker.stop_requested

    def check_job_lease(self) -> None:
        """Raises :class:`JobLeaseLost` if this worker no longer owns the job."""
        self.worker.check_job_lease(self.job_id)

    def progress(self, done: int, total: int) -> None:
        """Record ``items_done / items_total`` for the stage and emit ``stage_progress`` (at most once a second)."""
        self.worker.record_progress(self, done, total)

    @contextmanager
    def gpu_lease(self, purpose: str) -> Iterator[HeldLease]:
        """Hold the GPU lease for one batch (WF-06 section 4). Emits ``lease_waiting``/``lease_acquired``,
        counts the time waited in ``job_stages.lease_wait_ms``, and renews the lease in the background.
        Call ``held.check()`` before each batch: it raises ``LeaseLost`` if the lease was lost."""
        started = time.monotonic()
        waiting = False

        def on_waiting() -> None:
            nonlocal waiting
            waiting = True
            self.emit("lease_waiting", f"Waiting for the GPU ({purpose})", data={"purpose": purpose})

        with self.worker.gpu.hold(
            purpose, timeout_s=self.settings.gpu_lease_timeout_worker_s, on_waiting=on_waiting
        ) as held:
            if waiting:  # only a real wait counts; an immediate grant is not "time spent waiting"
                waited_ms = int((time.monotonic() - started) * 1000)
                self.worker.add_lease_wait(self, waited_ms)
                self.emit("lease_acquired", f"Got the GPU ({purpose})", data={"purpose": purpose, "waited_ms": waited_ms})
            yield held


StageFn = Callable[[StageContext], None]


@dataclass(frozen=True)
class RegisteredStage:
    name: str
    run: StageFn
    gpu: bool
    # Reuse (WF-06 section 2): True, or the artifact_id, when this stage's output already exists and is not stale.
    reuse: Callable[[StageContext], str | bool | None] | None = None


class StageRegistry:
    def __init__(self) -> None:
        self._stages: dict[str, RegisteredStage] = {}

    def register(self, name: str, run: StageFn | None = None, *, gpu: bool | None = None,
                 reuse: Callable[[StageContext], str | bool | None] | None = None) -> Any:
        """``registry.register("asr", fn)`` or as a decorator: ``@registry.register("asr")``."""
        if name not in valid_stage_names():
            raise ValueError(f"{name!r} is not a stage of the contract. Stages: {', '.join(valid_stage_names())}")

        def add(fn: StageFn) -> StageFn:
            if name in self._stages:
                raise ValueError(f"Stage {name!r} is already registered")
            self._stages[name] = RegisteredStage(name, fn, name in GPU_STAGES if gpu is None else gpu, reuse)
            return fn

        return add(run) if run is not None else add

    def get(self, name: str) -> RegisteredStage | None:
        return self._stages.get(name)

    def names(self) -> list[str]:
        return sorted(self._stages)

    def unregister(self, name: str) -> None:
        """For tests."""
        self._stages.pop(name, None)

    def __contains__(self, name: object) -> bool:
        return name in self._stages


DEFAULT_REGISTRY = StageRegistry()


def stage(name: str, *, gpu: bool | None = None, reuse: Callable[[StageContext], str | bool | None] | None = None) -> Any:
    """Register a stage in the default registry: ``@stage("probe")``."""
    return DEFAULT_REGISTRY.register(name, gpu=gpu, reuse=reuse)
