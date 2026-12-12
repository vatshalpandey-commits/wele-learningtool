"""Model adapters for M3: Silero VAD, faster-whisper large-v3 and IndicConformer-600M.

Everything here loads from the local cache only (``local_files_only``; the offline guard also sets
``HF_HUB_OFFLINE``). A model that is not in the cache raises :class:`ModelMissing`, which the stages turn
into ``E_MODEL_LOAD`` with the fix ``wele setup models``. Models are never downloaded at runtime.

The stages talk to :class:`AsrBackends`, so the tests can swap in fakes (``worker.asr_backends``).
Heavy imports (torch, faster_whisper, transformers) happen inside the functions that need them.
"""

from __future__ import annotations

import gc
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from wele.asr.chunking import FRAME_SAMPLES, SAMPLE_RATE
from wele.asr.guards import RawSegment
from wele.registry import effective_model_id, get_spec, model_ref

log = logging.getLogger("wele.asr")

WHISPER_KEY = "asr.whisper-large-v3"
LID_KEY = "lid.whisper-large-v3"
INDIC_KEY = "asr.indicconformer-600m"
VOICE_KEY = "asr.whisper-voice"  # voice questions on the CPU (ADR-0013)
VAD_KEY = "vad.silero"


class ModelMissing(Exception):
    """The model's files are not in the local cache (or cannot be loaded)."""


class GpuOutOfMemory(Exception):
    pass


def is_oom(error: BaseException) -> bool:
    text = f"{type(error).__name__}: {error}".lower()
    return "out of memory" in text or "outofmemory" in text or "cuda_error_out_of_memory" in text


@dataclass(frozen=True)
class ResolvedModel:
    model_key: str
    model_id: str
    path: Path
    revision: str

    @property
    def ref(self) -> str:
        return model_ref(self.model_key, self.revision)


def resolve_local(model_key: str, settings: Any = None) -> ResolvedModel:
    """Where the model's files are in the Hugging Face cache, and which revision. Never downloads."""
    spec = get_spec(model_key)
    model_id = effective_model_id(spec, settings)
    local = Path(model_id)
    if local.is_dir():  # a folder given in WELE_MODEL_* (a bake-off candidate)
        import hashlib

        return ResolvedModel(model_key, model_id, local, "local" + hashlib.sha256(str(local.resolve()).encode()).hexdigest()[:12])
    try:
        import huggingface_hub

        path = huggingface_hub.snapshot_download(model_id, local_files_only=True,
                                                 ignore_patterns=list(spec.hf_ignore_patterns) or None)
    except Exception as error:
        raise ModelMissing(f"{model_id} is not in the local model cache ({type(error).__name__}). "
                           "Run `wele setup models`.") from None
    return ResolvedModel(model_key, model_id, Path(path), Path(path).name)


def silero_version() -> str:
    from importlib.metadata import version

    return version("silero-vad")


def vad_model_ref() -> str:
    return model_ref(VAD_KEY, "silero" + silero_version().replace(".", ""))


# Engines ------------------------------------------------------------------------------------------------

class VadEngine(Protocol):
    def frame_probs(self, audio: np.ndarray) -> list[float]: ...
    def reset(self) -> None: ...


class WhisperEngine(Protocol):
    def detect(self, audio: np.ndarray) -> list[tuple[str, float]]: ...
    def transcribe(self, audio: np.ndarray, *, language: str, beam_size: int, word_timestamps: bool) -> list[RawSegment]: ...
    def close(self) -> None: ...


class IndicEngine(Protocol):
    def transcribe(self, audio: np.ndarray, *, language: str, decoder: str) -> str: ...
    def close(self) -> None: ...


class AsrBackends(Protocol):
    def vad(self) -> VadEngine: ...
    def resolve(self, model_key: str) -> ResolvedModel: ...
    def whisper(self, model: ResolvedModel, *, device: str, compute_type: str) -> WhisperEngine: ...
    def indic(self, model: ResolvedModel, *, device: str) -> IndicEngine: ...


class SileroVad:
    """Silero VAD on the CPU (ONNX, CPU provider only: VAD never touches the GPU)."""

    def __init__(self) -> None:
        from silero_vad.utils_vad import OnnxWrapper

        path = resources.files("silero_vad.data").joinpath("silero_vad.onnx")
        with resources.as_file(path) as onnx_path:
            self._model = OnnxWrapper(str(onnx_path), force_onnx_cpu=True)

    def reset(self) -> None:
        self._model.reset_states()

    def frame_probs(self, audio: np.ndarray) -> list[float]:
        """One speech probability per 512-sample window; the model state carries over between calls."""
        import torch

        out: list[float] = []
        whole = len(audio) - len(audio) % FRAME_SAMPLES
        with torch.no_grad():
            for i in range(0, whole, FRAME_SAMPLES):
                out.append(float(self._model(torch.from_numpy(audio[i:i + FRAME_SAMPLES]), SAMPLE_RATE).item()))
            if whole < len(audio):  # the last partial window, padded with silence
                tail = np.zeros(FRAME_SAMPLES, dtype=np.float32)
                tail[: len(audio) - whole] = audio[whole:]
                out.append(float(self._model(torch.from_numpy(tail), SAMPLE_RATE).item()))
        return out


class FasterWhisper:
    def __init__(self, model: ResolvedModel, *, device: str, compute_type: str, cpu_threads: int = 0) -> None:
        if device.startswith("cuda"):
            # CTranslate2 finds cuBLAS (cublas64_12.dll) only through PyTorch's DLL folder, which importing torch adds to
            # the search path. An ingest imports torch for the voice detector first; a job re-run from `asr` in a fresh
            # worker did not, and failed with "Library cublas64_12.dll is not found or cannot be loaded" (2026-12-01).
            import torch  # noqa: F401
        import ctranslate2
        from faster_whisper import WhisperModel

        ctranslate2.set_log_level(logging.WARNING)  # its allocator notice goes to stdout otherwise
        try:
            self._model = WhisperModel(str(model.path), device=device, compute_type=compute_type,
                                       local_files_only=True, cpu_threads=cpu_threads)
        except Exception as error:
            if is_oom(error):
                raise GpuOutOfMemory(str(error)) from None
            raise ModelMissing(f"Whisper could not be loaded from {model.model_id}: {type(error).__name__}: {error}"[:300]) from None

    def detect(self, audio: np.ndarray) -> list[tuple[str, float]]:
        _, _, probs = self._model.detect_language(audio=audio)
        return [(str(lang), float(p)) for lang, p in probs]

    def transcribe(self, audio: np.ndarray, *, language: str, beam_size: int, word_timestamps: bool) -> list[RawSegment]:
        segments, _info = self._model.transcribe(
            audio, language=language, beam_size=beam_size, condition_on_previous_text=False,
            word_timestamps=word_timestamps, vad_filter=False,
        )
        out: list[RawSegment] = []
        for s in segments:  # a generator: decoding happens here
            words = None
            if word_timestamps:
                words = [{"w": w.word.strip(), "start": float(w.start), "end": float(w.end)} for w in (s.words or [])]
            out.append(RawSegment(float(s.start), float(s.end), s.text, language, "whisper",
                                  avg_logprob=float(s.avg_logprob), no_speech_prob=float(s.no_speech_prob), words=words))
        return out

    def close(self) -> None:
        model = getattr(self, "_model", None)
        if model is not None:
            try:
                model.model.unload_model()
            except Exception:
                pass
            del self._model
        gc.collect()


_cuda_switch = threading.Lock()


def _load_remote_module(path: Path) -> Any:
    """IndicConformer's own code (``model_onnx.py`` in the snapshot): what ``trust_remote_code`` would run.
    Imported straight from the local snapshot, because its ``from_pretrained`` always calls ``snapshot_download``."""
    import importlib.util
    import sys

    name = f"wele_indicconformer_{abs(hash(str(path)))}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path / "model_onnx.py")
    if spec is None or spec.loader is None:
        raise ModelMissing(f"{path} has no model_onnx.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


class IndicConformer:
    """ai4bharat/indic-conformer-600m-multilingual (ONNX build) from the local snapshot.

    The model is called as ``model(wav, language, decoder)`` with a (1, samples) float tensor at 16 kHz and
    ``decoder`` in ``ctc`` / ``rnnt``; the result is the text. Its code puts itself on CUDA whenever CUDA exists,
    so for ``device="cpu"`` CUDA is hidden while it loads: a CPU voice question must not touch the GPU."""

    def __init__(self, model: ResolvedModel, *, device: str) -> None:
        try:
            import torch

            self._torch = torch
            self._device = device
            module = _load_remote_module(model.path)
            config = module.IndicASRConfig(ts_folder=str(model.path), FRAME_DURATION_MS=0.08)
            with _cuda_switch:
                real = torch.cuda.is_available
                if device == "cpu":
                    torch.cuda.is_available = lambda: False  # type: ignore[assignment]
                try:
                    self._model = module.IndicASRModel(config)
                finally:
                    torch.cuda.is_available = real  # type: ignore[assignment]
            if hasattr(self._model, "eval"):
                self._model.eval()
        except ModelMissing:
            raise
        except Exception as error:
            if is_oom(error):
                raise GpuOutOfMemory(str(error)) from None
            raise ModelMissing(f"IndicConformer could not be loaded from {model.model_id}: {type(error).__name__}: {error}"[:300]) from None

    def transcribe(self, audio: np.ndarray, *, language: str, decoder: str) -> str:
        torch = self._torch
        wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)  # the model moves it to its device
        with torch.inference_mode():
            result = self._model(wav, language, decoder)
        if isinstance(result, (list, tuple)):
            result = result[0] if result else ""
        return str(result or "")

    def close(self) -> None:
        if hasattr(self, "_model"):
            del self._model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class DefaultBackends:
    def __init__(self, settings: Any = None) -> None:
        self.settings = settings

    def vad(self) -> VadEngine:
        return SileroVad()

    def resolve(self, model_key: str) -> ResolvedModel:
        return resolve_local(model_key, self.settings)

    def whisper(self, model: ResolvedModel, *, device: str, compute_type: str) -> WhisperEngine:
        return FasterWhisper(model, device=device, compute_type=compute_type)

    def indic(self, model: ResolvedModel, *, device: str) -> IndicEngine:
        return IndicConformer(model, device=device)


def gpu_device() -> str:
    return "cuda"


def batched_by_duration(items: Sequence[Any], seconds: float, duration: Any) -> list[list[Any]]:
    """Consecutive groups of items whose durations add up to about ``seconds`` (at least one item each)."""
    groups: list[list[Any]] = []
    current: list[Any] = []
    total = 0.0
    for item in items:
        d = float(duration(item))
        if current and total + d > seconds:
            groups.append(current)
            current, total = [], 0.0
        current.append(item)
        total += d
    if current:
        groups.append(current)
    return groups
