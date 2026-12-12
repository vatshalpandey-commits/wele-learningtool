"""Voice questions on the CPU (WF-03 section 7, M8, AC-11); ``POST /voice-questions`` is in :mod:`wele.api.voice_routes`.

1. Decode the clip (Opus/WebM from the browser) to 16 kHz mono with FFmpeg, in memory.
2. Trim leading and trailing silence with Silero VAD. No speech -> :class:`NoSpeech` (``E_NO_SPEECH``).
3. The language is the question panel's pin (detection is skipped), else the language probabilities of the
   voice Whisper model ``asr.whisper-voice`` (CPU, int8) limited to en/hi/ta/ml (ADR-0013).
4. ``en``: ``asr.whisper-voice`` on the CPU (int8, beam 1). ``hi``/``ta``/``ml``: IndicConformer on the CPU (CTC).
5. The detected language's probability comes back with the result: auto-send is skipped below 0.6.

Nothing here touches the GPU. The CPU models are loaded on first use and unloaded after ten minutes idle
(:class:`wele.cpu_models.IdleModel`); the clip is never written to disk.
"""

from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from wele.asr import lid
from wele.asr.chunking import SAMPLE_RATE, VadParams, speech_regions
from wele.asr.engines import INDIC_KEY, VAD_KEY, VOICE_KEY, AsrBackends, DefaultBackends
from wele.asr.guards import has_repetition, segment_script
from wele.contracts.validate import validate
from wele.cpu_models import IDLE_UNLOAD_S, CpuModelRegistry, IdleModel

MAX_CLIP_S = 30.0
CPU_COMPUTE_TYPE = "int8"
TRIM_PAD_S = 0.2

AUTO_SEND_MIN_PROBABILITY = 0.6  # ADR-0013: below this a detected language needs the user's confirmation


@dataclass(frozen=True)
class VoiceOutcome:
    """The ``VoiceQuestionResult`` plus what the confirm step needs but the contract does not carry."""

    result: dict[str, Any]
    language_detected: bool  # False when the pin chose the language
    language_probability: float | None  # the detected language's probability (renormalized over en/hi/ta/ml)

    @property
    def auto_send_allowed(self) -> bool:
        return not self.language_detected or (self.language_probability or 0.0) >= AUTO_SEND_MIN_PROBABILITY


class VoiceError(Exception):
    code = "E_INTERNAL"


class NoSpeech(VoiceError):
    code = "E_NO_SPEECH"


class ClipTooLong(VoiceError):
    code = "E_PAYLOAD_TOO_LARGE"


class ClipUnreadable(VoiceError):
    code = "E_UNSUPPORTED_FILE"


def decode_clip(data: bytes, ffmpeg: Path | str, *, timeout_s: float = 20.0) -> np.ndarray:
    """Any audio FFmpeg can read -> float32 16 kHz mono samples, through pipes (nothing on disk)."""
    args = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "pipe", "-i", "pipe:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-f", "f32le", "pipe:1"]
    try:
        done = subprocess.run(args, input=data, capture_output=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ClipUnreadable(f"The clip could not be decoded: {type(error).__name__}") from None
    if done.returncode != 0 or not done.stdout:
        raise ClipUnreadable("The clip could not be decoded: " + done.stderr.decode("utf-8", "replace").strip()[-200:])
    return np.frombuffer(done.stdout, dtype=np.float32).copy()


def trim_silence(audio: np.ndarray, probs: list[float], params: VadParams = VadParams()) -> np.ndarray:
    """From the first speech region to the end of the last one (VAD padding included)."""
    regions = speech_regions(probs, params, total_s=len(audio) / SAMPLE_RATE)
    if not regions:
        raise NoSpeech("No speech was detected in the clip")
    start = int(regions[0].start * SAMPLE_RATE)
    end = int(regions[-1].end * SAMPLE_RATE)
    return audio[start:end]


class VoiceTranscriber:
    """Holds the CPU models between questions. Thread-safe: one question is transcribed at a time."""

    def __init__(self, settings: Any = None, backends: AsrBackends | None = None, *, ffmpeg: Path | str | None = None,
                 registry: CpuModelRegistry | None = None, idle_s: float = IDLE_UNLOAD_S) -> None:
        self.settings = settings
        self.backends = backends or DefaultBackends(settings)
        self.ffmpeg = ffmpeg
        # Each CPU model loads on first use and unloads after ``idle_s`` without use (WF-04 section 10).
        self._whisper = IdleModel(VOICE_KEY, lambda: self.backends.whisper(
            self.backends.resolve(VOICE_KEY), device="cpu", compute_type=CPU_COMPUTE_TYPE), idle_s, registry)
        self._indic = IdleModel(INDIC_KEY, lambda: self.backends.indic(self.backends.resolve(INDIC_KEY), device="cpu"),
                                idle_s, registry)
        self._vad = IdleModel(VAD_KEY, self.backends.vad, idle_s, registry)
        self._lock = threading.Lock()

    def _get_whisper(self) -> Any:
        return self._whisper.get()

    def _get_indic(self) -> Any:
        return self._indic.get()

    def _get_vad(self) -> Any:
        return self._vad.get()

    def warm_up(self, *, indic: bool = True) -> None:
        """Load the CPU models now, so the first question is fast."""
        with self._lock:
            self._get_vad()
            self._get_whisper()
            if indic:
                self._get_indic()

    def close(self) -> None:
        with self._lock:
            for holder in (self._whisper, self._indic, self._vad):
                holder.unload()

    def transcribe(self, clip: bytes | np.ndarray, *, language_pin: str | None = None) -> dict[str, Any]:
        """A ``VoiceQuestionResult``. Raises :class:`NoSpeech`, :class:`ClipTooLong` or :class:`ClipUnreadable`."""
        return self.transcribe_full(clip, language_pin=language_pin).result

    def transcribe_full(self, clip: bytes | np.ndarray, *, language_pin: str | None = None) -> VoiceOutcome:
        """:meth:`transcribe`, plus whether the language was detected and with what probability."""
        if language_pin is not None and language_pin not in lid.LANGUAGES:
            raise ValueError(f"language_pin must be one of {', '.join(lid.LANGUAGES)}")
        if isinstance(clip, (bytes, bytearray)):
            if self.ffmpeg is None:
                raise ClipUnreadable("FFmpeg is not configured")
            audio = decode_clip(bytes(clip), self.ffmpeg)
        else:
            audio = np.ascontiguousarray(clip, dtype=np.float32)
        duration = len(audio) / SAMPLE_RATE
        if duration > MAX_CLIP_S + 0.5:  # a little slack for the container's rounding
            raise ClipTooLong(f"The clip is {duration:.1f} s long; at most {MAX_CLIP_S:g} s is allowed")
        with self._lock:
            vad = self._get_vad()
            vad.reset()
            params = VadParams.from_settings(self.settings) if self.settings is not None else VadParams()
            speech = trim_silence(audio, vad.frame_probs(audio), params)
            probability: float | None = None
            if language_pin:
                language = language_pin  # the pin skips detection (ADR-0013)
            else:
                probs = lid.renormalize(self._get_whisper().detect(speech))
                language = max(lid.LANGUAGES, key=lambda k: probs[k])
                probability = round(probs[language], 4)
            if language == "en":
                segments = self._get_whisper().transcribe(speech, language="en", beam_size=1, word_timestamps=False)
                text, engine = " ".join(s.text.strip() for s in segments), "whisper"
            else:
                text, engine = self._get_indic().transcribe(speech, language=language, decoder="ctc"), "indicconformer"
        text = " ".join(text.split())
        if not text or has_repetition(text):
            raise NoSpeech("No words were recognised in the clip")
        result = {"text": text, "language": language, "script": segment_script(language, text),
                  "duration_s": round(min(duration, MAX_CLIP_S), 3), "engine": engine}
        validate("api.schema.json", "VoiceQuestionResult", result)
        return VoiceOutcome(result, language_pin is None, probability)


def transcribe_voice(clip: bytes | np.ndarray, *, language_pin: str | None = None,
                     transcriber: VoiceTranscriber | None = None, settings: Any = None) -> dict[str, Any]:
    """One-shot helper around :class:`VoiceTranscriber` (WF-03 section 7)."""
    owner = transcriber or VoiceTranscriber(settings, ffmpeg=getattr(settings, "ffmpeg_path", None))
    return owner.transcribe(clip, language_pin=language_pin)


__all__ = ["VoiceTranscriber", "transcribe_voice", "decode_clip", "trim_silence", "NoSpeech", "ClipTooLong",
           "ClipUnreadable", "VoiceOutcome", "AUTO_SEND_MIN_PROBABILITY"]
