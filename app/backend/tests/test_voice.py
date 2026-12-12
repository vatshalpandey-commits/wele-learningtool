"""CPU voice transcription (WF-03 section 7) with fake engines; decoding with the real FFmpeg when installed."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
from test_asr_stages import SR, TEXT, FakeBackends  # the shared fakes
from test_stages import FFMPEG

from wele.asr.voice import ClipTooLong, NoSpeech, VoiceTranscriber, decode_clip, transcribe_voice


def tone(seconds: float, freq: int | None, lead: float = 0.5, tail: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    body = 0.5 * np.sin(2 * np.pi * freq * t) if freq else np.zeros(len(t))
    return np.concatenate([np.zeros(int(lead * SR)), body, np.zeros(int(tail * SR))]).astype(np.float32)


def test_an_english_question_uses_whisper_on_the_cpu() -> None:
    backends = FakeBackends()
    result = VoiceTranscriber(backends=backends).transcribe(tone(4, 440))
    assert result == {"text": "hello world", "language": "en", "script": "Latn", "duration_s": 5.0, "engine": "whisper"}
    assert backends.log.loaded == ["whisper:cpu:int8"]  # language detection and transcription share it
    assert ("whisper", ("en", 1, False)) in backends.log.calls  # beam 1, no word timings
    detected = [c for c in backends.log.calls if c[0] == "detect"]
    assert len(detected) == 1 and detected[0][1] == pytest.approx(4 + 0.4, abs=0.1)  # silence trimmed (padding kept)


def test_an_indian_language_uses_indicconformer_ctc_on_the_cpu() -> None:
    backends = FakeBackends()
    result = VoiceTranscriber(backends=backends).transcribe(tone(3, 660))
    assert (result["language"], result["engine"], result["script"], result["text"]) == ("ta", "indicconformer", "Taml", TEXT["ta"])
    assert ("indic", ("ta", "ctc")) in backends.log.calls
    assert "indic:cpu" in backends.log.loaded and not any(x.endswith("cuda") or ":cuda:" in x for x in backends.log.loaded)


def test_the_language_pin_skips_detection() -> None:
    backends = FakeBackends()
    result = VoiceTranscriber(backends=backends).transcribe(tone(3, 440), language_pin="ml")
    assert result["language"] == "ml" and result["engine"] == "indicconformer"
    assert backends.log.loaded == ["indic:cpu"] and not [c for c in backends.log.calls if c[0] == "detect"]


def test_models_stay_loaded_between_questions() -> None:
    backends = FakeBackends()
    transcriber = VoiceTranscriber(backends=backends)
    transcriber.transcribe(tone(2, 440))
    transcriber.transcribe(tone(2, 440))
    assert backends.log.loaded == ["whisper:cpu:int8"]
    transcriber.close()
    assert backends.log.live == 0


def test_silence_and_long_clips_are_refused() -> None:
    with pytest.raises(NoSpeech):
        VoiceTranscriber(backends=FakeBackends()).transcribe(np.zeros(SR * 5, dtype=np.float32))
    with pytest.raises(ClipTooLong):
        VoiceTranscriber(backends=FakeBackends()).transcribe(tone(31, 440))
    with pytest.raises(ValueError):
        VoiceTranscriber(backends=FakeBackends()).transcribe(tone(2, 440), language_pin="fr")


@pytest.mark.skipif(FFMPEG is None, reason="FFmpeg is not installed")
def test_a_browser_clip_is_decoded_in_memory(tmp_path) -> None:  # type: ignore[no-untyped-def]
    clip = tmp_path / "q.webm"
    subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
                    "-c:a", "libopus", str(clip)], check=True)
    audio = decode_clip(clip.read_bytes(), FFMPEG)
    assert audio.dtype == np.float32 and len(audio) / SR == pytest.approx(3.0, abs=0.1)
    backends = FakeBackends()
    result = transcribe_voice(clip.read_bytes(), transcriber=VoiceTranscriber(backends=backends, ffmpeg=FFMPEG))
    assert result["language"] == "en" and result["duration_s"] == pytest.approx(3.0, abs=0.1)
    from wele.asr.voice import ClipUnreadable

    with pytest.raises(ClipUnreadable):
        decode_clip(b"not audio at all", FFMPEG)


# ADR-0013: the voice Whisper model, the pin, and the detection probability ----------------------------

class Recording(FakeBackends):
    def __init__(self, *, probs: list[tuple[str, float]] | None = None) -> None:
        super().__init__()
        self.resolved: list[str] = []
        self.probs = probs

    def resolve(self, model_key: str):  # type: ignore[no-untyped-def]
        self.resolved.append(model_key)
        return super().resolve(model_key)

    def whisper(self, model, *, device, compute_type):  # type: ignore[no-untyped-def]
        engine = super().whisper(model, device=device, compute_type=compute_type)
        if self.probs is not None:
            engine.detect = lambda audio: list(self.probs)  # type: ignore[method-assign]
        return engine


def test_voice_uses_the_voice_whisper_model_not_large_v3() -> None:
    backends = Recording()
    VoiceTranscriber(backends=backends).transcribe(tone(3, 440))
    assert backends.resolved == ["asr.whisper-voice"]


def test_a_detected_language_comes_with_its_probability() -> None:
    outcome = VoiceTranscriber(backends=Recording()).transcribe_full(tone(3, 440))
    assert outcome.language_detected and outcome.language_probability == pytest.approx(0.8 / 0.83, abs=1e-3)
    assert outcome.auto_send_allowed and outcome.result["language"] == "en"


def test_an_unsure_detection_blocks_auto_send() -> None:
    backends = Recording(probs=[("en", 0.45), ("hi", 0.35), ("ta", 0.2)])
    outcome = VoiceTranscriber(backends=backends).transcribe_full(tone(3, 440))
    assert outcome.result["language"] == "en" and outcome.language_probability == pytest.approx(0.45)
    assert not outcome.auto_send_allowed


def test_a_pinned_language_is_not_detected_and_may_auto_send() -> None:
    backends = Recording()
    outcome = VoiceTranscriber(backends=backends).transcribe_full(tone(3, 440), language_pin="en")
    assert not outcome.language_detected and outcome.language_probability is None and outcome.auto_send_allowed
    assert not [c for c in backends.log.calls if c[0] == "detect"]
