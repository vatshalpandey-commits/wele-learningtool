"""``POST /voice-questions`` (WF-03 section 7) with fake ASR engines and the real FFmpeg for decoding:
limits, formats, errors, the clip never touching the disk, and the CPU model lifecycle shown by ``/health``."""

from __future__ import annotations

import io
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_asr_stages import SR, TEXT, FakeBackends
from test_stages import FFMPEG

from wele.api.voice_routes import MAX_CLIP_BYTES, clip_kind, parse_multipart
from wele.asr.voice import VoiceTranscriber
from wele.contracts.validate import validate

pytestmark = pytest.mark.skipif(FFMPEG is None, reason="FFmpeg is not installed")
URL = "/api/v1/voice-questions"


def wav_bytes(seconds: float, freq: int | None, lead: float = 0.4) -> bytes:
    t = np.arange(int(seconds * SR)) / SR
    body = 0.5 * np.sin(2 * np.pi * freq * t) if freq else np.zeros(len(t))
    samples = (np.concatenate([np.zeros(int(lead * SR)), body, np.zeros(int(lead * SR))]) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(samples.tobytes())
    return buffer.getvalue()


@pytest.fixture
def backends() -> FakeBackends:
    return FakeBackends()


@pytest.fixture
def client(api_client: TestClient, backends: FakeBackends) -> TestClient:
    state = api_client.app.state.wele  # type: ignore[attr-defined]
    state.settings = state.settings.model_copy(update={"ffmpeg_path": FFMPEG})
    state.voice_backends = backends
    return api_client


def post(client: TestClient, data: bytes, pin: str | None = None, name: str = "question.wav", ctype: str = "audio/wav") -> Any:
    form = {"language_pin": pin} if pin is not None else None
    return client.post(URL, files={"audio": (name, data, ctype)}, data=form)


def test_a_spoken_english_question_is_transcribed(client: TestClient, backends: FakeBackends) -> None:
    response = post(client, wav_bytes(3, 440))
    assert response.status_code == 200, response.text
    body = response.json()
    validate("api.schema.json", "VoiceQuestionResult", body)
    assert (body["text"], body["language"], body["engine"], body["script"]) == ("hello world", "en", "whisper", "Latn")
    assert body["duration_s"] == pytest.approx(3.8, abs=0.1)
    assert backends.log.loaded == ["whisper:cpu:int8"]  # on the CPU


def test_a_spoken_hindi_question_uses_indicconformer(client: TestClient) -> None:
    body = post(client, wav_bytes(3, 880)).json()
    assert (body["language"], body["engine"], body["script"], body["text"]) == ("hi", "indicconformer", "Deva", TEXT["hi"])
    assert post(client, wav_bytes(3, 440), pin="ml").json()["language"] == "ml"  # the pin skips detection
    assert post(client, wav_bytes(3, 440), pin="auto").json()["language"] == "en"


def test_the_detected_languages_probability_comes_in_a_header(client: TestClient) -> None:
    detected = post(client, wav_bytes(3, 880))  # no pin: the language is detected
    probability = float(detected.headers["x-wele-language-probability"])
    assert 0.0 < probability <= 1.0
    assert "x-wele-language-probability" not in post(client, wav_bytes(3, 880), pin="hi").headers  # a pin: nothing was detected


def test_silence_has_no_speech(client: TestClient) -> None:
    response = post(client, wav_bytes(3, None))
    assert response.status_code == 422 and response.json()["error"]["code"] == "E_NO_SPEECH"


def test_the_limits_are_enforced(client: TestClient) -> None:
    too_long = post(client, wav_bytes(31, 440))  # about 1 MB, but over 30 s
    assert too_long.status_code == 413 and too_long.json()["error"]["code"] == "E_PAYLOAD_TOO_LARGE"
    huge = post(client, b"RIFF" + b"\0" * 4 + b"WAVE" + b"\0" * MAX_CLIP_BYTES)
    assert huge.status_code == 413 and huge.json()["error"]["code"] == "E_PAYLOAD_TOO_LARGE"
    way_over = post(client, b"\0" * (MAX_CLIP_BYTES * 2))
    assert way_over.status_code == 413
    exactly = wav_bytes(1, 440)
    assert post(client, exactly).status_code == 200


def test_only_webm_and_wav_are_accepted(client: TestClient) -> None:
    for data, name, ctype in ((b"ID3\x03\0\0\0\0\0\0" + b"\0" * 100, "q.mp3", "audio/mpeg"), (b"just text", "q.txt", "text/plain"),
                              (b"OggS" + b"\0" * 100, "q.ogg", "audio/ogg")):
        response = post(client, data, name=name, ctype=ctype)
        assert response.status_code == 415 and response.json()["error"]["code"] == "E_UNSUPPORTED_FILE"
    broken = post(client, b"RIFF\0\0\0\0WAVEjunk", ctype="audio/wav")  # the header says WAV, FFmpeg cannot read it
    assert broken.status_code == 415
    assert clip_kind(b"\x1a\x45\xdf\xa3rest") == "webm"


def test_bad_requests_are_validation_errors(client: TestClient) -> None:
    assert client.post(URL, data={"language_pin": "hi"}, files={"other": ("x", b"x")}).status_code == 422
    assert client.post(URL, json={"audio": "x"}).status_code == 422
    bad_pin = post(client, wav_bytes(2, 440), pin="fr")
    assert bad_pin.status_code == 422 and bad_pin.json()["error"]["code"] == "E_VALIDATION"
    assert client.post(URL, content=b"", headers={"content-type": "multipart/form-data; boundary=x"}).status_code == 422


def test_a_webm_opus_clip_from_the_browser(client: TestClient, tmp_path: Path) -> None:
    import subprocess

    clip = tmp_path / "q.webm"
    subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=48000:duration=3", "-c:a", "libopus", str(clip)], check=True)
    response = post(client, clip.read_bytes(), name="q.webm", ctype="audio/webm")
    assert response.status_code == 200 and response.json()["language"] == "en"


def test_the_clip_is_never_written_to_disk(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the voice endpoint tried to create a temporary file")

    for name in ("SpooledTemporaryFile", "NamedTemporaryFile", "TemporaryFile", "mkstemp", "mkdtemp"):
        monkeypatch.setattr(tempfile, name, refuse)
    root = client.app.state.wele.settings.data_root  # type: ignore[attr-defined]
    before = sorted(p for p in Path(root).rglob("*"))
    assert post(client, wav_bytes(5, 440)).status_code == 200  # larger than Starlette's 1 MB spool? no: also test below
    assert post(client, wav_bytes(29, 440)).status_code == 200  # about 0.9 MB, and 5 s of padding below
    assert sorted(p for p in Path(root).rglob("*")) == before


def test_health_lists_loaded_cpu_models(client: TestClient, backends: FakeBackends) -> None:
    assert client.get("/api/v1/health").json()["loaded_cpu_models"] == []
    assert post(client, wav_bytes(3, 880)).status_code == 200
    loaded = client.get("/api/v1/health").json()["loaded_cpu_models"]
    assert loaded == ["asr.indicconformer-600m", "asr.whisper-voice", "vad.silero"]
    assert backends.log.live == 2  # Whisper (language detection) and IndicConformer


def test_idle_cpu_models_unload_and_load_again(client: TestClient, backends: FakeBackends) -> None:
    state = client.app.state.wele  # type: ignore[attr-defined]
    state.voice = VoiceTranscriber(state.settings, backends, ffmpeg=FFMPEG, registry=state.cpu_models, idle_s=0.3)
    assert post(client, wav_bytes(3, 880)).status_code == 200
    assert state.cpu_models.loaded() == ["asr.indicconformer-600m", "asr.whisper-voice", "vad.silero"]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and state.cpu_models.loaded():
        time.sleep(0.05)
    assert state.cpu_models.loaded() == [] and backends.log.live == 0
    assert post(client, wav_bytes(3, 440)).status_code == 200  # loads again on the next question
    assert "asr.whisper-voice" in state.cpu_models.loaded()


def test_the_multipart_parser() -> None:
    body = (b'--b\r\nContent-Disposition: form-data; name="language_pin"\r\n\r\nhi\r\n'
            b'--b\r\nContent-Disposition: form-data; name="audio"; filename="a b.wav"\r\nContent-Type: audio/wav\r\n\r\n'
            b'RIFF\r\n--not-a-boundary\r\n--b--\r\n')
    parts = parse_multipart('multipart/form-data; boundary="b"', body)
    assert [(p.name, p.filename, p.data) for p in parts] == [("language_pin", None, b"hi"), ("audio", "a b.wav", b"RIFF\r\n--not-a-boundary")]
    with pytest.raises(ValueError):
        parse_multipart("application/json", body)
