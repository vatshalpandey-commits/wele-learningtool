"""FFprobe and FFmpeg for the Extracting stages (WF-01 section 2, ASSET_STORAGE_LAYOUT "Playback strategy").

    probe            ffprobe -> the ``probe`` artifact data and the playback strategy
    playback copy    remux (copy streams into MP4) or transcode (NVENC H.264 CQ 23 <= 1080p + AAC 128k), faststart
    poster           one WebP frame, 640 px wide, from 10 % of the duration
    audio            16 kHz mono 16-bit PCM WAV

Every function takes the executable as an argument and runs it without a shell. Nothing here touches the network.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wele.errors import WeleError
from wele.system import _NO_WINDOW  # type: ignore[attr-defined]

log = logging.getLogger("wele.media")

BROWSER_VIDEO = {"h264", "vp9", "av1"}
BROWSER_AUDIO = {"aac", "opus"}
DIRECT_CONTAINERS = {"mp4", "m4v", "webm"}  # by file extension of the source
PROBE_TIMEOUT_S = 60
MAX_HEIGHT = 1080
POSTER_WIDTH = 640
POSTER_AT = 0.10
# A media file may only make FFmpeg read files and pipes: never a URL or another protocol, whatever the file really is.
INPUT_GUARD = ("-protocol_whitelist", "file,pipe")
STALL_S = 180.0  # no progress report for this long: FFmpeg is stuck, not slow
MIN_DEADLINE_S = 900.0  # every run may take at least this long ...
REALTIME_FACTOR = 4.0  # ... and at most this many times the video's duration


class MediaError(WeleError):
    """A tool failed. ``code`` is the pipeline error code (E_PROBE_FAILED, E_NO_VIDEO_STREAM, E_UNSUPPORTED_CODEC)."""


@dataclass(frozen=True)
class ProbeResult:
    data: dict[str, Any]  # the ``probe`` artifact's data object
    audio_stream_index: int | None

    @property
    def duration_s(self) -> float:
        return float(self.data["duration_s"])

    @property
    def has_audio(self) -> bool:
        return self.data["audio"] is not None


def _fps(stream: dict[str, Any]) -> float:
    for key in ("avg_frame_rate", "r_frame_rate"):
        text = stream.get(key) or ""
        match = re.fullmatch(r"(\d+)/(\d+)", text)
        if match and int(match.group(2)) > 0 and int(match.group(1)) > 0:
            return round(int(match.group(1)) / int(match.group(2)), 3)
    return 25.0  # a still-image or variable-rate stream: a nominal rate keeps the contract valid


def container_name(format_name: str, extension: str) -> str:
    """One name for the container: the extension's family when ffprobe lists several (``mov,mp4,m4a,...``)."""
    names = [n.strip() for n in format_name.split(",") if n.strip()]
    ext = extension.lower().lstrip(".")
    if ext in ("mkv", "webm") and "matroska" in names:
        return "webm" if ext == "webm" else "matroska"
    if ext in ("mp4", "m4v") and "mp4" in names:
        return "mp4"
    if "mov" in names and ext == "mov":
        return "mov"
    return names[0] if names else "unknown"


def choose_strategy(extension: str, video_codec: str, audio_codec: str | None) -> str:
    """``original`` | ``remux`` | ``transcode``. No audio counts as browser-safe audio."""
    video_ok = video_codec in BROWSER_VIDEO
    audio_ok = audio_codec is None or audio_codec in BROWSER_AUDIO
    if not (video_ok and audio_ok):
        return "transcode"
    if extension.lower().lstrip(".") in DIRECT_CONTAINERS:
        return "original"
    return "remux"


def parse_probe(raw: dict[str, Any], *, size_bytes: int, extension: str) -> ProbeResult:
    """Turn ffprobe's JSON into the ``probe`` artifact data (stage_artifacts.schema.json#/$defs/probe)."""
    streams = raw.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")), None)
    if video is None:
        raise MediaError("E_NO_VIDEO_STREAM", "The file has no video stream")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fmt = raw.get("format") or {}
    try:
        duration = float(fmt.get("duration") or video.get("duration") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise MediaError("E_PROBE_FAILED", "The file has no readable duration")
    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    if width <= 0 or height <= 0:
        raise MediaError("E_PROBE_FAILED", "The video stream has no picture size")
    v_codec = str(video.get("codec_name") or "unknown").lower()
    a_codec = str(audio.get("codec_name") or "unknown").lower() if audio else None
    data: dict[str, Any] = {
        "duration_s": round(duration, 3),
        "container": container_name(str(fmt.get("format_name") or ""), extension),
        "size_bytes": max(1, int(size_bytes)),
        "video": {"codec": v_codec, "width": width, "height": height, "fps": _fps(video)},
        "audio": ({"codec": a_codec, "channels": max(1, int(audio.get("channels") or 1)), "sample_rate": max(1, int(audio.get("sample_rate") or 16000))}
                  if audio else None),
        "playback_strategy": choose_strategy(extension, v_codec, a_codec),
    }
    return ProbeResult(data, int(audio["index"]) if audio and "index" in audio else None)


def _run(cmd: list[str], *, timeout: float | None, what: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                              creationflags=_NO_WINDOW, check=False)
    except subprocess.TimeoutExpired:
        raise MediaError("E_PROBE_FAILED", f"{what} took too long") from None
    except OSError as error:
        raise MediaError("E_INTERNAL", f"{what} could not start: {error}") from None


def run_ffprobe(ffprobe: Path, source: Path) -> dict[str, Any]:
    done = _run([str(ffprobe), "-v", "error", *INPUT_GUARD, "-print_format", "json", "-show_format", "-show_streams", str(source)],
                timeout=PROBE_TIMEOUT_S, what="ffprobe")
    if done.returncode != 0:
        message = (done.stderr or "").strip().splitlines()
        raise MediaError("E_PROBE_FAILED", "The file could not be read" + (f": {message[-1][:200]}" if message else ""))
    try:
        return json.loads(done.stdout)  # type: ignore[no-any-return]
    except ValueError:
        raise MediaError("E_PROBE_FAILED", "ffprobe returned nothing readable") from None


# FFmpeg ---------------------------------------------------------------------------------------------------

_TIME = re.compile(r"out_time_(?:us|ms)=(\d+)")


class Watchdog:
    """Decides when a running FFmpeg has to be stopped: it reported nothing for ``stall_s``, or it ran past its deadline
    (``min_deadline_s``, or ``realtime_factor`` times the video's duration when that is longer)."""

    def __init__(self, duration_s: float | None, *, stall_s: float | None = None, min_deadline_s: float | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.stall_s = STALL_S if stall_s is None else stall_s
        floor = MIN_DEADLINE_S if min_deadline_s is None else min_deadline_s
        self.deadline_s = max(floor, (duration_s or 0.0) * REALTIME_FACTOR)
        self.started = self.last_progress = clock()
        self.reason: str | None = None

    def tick(self) -> None:
        self.last_progress = self._clock()

    def expired(self) -> str | None:
        now = self._clock()
        if now - self.last_progress > self.stall_s:
            return f"reported no progress for {self.stall_s:.0f} s"
        if now - self.started > self.deadline_s:
            return f"ran longer than {self.deadline_s:.0f} s"
        return None


def _ffmpeg(ffmpeg: Path, args: list[str], output: Path, *, duration_s: float | None = None,
            on_progress: Callable[[float], None] | None = None, should_stop: Callable[[], bool] | None = None,
            what: str = "ffmpeg") -> None:
    """Run ffmpeg writing ``output``. ``on_progress`` gets the fraction done (from ``-progress``); ``should_stop``
    is polled about once a second: when it turns true ffmpeg is terminated and ``InterruptedError`` is raised."""
    cmd = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-progress", "pipe:1", "-nostats", *INPUT_GUARD, *args,
           str(output)]
    try:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                                   creationflags=_NO_WINDOW)
    except OSError as error:
        raise MediaError("E_INTERNAL", f"{what} could not start: {error}") from None
    stderr_lines: list[str] = []
    reader = threading.Thread(target=lambda: stderr_lines.extend(process.stderr or []), daemon=True)
    reader.start()
    stopper = threading.Event()
    guard = Watchdog(duration_s)

    def watch() -> None:
        while not stopper.wait(0.5):
            guard.reason = guard.expired()
            if guard.reason or (should_stop and should_stop()):
                process.kill()
                return

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        for line in process.stdout or []:
            guard.tick()  # -progress writes a block about twice a second while FFmpeg is working
            match = _TIME.match(line.strip())
            if match and duration_s and on_progress:
                value = int(match.group(1)) / 1_000_000  # out_time_us; out_time_ms is also microseconds in practice
                on_progress(max(0.0, min(1.0, value / duration_s)))
        process.wait()
    finally:
        stopper.set()
        watcher.join(timeout=2)
        reader.join(timeout=2)
    if guard.reason:  # a stuck or runaway FFmpeg must not hold the only worker (the job heartbeat cannot tell)
        output.unlink(missing_ok=True)
        raise MediaError("E_UNSUPPORTED_CODEC", f"{what} was stopped: FFmpeg {guard.reason}")
    if should_stop and should_stop() and process.returncode != 0:
        raise InterruptedError(what)
    if process.returncode != 0:
        tail = " ".join(line.strip() for line in stderr_lines[-3:])[:300]
        raise MediaError("E_UNSUPPORTED_CODEC", f"{what} failed: {tail or process.returncode}")


def remux_args(source: Path) -> list[str]:
    return ["-i", str(source), "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy", "-movflags", "+faststart"]


def transcode_args(source: Path, *, width: int, height: int, has_audio: bool, encoder: str = "h264_nvenc") -> list[str]:
    args = ["-i", str(source), "-map", "0:v:0", "-map", "0:a:0?"]
    scale = []
    if height > MAX_HEIGHT:
        scale = ["-vf", "scale=-2:1080"]
    elif width % 2 or height % 2:
        scale = ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"]
    args += scale
    if encoder == "h264_nvenc":
        args += ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "23", "-b:v", "0", "-pix_fmt", "yuv420p"]
    else:  # software fallback, used when NVENC is not available
        args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"]
    if has_audio:
        args += ["-c:a", "aac", "-b:a", "128k"]
    args += ["-movflags", "+faststart"]
    return args


def make_playback_copy(ffmpeg: Path, source: Path, output: Path, strategy: str, probe: dict[str, Any], *,
                       on_progress: Callable[[float], None] | None = None, should_stop: Callable[[], bool] | None = None,
                       encoder: str = "h264_nvenc") -> str:
    """Write ``output`` (an .mp4 name). Returns the encoder used (``copy``, ``h264_nvenc`` or ``libx264``)."""
    duration = float(probe["duration_s"])
    if strategy == "remux":
        _ffmpeg(ffmpeg, remux_args(source), output, duration_s=duration, on_progress=on_progress, should_stop=should_stop, what="remux")
        return "copy"
    video = probe["video"]
    args = lambda enc: transcode_args(source, width=video["width"], height=video["height"], has_audio=probe["audio"] is not None, encoder=enc)  # noqa: E731
    try:
        _ffmpeg(ffmpeg, args(encoder), output, duration_s=duration, on_progress=on_progress, should_stop=should_stop, what="transcode")
        return encoder
    except MediaError as error:
        if encoder != "h264_nvenc":
            raise
        log.warning("NVENC failed (%s); falling back to the software encoder", error.message)
        output.unlink(missing_ok=True)
        _ffmpeg(ffmpeg, args("libx264"), output, duration_s=duration, on_progress=on_progress, should_stop=should_stop, what="transcode")
        return "libx264"


def make_poster(ffmpeg: Path, source: Path, output: Path, duration_s: float) -> None:
    """A 640 px wide WebP from the frame at 10 % of the duration."""
    at = max(0.0, duration_s * POSTER_AT)
    _ffmpeg(ffmpeg, ["-ss", f"{at:.3f}", "-i", str(source), "-frames:v", "1", "-vf", f"scale={POSTER_WIDTH}:-2", "-c:v", "libwebp", "-quality", "80", "-f", "webp"],
            output, what="poster")


def extract_audio(ffmpeg: Path, source: Path, output: Path, duration_s: float, *, on_progress: Callable[[float], None] | None = None,
                  should_stop: Callable[[], bool] | None = None) -> None:
    """16 kHz mono 16-bit PCM WAV (the ASR input)."""
    _ffmpeg(ffmpeg, ["-i", str(source), "-vn", "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav"], output,
            duration_s=duration_s, on_progress=on_progress, should_stop=should_stop, what="audio extraction")
