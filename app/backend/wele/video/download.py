"""Downloading one YouTube video with yt-dlp (WF-01 section 1c, I7).

yt-dlp runs as a subprocess with the Deno JavaScript runtime it needs for YouTube. It downloads one video (never a
playlist) as an MP4-compatible file at 1080p or lower. The offline guard opens the YouTube hosts for the length of
that job only (the stage does this); this module just builds the command and reads what yt-dlp says.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from wele.system import _NO_WINDOW  # type: ignore[attr-defined]

log = logging.getLogger("wele.download")

FORMAT = "bv*[height<=1080][vcodec^=avc1]+ba[acodec^=mp4a]/bv*[height<=1080]+ba/b[height<=1080]/b"
PROGRESS_PREFIX = "WELE_PROGRESS"
# One finished video of a sane size: a live stream would otherwise record until the disk is full.
MAX_DOWNLOAD_BYTES = 8 * 1024**3
MAX_DURATION_S = 8 * 3600
_PROGRESS = re.compile(rf"{PROGRESS_PREFIX} (\S+) (\S+) (\S+)")

# Messages that mean the video itself cannot be had, so retrying will not help (E_YT_UNAVAILABLE).
_UNAVAILABLE = re.compile(
    r"video unavailable|private video|has been removed|is not available|no longer available|age[- ]restricted|"
    r"confirm your age|members[- ]only|join this channel|copyright|blocked it|not made this video available|"
    r"live event will begin|premieres in|unsupported url|is a playlist|this video is only available|sign in to confirm|"
    r"does not pass filter|larger than max-filesize",
    re.I,
)


def build_args(url: str, directory: Path, meta_file: Path) -> list[str]:
    return [
        "--no-playlist", "--no-colors", "--newline", "--no-warnings", "--no-part", "--no-mtime",
        "--match-filters", f"!is_live & duration <=? {MAX_DURATION_S}", "--max-filesize", str(MAX_DOWNLOAD_BYTES),
        "--socket-timeout", "30", "--retries", "3",
        "-f", FORMAT, "--merge-output-format", "mp4",
        "--print-to-file", "%(.{id,title,duration,uploader})j", str(meta_file),
        "--progress-template", f"download:{PROGRESS_PREFIX} %(progress.downloaded_bytes)s %(progress.total_bytes)s %(progress.total_bytes_estimate)s",
        "-o", str(directory / "download.%(ext)s"), url,
    ]


def classify_error(stderr: str) -> tuple[str, str]:
    """(code, plain message) from yt-dlp's error output."""
    lines = [line for line in stderr.splitlines() if line.strip()]
    last = next((line for line in reversed(lines) if line.startswith("ERROR")), lines[-1] if lines else "yt-dlp failed")
    message = re.sub(r"^ERROR:\s*(\[[^\]]+\]\s*)?", "", last).strip()[:300]
    if _UNAVAILABLE.search(stderr):
        return "E_YT_UNAVAILABLE", message or "This video is not available"
    return "E_YT_RUNTIME", message or "yt-dlp failed"


def parse_progress(line: str) -> float | None:
    """The fraction downloaded from one progress line, or None. yt-dlp prints ``NA`` for unknown numbers."""
    match = _PROGRESS.search(line)
    if not match:
        return None
    done, total, estimate = match.groups()
    try:
        size = float(total) if total != "NA" else float(estimate)
        return max(0.0, min(1.0, float(done) / size))
    except (ValueError, ZeroDivisionError):
        return None


def read_meta(meta_file: Path) -> dict[str, object]:
    try:
        return json.loads(meta_file.read_text(encoding="utf-8").strip().splitlines()[0])  # type: ignore[no-any-return]
    except (OSError, ValueError, IndexError):
        return {}


@dataclass(frozen=True)
class RunResult:
    returncode: int
    stderr: str


class YtDlpRunner(Protocol):
    def run(self, args: list[str], on_line: Callable[[str], None], should_stop: Callable[[], bool]) -> RunResult: ...


class SubprocessRunner:
    """Runs the real yt-dlp. ``should_stop`` is polled about every half second; when true the process is killed."""

    def __init__(self, executable: Path) -> None:
        self.executable = executable

    def run(self, args: list[str], on_line: Callable[[str], None], should_stop: Callable[[], bool]) -> RunResult:
        process = subprocess.Popen([str(self.executable), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   encoding="utf-8", errors="replace", creationflags=_NO_WINDOW)
        errors: list[str] = []
        reader = threading.Thread(target=lambda: errors.extend(process.stderr or []), daemon=True)
        reader.start()
        finished = threading.Event()

        def watch() -> None:
            while not finished.wait(0.5):
                if should_stop():
                    process.kill()
                    return

        threading.Thread(target=watch, daemon=True).start()
        try:
            for line in process.stdout or []:
                on_line(line.rstrip("\n"))
            process.wait()
        finally:
            finished.set()
            reader.join(timeout=2)
        return RunResult(process.returncode, "".join(errors))
