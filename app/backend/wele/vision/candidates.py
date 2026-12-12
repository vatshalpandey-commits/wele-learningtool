"""Candidate frames (WF-02 section 1, ``frame_candidates``; CPU).

1. FFmpeg decodes one analysis stream: 2 fps, 640 px wide, grey. Frame ``n`` is at ``n / 2`` seconds.
2. PySceneDetect's adaptive detector finds the scene cuts in that stream.
3. Candidates are the scene-cut frames plus one frame every ``interval_s``.
4. Each candidate gets a 64-bit pHash of its 640-px grey frame.
5. The I9 fingerprint is the pHash of the analysis frame nearest each 10 s mark.

The candidates are kept in ``tmp/frame_candidates/<video_id>/`` (grey PNGs plus ``index.json``) until
``frame_gating`` has used them; the gate deletes them. ``tmp/`` is emptied when the worker starts, so the
gate rebuilds them when they are missing (a restart while the job waited for a near-duplicate decision).
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import threading
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from wele.vision.gating import Candidate
from wele.vision.neardup import FINGERPRINT_INTERVAL_S

ANALYSIS_FPS = 2.0
ANALYSIS_WIDTH = 640
SCENE_DETECTOR = "pyscenedetect-adaptive"
SCENE_WINDOW = 2  # frames on each side of the adaptive detector's window
STORE_VERSION = 1
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class DecodeError(Exception):
    pass


class Interrupted(Exception):
    pass


def analysis_size(width: int | None, height: int | None) -> tuple[int, int]:
    """640 px wide, the height following the aspect ratio (even, at least 2)."""
    if not width or not height:
        return ANALYSIS_WIDTH, 360
    h = max(2, int(round(ANALYSIS_WIDTH * height / width / 2.0)) * 2)
    return ANALYSIS_WIDTH, h


def phash(image: np.ndarray) -> int:
    import imagehash
    from PIL import Image

    return int(str(imagehash.phash(Image.fromarray(image))), 16)


def phash_hex(value: int) -> str:
    return f"{value:016x}"


def decode_frames(ffmpeg: Path, source: Path, size: tuple[int, int], *,
                  should_stop: Callable[[], bool] | None = None) -> Any:
    """Yield the analysis frames (grey uint8 arrays) of ``source`` at 2 fps."""
    width, height = size
    cmd = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin", "-protocol_whitelist", "file,pipe", "-i", str(source), "-map", "0:v:0", "-an", "-sn",
           "-vf", f"fps={ANALYSIS_FPS},scale={width}:{height}:flags=area,format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
    try:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
    except OSError as error:
        raise DecodeError(f"ffmpeg could not start: {error}") from None
    errors: list[bytes] = []
    reader = threading.Thread(target=lambda: errors.extend(process.stderr or []), daemon=True)
    reader.start()
    frame_bytes = width * height
    count = 0
    try:
        assert process.stdout is not None
        while True:
            data = process.stdout.read(frame_bytes)
            if not data or len(data) < frame_bytes:
                break
            yield np.frombuffer(data, dtype=np.uint8).reshape(height, width)
            count += 1
            if should_stop is not None and count % 20 == 0 and should_stop():
                raise Interrupted()
        process.wait()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        reader.join(timeout=2)
    if process.returncode != 0 and count == 0:
        tail = b" ".join(line.strip() for line in errors[-3:]).decode("utf-8", "replace")[:300]
        raise DecodeError(f"ffmpeg could not decode the video: {tail or process.returncode}")


@dataclass
class CandidateSet:
    candidates: list[Candidate]
    fingerprint: list[int]
    frames_decoded: int
    size: tuple[int, int]


def extract(frames: Any, *, duration_s: float, interval_s: float, write_image: Callable[[int, np.ndarray], None] | None = None,
            on_progress: Callable[[int], None] | None = None) -> CandidateSet:
    """Scene cuts + the fixed grid -> candidates; plus the I9 fingerprint. ``frames`` yields grey arrays at 2 fps.
    ``write_image(index, image)`` stores a candidate's image (the images are not kept in memory when it is given)."""
    from scenedetect import AdaptiveDetector, FrameTimecode

    detector = AdaptiveDetector(min_scene_len=1, window_width=SCENE_WINDOW, luma_only=True)
    step = max(1, int(round(interval_s * ANALYSIS_FPS)))
    marks = {int(round(k * FINGERPRINT_INTERVAL_S * ANALYSIS_FPS)): k
             for k in range(max(1, int(np.ceil(duration_s / FINGERPRINT_INTERVAL_S))))}
    fingerprint: dict[int, int] = {}
    recent: deque[tuple[int, np.ndarray]] = deque(maxlen=4 * SCENE_WINDOW + 4)
    chosen: dict[int, Candidate] = {}
    size = (0, 0)
    last: tuple[int, np.ndarray] | None = None

    def keep(index: int, image: np.ndarray, origin: str) -> None:
        if index in chosen:
            if origin == "scene":
                chosen[index].origin = "scene"
            return
        candidate = Candidate(t=round(index / ANALYSIS_FPS, 3), origin=origin, phash=phash(image), index=index)
        if write_image is not None:
            write_image(index, image)
        else:
            candidate.image_data = image.copy()
        chosen[index] = candidate

    index = -1
    for index, image in enumerate(frames):
        size = (image.shape[1], image.shape[0])
        recent.append((index, image))
        last = (index, image)
        if index in marks:
            fingerprint[marks[index]] = phash(image)
        if index % step == 0:
            keep(index, image, "interval")
        for cut in detector.process_frame(FrameTimecode(index, fps=ANALYSIS_FPS), np.repeat(image[:, :, None], 3, axis=2)):
            for seen_index, seen_image in recent:
                if seen_index == cut.frame_num:
                    keep(seen_index, seen_image, "scene")
        if on_progress is not None and index % 20 == 0:
            on_progress(index + 1)
    frames_decoded = index + 1
    if last is not None:  # marks past the last decoded frame use the last frame
        last_hash = phash(last[1])
        for k in marks.values():
            fingerprint.setdefault(k, last_hash)
    candidates = [chosen[i] for i in sorted(chosen)]
    hashes = [fingerprint[k] for k in sorted(fingerprint)] if frames_decoded else []
    return CandidateSet(candidates, hashes, frames_decoded, size)


# The candidate store in tmp/ ---------------------------------------------------------------------------------

def store_dir(tmp_dir: Path, video_id: str) -> Path:
    return tmp_dir / "frame_candidates" / video_id


def _png(path: Path, image: np.ndarray) -> None:
    import cv2

    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(f"Could not encode {path.name}")
    path.write_bytes(encoded.tobytes())


def _read_png(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Could not read {path}")
    return image


class CandidateStore:
    """``tmp/frame_candidates/<video_id>/``: ``c_<index>.png`` per candidate and ``index.json``."""

    def __init__(self, tmp_dir: Path, video_id: str) -> None:
        self.final = store_dir(tmp_dir, video_id)
        self.building = self.final.parent / f".{video_id}.{uuid.uuid4().hex[:8]}"

    def writer(self) -> Callable[[int, np.ndarray], None]:
        self.building.mkdir(parents=True, exist_ok=True)
        return lambda index, image: _png(self.building / f"c_{index:06d}.png", image)

    def commit(self, result: CandidateSet, params: dict[str, Any]) -> None:
        index = {"version": STORE_VERSION, "params": params, "size": list(result.size), "frames_decoded": result.frames_decoded,
                 "candidates": [{"index": c.index, "t": c.t, "origin": c.origin, "phash": phash_hex(c.phash)} for c in result.candidates]}
        (self.building / "index.json").write_text(json.dumps(index), encoding="utf-8")
        if self.final.exists():
            shutil.rmtree(self.final, ignore_errors=True)
        os.replace(self.building, self.final)

    def discard(self) -> None:
        shutil.rmtree(self.building, ignore_errors=True)

    @staticmethod
    def load(tmp_dir: Path, video_id: str, params: dict[str, Any]) -> list[Candidate] | None:
        """The stored candidates (images loaded on demand), or None if missing or built with other parameters."""
        folder = store_dir(tmp_dir, video_id)
        try:
            index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if index.get("version") != STORE_VERSION or index.get("params") != params:
            return None
        out: list[Candidate] = []
        for item in index["candidates"]:
            path = folder / f"c_{item['index']:06d}.png"
            if not path.is_file():
                return None
            out.append(Candidate(t=item["t"], origin=item["origin"], phash=int(item["phash"], 16), index=item["index"],
                                 loader=functools.partial(_read_png, path)))
        return out

    @staticmethod
    def remove(tmp_dir: Path, video_id: str) -> None:
        shutil.rmtree(store_dir(tmp_dir, video_id), ignore_errors=True)
