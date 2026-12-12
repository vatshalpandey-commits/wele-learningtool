"""I1 frame gating (WF-02 section 3): pure logic over time-ordered candidate frames.

The gate keeps a current frame K (its representative image, pHash and span) and compares each candidate C
with K's representative:

=====================================================  ==========  ===============================================
C compared with K                                      Verdict     Action
=====================================================  ==========  ===============================================
pHash distance <= 6, SSIM >= 0.92, and <= 1 % of       duplicate   extend K's span; if blocks changed, C is the rep.
blocks changed or the changes are additive
SSIM >= 0.80, < 20 % of 16x16 blocks changed, and      build step  extend K's span; C becomes the representative
>= 80 % of the changed blocks were blank in K
anything else                                          new         C becomes K if it is stable (see below)
=====================================================  ==========  ===============================================

* **Rows in order, and build steps add content (ADR-0014).** A blank block is one of K's 16x16 blocks with a grey
  standard deviation below 8. Requiring the changes to land on blank blocks tells a bullet appearing apart from a
  new slide on the same template, which SSIM and the changed-block share alone cannot.
* **Stability.** A new K is kept only if the next candidate is similar to it (SSIM >= 0.90). Otherwise it is
  motion and merges into the current K.
* **Dynamic content.** An unstable candidate is still kept when the current K started at least 30 s earlier,
  so content that never settles yields one frame every 30 s.
* **Budget.** At most 240 frames per video-hour: the least distinct frame (smallest pHash distance to a
  neighbour) is merged into that neighbour, greedily, until the budget is met.
* **Span end.** The time of the last candidate K absorbed plus ``interval_s``, never past the next K's start.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

BLOCK_PX = 16
BLOCK_CHANGED_MEAN_DIFF = 10.0  # mean absolute grey-level difference that marks a 16x16 block as changed
BLANK_BLOCK_STD = 8.0  # a block of K with less grey-level spread than this is empty background (ADR-0014)


@dataclass(frozen=True)
class GateParams:
    interval_s: float = 2.0
    phash_max_distance: int = 6
    ssim_duplicate: float = 0.92
    ssim_build_min: float = 0.80
    build_max_changed_blocks: float = 0.20
    stability_ssim: float = 0.90
    force_interval_s: float = 30.0
    max_frames_per_hour: int = 240
    build_min_additive: float = 0.80
    duplicate_max_changed_blocks: float = 0.01

    @classmethod
    def from_settings(cls, settings: Any) -> GateParams:
        return cls(settings.frame_interval_s, settings.gate_phash_max_distance, settings.gate_ssim_duplicate,
                   settings.gate_ssim_build_min, settings.gate_build_max_changed_blocks, settings.gate_stability_ssim,
                   settings.gate_force_interval_s, settings.gate_max_frames_per_hour, settings.gate_build_min_additive,
                   settings.gate_duplicate_max_changed_blocks)

    def as_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "block_px": BLOCK_PX, "block_changed_mean_diff": BLOCK_CHANGED_MEAN_DIFF,
                "blank_block_std": BLANK_BLOCK_STD}


@dataclass
class Candidate:
    """One candidate frame: its time, origin (``scene`` or ``interval``), 64-bit pHash and 640-px grey image.
    The image may be given directly or loaded on demand (``loader``), so long videos are not held in memory."""

    t: float
    origin: str
    phash: int
    image_data: np.ndarray | None = None
    loader: Callable[[], np.ndarray] | None = field(default=None, repr=False)
    index: int = 0

    @property
    def image(self) -> np.ndarray:
        if self.image_data is not None:
            return self.image_data
        if self.loader is None:
            raise ValueError("The candidate has no image")
        return self.loader()


@dataclass
class KeptFrame:
    rep: Candidate
    span_start: float
    last_t: float  # the last candidate this frame absorbed
    span_end: float = 0.0
    ssim_to_previous: float | None = None


def hamming(a: int, b: int) -> int:
    return int((a ^ b).bit_count())


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    if a.shape != b.shape:
        raise ValueError(f"Frames differ in size: {a.shape} vs {b.shape}")
    return float(structural_similarity(a, b, data_range=255))


def _blocks(image: np.ndarray, h: int, w: int) -> np.ndarray:
    return image[:h, :w].astype(np.float32).reshape(h // BLOCK_PX, BLOCK_PX, w // BLOCK_PX, BLOCK_PX)


def block_changes(c: np.ndarray, k: np.ndarray) -> tuple[float, float]:
    """(share of 16x16 blocks that changed, share of the changed blocks that were blank in ``k``)."""
    h = c.shape[0] // BLOCK_PX * BLOCK_PX
    w = c.shape[1] // BLOCK_PX * BLOCK_PX
    if h == 0 or w == 0:
        return (0.0, 1.0) if np.array_equal(c, k) else (1.0, 0.0)
    kb = _blocks(k, h, w)
    changed = np.abs(_blocks(c, h, w) - kb).mean(axis=(1, 3)) > BLOCK_CHANGED_MEAN_DIFF
    if not changed.any():
        return 0.0, 1.0
    blank = kb.std(axis=(1, 3)) < BLANK_BLOCK_STD
    return float(changed.mean()), float((changed & blank).sum() / changed.sum())


def changed_blocks(a: np.ndarray, b: np.ndarray) -> float:
    """The share of 16x16 blocks whose mean absolute difference is above the threshold."""
    return block_changes(a, b)[0]


def verdict(c_image: np.ndarray, c_hash: int, k_image: np.ndarray, k_hash: int, params: GateParams) -> str:
    """``duplicate``, ``build`` or ``new`` (the table above)."""
    similarity = ssim(c_image, k_image)
    if similarity < params.ssim_build_min:
        return "new"
    changed, additive = block_changes(c_image, k_image)
    adds_content = additive >= params.build_min_additive
    small = changed <= params.duplicate_max_changed_blocks  # noise or a mouse pointer
    if hamming(c_hash, k_hash) <= params.phash_max_distance and similarity >= params.ssim_duplicate and (small or adds_content):
        return "duplicate"
    if changed < params.build_max_changed_blocks and adds_content:
        return "build"
    return "new"


def frame_budget(duration_s: float, params: GateParams) -> int:
    return max(1, int(params.max_frames_per_hour * duration_s / 3600.0))


def gate(candidates: Sequence[Candidate], duration_s: float, params: GateParams,
         on_progress: Callable[[int, int], None] | None = None) -> list[KeptFrame]:
    """The kept frames, in time order, with their spans and ``ssim_to_previous``."""
    kept: list[KeptFrame] = []
    if not candidates:
        return kept
    first = candidates[0]
    current = KeptFrame(first, 0.0, first.t)
    current_image = first.image
    total = len(candidates)
    for i in range(1, total):
        c = candidates[i]
        c_image = c.image
        decision = verdict(c_image, c.phash, current_image, current.rep.phash, params)
        if decision == "duplicate":
            current.last_t = c.t
            if changed_blocks(c_image, current_image) > 0:  # a small addition (one more bullet): keep the fuller one
                current.rep, current_image = c, c_image
        elif decision == "build":  # same slide; the newer frame is the fuller one
            current.last_t = c.t
            current.rep, current_image = c, c_image
        else:
            following = candidates[i + 1] if i + 1 < total else None
            stable = following is not None and ssim(following.image, c_image) >= params.stability_ssim
            forced = not stable and c.t - current.span_start >= params.force_interval_s
            if stable or forced:
                kept.append(current)
                current, current_image = KeptFrame(c, c.t, c.t), c_image
            else:  # motion: merged into the current frame
                current.last_t = c.t
        if on_progress is not None and (i % 50 == 0 or i == total - 1):
            on_progress(i + 1, total)
    kept.append(current)
    kept = apply_budget(kept, frame_budget(duration_s, params))
    finish_spans(kept, duration_s, params.interval_s)
    for previous, frame in zip(kept, kept[1:]):
        frame.ssim_to_previous = round(max(0.0, min(1.0, ssim(frame.rep.image, previous.rep.image))), 4)
    return kept


def apply_budget(kept: list[KeptFrame], budget: int) -> list[KeptFrame]:
    """Greedily merge the least distinct frame into its closest neighbour until at most ``budget`` remain."""
    frames = list(kept)
    while len(frames) > budget and len(frames) > 1:
        best_index, best_distance, into_previous = 0, 65, True
        for i, frame in enumerate(frames):
            before = hamming(frame.rep.phash, frames[i - 1].rep.phash) if i > 0 else 65
            after = hamming(frame.rep.phash, frames[i + 1].rep.phash) if i + 1 < len(frames) else 65
            distance = min(before, after)
            if distance < best_distance:
                best_index, best_distance, into_previous = i, distance, before <= after
        removed = frames.pop(best_index)
        if into_previous and best_index > 0:
            survivor = frames[best_index - 1]
            survivor.last_t = max(survivor.last_t, removed.last_t)
        else:
            survivor = frames[best_index]
            survivor.span_start = min(survivor.span_start, removed.span_start)
    return frames


def finish_spans(kept: list[KeptFrame], duration_s: float, interval_s: float) -> None:
    """Span end = last absorbed candidate + ``interval_s``, never past the next frame's start or the video end."""
    for i, frame in enumerate(kept):
        end = frame.last_t + interval_s
        if i + 1 < len(kept):
            end = min(end, kept[i + 1].span_start)
        if duration_s > 0:
            end = min(end, duration_s)
        frame.span_start = round(frame.span_start, 3)
        frame.span_end = round(max(end, frame.span_start), 3)
