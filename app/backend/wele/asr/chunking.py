"""Speech regions and ASR chunks (WF-03 section 2). Pure functions, no model.

``speech_regions`` turns Silero's per-frame speech probabilities into regions with the settings of
WF-03 section 2 (threshold, minimum speech, minimum silence, padding), following Silero's own
``get_speech_timestamps`` rules. ``make_chunks`` applies the chunking rules:

* neighbouring regions are merged while the merged chunk stays at most 15 s long and the gap between
  them is at most 1.0 s;
* a region longer than 15 s is split at its lowest speech-probability point between 8 s and 15 s
  from the start of what is left of it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512  # Silero VAD's window at 16 kHz (32 ms)
FRAME_S = FRAME_SAMPLES / SAMPLE_RATE


@dataclass(frozen=True)
class VadParams:
    threshold: float = 0.5
    min_speech_ms: int = 250
    min_silence_ms: int = 400
    padding_ms: int = 200

    @classmethod
    def from_settings(cls, settings: object) -> VadParams:
        return cls(
            threshold=float(getattr(settings, "vad_threshold")),
            min_speech_ms=int(getattr(settings, "vad_min_speech_ms")),
            min_silence_ms=int(getattr(settings, "vad_min_silence_ms")),
            padding_ms=int(getattr(settings, "vad_padding_ms")),
        )


@dataclass(frozen=True)
class ChunkParams:
    max_s: float = 15.0
    split_min_s: float = 8.0
    merge_gap_s: float = 1.0

    @classmethod
    def from_settings(cls, settings: object) -> ChunkParams:
        return cls(
            max_s=float(getattr(settings, "asr_chunk_max_s")),
            split_min_s=float(getattr(settings, "asr_chunk_split_min_s")),
            merge_gap_s=float(getattr(settings, "asr_chunk_merge_gap_s")),
        )


@dataclass(frozen=True)
class Span:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def chunk_id(index: int) -> str:
    """``c_00001`` for the first chunk (``index`` counts from 0)."""
    return f"c_{index + 1:05d}"


def speech_regions(
    probs: Sequence[float], params: VadParams = VadParams(), *, frame_s: float = FRAME_S, total_s: float | None = None
) -> list[Span]:
    """Speech regions from per-frame probabilities (frame ``i`` covers ``[i*frame_s, (i+1)*frame_s)``).

    Speech starts when a frame reaches ``threshold`` and ends after ``min_silence_ms`` of frames below
    ``threshold - 0.15``. Regions shorter than ``min_speech_ms`` are dropped; the rest are padded by
    ``padding_ms`` on both sides (never past a neighbour: a gap shorter than twice the padding is split in two).
    """
    total = len(probs) * frame_s if total_s is None else total_s
    neg_threshold = max(params.threshold - 0.15, 0.01)
    min_silence_frames = max(1, round(params.min_silence_ms / 1000 / frame_s))
    min_speech_s = params.min_speech_ms / 1000
    raw: list[tuple[int, int]] = []  # frame indices, end exclusive
    start: int | None = None
    silence_from: int | None = None
    for i, p in enumerate(probs):
        if p >= params.threshold:
            silence_from = None
            if start is None:
                start = i
        elif start is not None and p < neg_threshold:
            if silence_from is None:
                silence_from = i
            if i + 1 - silence_from >= min_silence_frames:
                raw.append((start, silence_from))
                start, silence_from = None, None
    if start is not None:
        raw.append((start, silence_from if silence_from is not None else len(probs)))
    spans = [Span(a * frame_s, b * frame_s) for a, b in raw if (b - a) * frame_s >= min_speech_s]
    pad = params.padding_ms / 1000
    padded: list[Span] = []
    for i, span in enumerate(spans):
        lo = max(0.0, span.start - pad)
        hi = min(total, span.end + pad)
        if padded and lo < padded[-1].end:  # share the gap between neighbours
            middle = (spans[i - 1].end + span.start) / 2
            padded[-1] = Span(padded[-1].start, max(padded[-1].start, middle))
            lo = middle
        padded.append(Span(round(lo, 3), round(hi, 3)))
    return [Span(round(s.start, 3), round(s.end, 3)) for s in padded]


def _split_long(region: Span, params: ChunkParams, probs: Sequence[float] | None, frame_s: float) -> list[Span]:
    """Split a region longer than ``max_s`` at its quietest point between ``split_min_s`` and ``max_s``."""
    pieces: list[Span] = []
    start = region.start
    while region.end - start > params.max_s + 1e-9:
        lo, hi = start + params.split_min_s, start + params.max_s
        cut = hi
        if probs:
            first, last = int(lo / frame_s), min(int(hi / frame_s), len(probs))
            if last > first:
                window = probs[first:last]
                best = min(range(len(window)), key=lambda k: (window[k], -k))  # lowest; the latest on a tie
                cut = (first + best) * frame_s
                cut = min(max(cut, lo), hi)
        pieces.append(Span(round(start, 3), round(cut, 3)))
        start = cut
    pieces.append(Span(round(start, 3), round(region.end, 3)))
    return pieces


def make_chunks(
    regions: Sequence[Span], params: ChunkParams = ChunkParams(), probs: Sequence[float] | None = None, *, frame_s: float = FRAME_S
) -> list[Span]:
    """ASR chunks (at most ``max_s`` long) from speech regions. ``probs`` are the per-frame VAD probabilities
    used to pick split points; without them a long region is cut every ``max_s`` seconds."""
    pieces: list[Span] = []
    for region in sorted(regions, key=lambda s: s.start):
        if region.duration <= 0:
            continue
        pieces.extend(_split_long(region, params, probs, frame_s) if region.duration > params.max_s else [region])
    chunks: list[Span] = []
    for piece in pieces:
        if chunks:
            last = chunks[-1]
            gap = piece.start - last.end
            if gap <= params.merge_gap_s + 1e-9 and piece.end - last.start <= params.max_s + 1e-9:
                chunks[-1] = Span(last.start, max(last.end, piece.end))
                continue
        chunks.append(piece)
    return chunks
