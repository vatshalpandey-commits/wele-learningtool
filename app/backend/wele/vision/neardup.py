"""I9 near-duplicate detection (WF-02 section 2): visual fingerprints compared across the library.

A fingerprint is the pHash of the analysis frame nearest each 10 s mark. Two fingerprints are aligned by
sliding the shorter one along the longer one in 10 s steps, up to +-60 s; the offset with the lowest mean
Hamming distance wins. Similarity = 1 - mean distance / 64. A **strong match** is a similarity at or above
the ``near_duplicate_threshold`` setting over an overlap covering at least ``neardup_min_coverage`` (80 %)
of the shorter video.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

FINGERPRINT_INTERVAL_S = 10.0
MAX_SHIFT_S = 60.0
SHORT_VIDEO_S = 600.0
SHORT_VIDEO_TOLERANCE_S = 60.0
DURATION_TOLERANCE = 0.10


@dataclass(frozen=True)
class Alignment:
    similarity: float
    coverage: float
    offset_steps: int  # positive: the shorter sequence starts this many steps into the longer one


@dataclass(frozen=True)
class Match:
    video_id: str
    title: str
    similarity: float
    coverage: float
    offset_s: float


def encode(hashes: Sequence[int]) -> str:
    return "".join(f"{h:016x}" for h in hashes)


def decode(text: str) -> list[int]:
    return [int(text[i:i + 16], 16) for i in range(0, len(text) - len(text) % 16, 16)]


def align(a: Sequence[int], b: Sequence[int], *, max_shift_steps: int = int(MAX_SHIFT_S / FINGERPRINT_INTERVAL_S),
          min_coverage: float = 0.8) -> Alignment | None:
    """The best alignment of two hash sequences whose overlap covers ``min_coverage`` of the shorter one."""
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if not short:
        return None
    best: tuple[float, float, int] | None = None
    for offset in range(-max_shift_steps, max_shift_steps + 1):
        pairs = [(short[i], long_[i + offset]) for i in range(len(short)) if 0 <= i + offset < len(long_)]
        if not pairs:
            continue
        coverage = len(pairs) / len(short)
        if coverage < min_coverage:
            continue
        mean = sum((x ^ y).bit_count() for x, y in pairs) / len(pairs)
        if best is None or mean < best[0]:
            best = (mean, coverage, offset)
    if best is None:
        return None
    return Alignment(round(1.0 - best[0] / 64.0, 4), round(best[1], 4), best[2])


def duration_window(duration_s: float) -> tuple[float, float]:
    tolerance = SHORT_VIDEO_TOLERANCE_S if duration_s < SHORT_VIDEO_S else duration_s * DURATION_TOLERANCE
    return duration_s - tolerance, duration_s + tolerance


def find_match(conn: sqlite3.Connection, video_id: str, hashes: Sequence[int], duration_s: float, *,
               threshold: float, min_coverage: float) -> Match | None:
    """The most similar library video that is a strong match, or None."""
    low, high = duration_window(duration_s)
    rows = conn.execute(
        "SELECT f.video_id, f.hashes, f.duration_s, v.title FROM video_fingerprints f JOIN videos v ON v.video_id = f.video_id"
        " WHERE f.video_id != ? AND f.duration_s BETWEEN ? AND ?", (video_id, low, high)).fetchall()
    best: Match | None = None
    for row in rows:
        result = align(hashes, decode(row["hashes"]), min_coverage=min_coverage)
        if result is None or result.similarity < threshold:
            continue
        if best is None or result.similarity > best.similarity:
            best = Match(row["video_id"], row["title"], result.similarity, result.coverage,
                         result.offset_steps * FINGERPRINT_INTERVAL_S)
    return best


def store_fingerprint(conn: sqlite3.Connection, video_id: str, hashes: Sequence[int], duration_s: float) -> None:
    conn.execute(
        "INSERT INTO video_fingerprints (video_id, interval_s, hashes, duration_s) VALUES (?, ?, ?, ?)"
        " ON CONFLICT (video_id) DO UPDATE SET interval_s = excluded.interval_s, hashes = excluded.hashes,"
        " duration_s = excluded.duration_s, created_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
        (video_id, FINGERPRINT_INTERVAL_S, encode(hashes), duration_s))
