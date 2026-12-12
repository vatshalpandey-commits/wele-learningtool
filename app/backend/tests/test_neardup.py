"""I9 fingerprint alignment (WF-02 section 2): shifted and re-encoded hash sequences, and the library search."""

from __future__ import annotations

import random
import sqlite3
from collections.abc import Callable

import pytest

from wele.vision import neardup


def lecture(n: int, seed: int = 1) -> list[int]:
    rng = random.Random(seed)
    return [rng.getrandbits(64) for _ in range(n)]


def reencode(hashes: list[int], bits: int, seed: int = 2) -> list[int]:
    """Flip ``bits`` random bits per hash: what a re-encode does to a pHash."""
    rng = random.Random(seed)
    out = []
    for h in hashes:
        for b in rng.sample(range(64), bits):
            h ^= 1 << b
        out.append(h)
    return out


def test_identical_sequences_align_at_zero() -> None:
    a = lecture(60)
    result = neardup.align(a, a)
    assert result is not None and (result.similarity, result.coverage, result.offset_steps) == (1.0, 1.0, 0)


@pytest.mark.parametrize("shift", [1, 3, 6])
def test_a_shifted_copy_is_found_at_its_offset(shift: int) -> None:
    original = lecture(90)
    copy = lecture(shift, seed=9) + original  # an intro of `shift` x 10 s was added
    result = neardup.align(copy, original)
    assert result is not None
    assert result.offset_steps in (shift, -shift)
    assert result.similarity == 1.0 and result.coverage == 1.0


def test_a_re_encoded_and_trimmed_copy_is_a_strong_match() -> None:
    original = lecture(120)
    copy = reencode(original[2:], bits=3)  # first 20 s cut, re-encoded
    result = neardup.align(copy, original)
    assert result is not None and result.offset_steps in (2, -2)
    assert result.similarity >= 0.9 and result.coverage >= 0.8


def test_a_different_video_is_not_similar() -> None:
    result = neardup.align(lecture(60, seed=1), lecture(60, seed=5))
    assert result is not None and result.similarity < 0.7


def test_a_shift_beyond_sixty_seconds_is_not_aligned() -> None:
    original = lecture(60)
    copy = lecture(9, seed=4) + original  # 90 s intro: outside +-60 s
    result = neardup.align(copy, original)
    assert result is None or result.similarity < 0.9


def test_encoding_round_trip() -> None:
    hashes = lecture(5)
    assert neardup.decode(neardup.encode(hashes)) == hashes
    assert len(neardup.encode(hashes)) == 80


def test_duration_windows() -> None:
    assert neardup.duration_window(300) == (240, 360)  # under 10 min: +-60 s
    assert neardup.duration_window(3600) == pytest.approx((3240, 3960))  # otherwise +-10 %


def test_find_match_searches_the_library_by_duration(db: sqlite3.Connection, make_video: Callable[..., str]) -> None:
    original = lecture(360)
    same = make_video(title="Original lecture")
    other = make_video(title="Other lecture")
    far = make_video(title="Same slides, much longer")
    neardup.store_fingerprint(db, same, original, 3600)
    neardup.store_fingerprint(db, other, lecture(360, seed=7), 3600)
    neardup.store_fingerprint(db, far, original + lecture(200, seed=8), 5600)  # outside +-10 %
    new = make_video(title="Re-upload")
    copy = reencode(original[1:], bits=2)
    neardup.store_fingerprint(db, new, copy, 3590)
    match = neardup.find_match(db, new, copy, 3590, threshold=0.9, min_coverage=0.8)
    assert match is not None and match.video_id == same and match.title == "Original lecture"
    assert match.similarity >= 0.9 and match.offset_s in (10.0, -10.0)
    assert neardup.find_match(db, new, lecture(359, seed=11), 3590, threshold=0.9, min_coverage=0.8) is None
