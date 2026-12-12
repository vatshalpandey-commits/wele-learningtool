"""I1 gating on synthetic frame sequences (WF-02 section 3): static slide, progressive bullets, a slide change,
camera motion, the frame budget and the span rules."""

from __future__ import annotations

import numpy as np
import pytest
from vision_fixtures import grey, motion, slide

from wele.vision.candidates import phash
from wele.vision.gating import (
    Candidate,
    GateParams,
    KeptFrame,
    apply_budget,
    changed_blocks,
    finish_spans,
    frame_budget,
    gate,
    ssim,
)

P = GateParams()


def seq(images: list[tuple[np.ndarray, float]], step: float = 2.0) -> list[Candidate]:
    """Candidates every ``step`` seconds: each (image, seconds on screen)."""
    out: list[Candidate] = []
    t = 0.0
    for image, seconds in images:
        end = t + seconds
        while t < end - 1e-9:
            out.append(Candidate(t=round(t, 3), origin="interval", phash=phash(image), image_data=image, index=len(out)))
            t += step
    return out


def test_a_static_slide_is_one_frame_spanning_the_video() -> None:
    kept = gate(seq([(grey(slide(1)), 120)]), 120.0, P)
    assert len(kept) == 1
    assert (kept[0].span_start, kept[0].span_end) == (0.0, 120.0)
    assert kept[0].ssim_to_previous is None


def test_re_encoding_noise_is_still_a_duplicate() -> None:
    base = grey(slide(2)).astype(np.int16)
    rng = np.random.default_rng(0)
    frames = [(np.clip(base + rng.normal(0, 2, base.shape), 0, 255).astype(np.uint8), 2) for _ in range(20)]
    assert len(gate(seq(frames), 40.0, P)) == 1


def test_progressive_bullets_are_one_frame_with_the_fullest_image() -> None:
    steps = [grey(slide(3, bullets=n)) for n in range(0, 5)]
    kept = gate(seq([(image, 8) for image in steps]), 40.0, P)
    assert len(kept) == 1
    assert np.array_equal(kept[0].rep.image, steps[-1])
    assert (kept[0].span_start, kept[0].span_end) == (0.0, 40.0)


def test_one_slide_change_gives_two_frames_with_adjacent_spans() -> None:
    kept = gate(seq([(grey(slide(4)), 30), (grey(slide(5)), 30)]), 60.0, P)
    assert len(kept) == 2
    assert [(k.span_start, k.span_end) for k in kept] == [(0.0, 30.0), (30.0, 60.0)]
    assert kept[1].ssim_to_previous is not None and kept[1].ssim_to_previous < P.ssim_build_min


def test_camera_motion_forces_a_frame_every_30_seconds() -> None:
    frames = [(grey(motion(t)), 2) for t in np.arange(0, 120, 2)]
    kept = gate(seq(frames), 120.0, P)
    assert [k.span_start for k in kept] == [0.0, 30.0, 60.0, 90.0]
    assert kept[-1].span_end == 120.0


def test_a_flash_shorter_than_two_seconds_is_merged_into_its_neighbour() -> None:
    a, flash = grey(slide(6)), grey(slide(7))
    kept = gate(seq([(a, 10), (flash, 2), (a, 10)]), 22.0, P)
    assert len(kept) == 1
    assert kept[0].span_end == 22.0


def test_motion_after_a_slide_then_a_new_slide() -> None:
    frames = [(grey(slide(8)), 20)] + [(grey(motion(t)), 2) for t in range(20, 30, 2)] + [(grey(slide(9)), 20)]
    kept = gate(seq(frames), 50.0, P)
    assert [k.span_start for k in kept] == [0.0, 30.0]
    assert kept[0].span_end == 30.0  # the motion merged into the first slide; its span ends where the next begins


def test_more_frames_than_the_budget_are_capped() -> None:
    slides = [(grey(slide(n)), 6) for n in range(10, 20)]
    assert frame_budget(60.0, P) == 4
    kept = gate(seq(slides), 60.0, P)
    assert len(kept) == 4
    assert kept[0].span_start == 0.0 and kept[-1].span_end == 60.0
    for previous, frame in zip(kept, kept[1:]):  # spans stay contiguous after merging
        assert previous.span_end == frame.span_start


def test_the_budget_keeps_the_most_distinct_frames() -> None:
    def frame(h: int, t: float) -> KeptFrame:
        return KeptFrame(Candidate(t=t, origin="interval", phash=h), t, t)

    frames = [frame(0x0, 0), frame(0x1, 10), frame(0xFFFF_FFFF, 20), frame(0xFFFF_FFFF_0000_0000, 30)]
    kept = apply_budget(frames, 3)
    assert [k.rep.phash for k in kept][1:] == [0xFFFF_FFFF, 0xFFFF_FFFF_0000_0000]  # 0x0 and 0x1 are one bit apart
    assert kept[0].rep.phash in (0x0, 0x1)
    assert (kept[0].span_start, kept[0].last_t) == (0, 10)  # the merged span covers both


def test_span_end_is_last_absorbed_plus_interval_but_never_past_the_next_frame() -> None:
    frames = [KeptFrame(Candidate(0, "scene", 0), 0.0, 4.0), KeptFrame(Candidate(5, "scene", 0), 5.0, 9.0)]
    finish_spans(frames, 10.0, 2.0)
    assert [(f.span_start, f.span_end) for f in frames] == [(0.0, 5.0), (5.0, 10.0)]


def test_block_change_and_ssim_helpers() -> None:
    a = grey(slide(1))
    assert changed_blocks(a, a) == 0.0
    assert ssim(a, a) == pytest.approx(1.0)
    b = a.copy()
    b[:16, :16] = 255 - b[:16, :16]
    assert changed_blocks(a, b) == pytest.approx(1 / ((360 // 16) * (640 // 16)))


# ADR-0014: a build step must add content ----------------------------------------------------------------

def test_slides_on_one_template_stay_separate_frames() -> None:
    from vision_fixtures import TEMPLATE_DECK, template_slide

    kept = gate(seq([(grey(template_slide(t, l)), 20) for t, l in TEMPLATE_DECK]), 80.0, P)
    assert [k.span_start for k in kept] == [0.0, 20.0, 40.0, 60.0]


def test_lines_appearing_on_a_template_slide_are_one_build_frame() -> None:
    from vision_fixtures import TEMPLATE_DECK, template_slide

    title, lines = TEMPLATE_DECK[0]
    steps = [grey(template_slide(title, lines[:n])) for n in range(len(lines) + 1)]
    kept = gate(seq([(image, 6) for image in steps]), 24.0, P)
    assert len(kept) == 1 and np.array_equal(kept[0].rep.image, steps[-1])


def test_the_additive_share() -> None:
    from vision_fixtures import TEMPLATE_DECK, template_slide

    from wele.vision.gating import block_changes

    title, lines = TEMPLATE_DECK[0]
    before, after = grey(template_slide(title, lines[:1])), grey(template_slide(title, lines[:2]))
    assert block_changes(after, before)[1] == 1.0  # the new line landed on blank background
    other = grey(template_slide(*TEMPLATE_DECK[1]))
    changed, additive = block_changes(other, after)
    assert changed < P.build_max_changed_blocks and additive < P.build_min_additive  # looks small, but replaces text
    assert block_changes(before, before) == (0.0, 1.0)


def test_a_moving_mouse_pointer_over_text_is_still_a_duplicate() -> None:
    from PIL import ImageDraw
    from vision_fixtures import TEMPLATE_DECK, template_slide

    frames = []
    for i in range(10):
        image = template_slide(*TEMPLATE_DECK[0])
        x, y = 200 + 60 * i, 190 + 20 * (i % 3)  # over the text lines, not on blank space
        ImageDraw.Draw(image).polygon([(x, y), (x, y + 30), (x + 9, y + 23), (x + 20, y + 22)], fill="black", outline="white")
        frames.append((grey(image), 2))
    assert len(gate(seq(frames), 20.0, P)) == 1
