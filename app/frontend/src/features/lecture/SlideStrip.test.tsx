import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { FrameSummary } from "@/contracts/_generated";
import { createTimeStore } from "./player/timeStore";
import { SlideStrip } from "./SlideStrip";

const frames: FrameSummary[] = [0, 1, 2].map((n) => ({
  frame_id: `kf_0000${n}`, span_start: n * 20, span_end: n * 20 + 20, start_hms: "00:00:00", end_hms: "00:00:00", visual_kind: "slide", thumb_url: `/t/${n}`, image_url: `/i/${n}`, has_ocr: true,
}));

/** Elements a Tab key stops at. */
const stops = (root: HTMLElement) => [...root.querySelectorAll<HTMLElement>("button, a[href], input, [tabindex]")].filter((el) => el.getAttribute("tabindex") !== "-1");

describe("H5: the slide strip is one tab stop", () => {
  it("has one tab stop, the slide on screen; the arrows move it and Enter opens the slide", () => {
    const onOpen = vi.fn();
    const { container } = render(<SlideStrip player={{ store: createTimeStore(25) }} frames={frames} pinnedId={null} onOpen={onOpen} />);
    expect(stops(container)).toHaveLength(1);
    const first = stops(container)[0];
    expect(first).toHaveAttribute("aria-label", "Slide at 00:20");
    first.focus();
    fireEvent.keyDown(first, { key: "ArrowRight" });
    expect(stops(container)).toHaveLength(1);
    expect(document.activeElement).toHaveAttribute("aria-label", "Slide at 00:40");
    fireEvent.keyDown(document.activeElement!, { key: "Enter" });
    expect(onOpen).toHaveBeenCalledWith(frames[2]);
    expect(screen.getByRole("listbox", { name: "Slides" })).toHaveAttribute("aria-orientation", "horizontal");
  });
});
