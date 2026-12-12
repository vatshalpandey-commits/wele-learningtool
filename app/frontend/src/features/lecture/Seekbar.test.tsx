import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { FrameSummary } from "@/contracts/_generated";
import { createStore, createTimeStore } from "./player/timeStore";
import { Seekbar } from "./Seekbar";

const frame = (n: number, start: number, end: number): FrameSummary => ({
  frame_id: `kf_0000${n}`, span_start: start, span_end: end, start_hms: "00:00:00", end_hms: "00:00:00", visual_kind: "slide", thumb_url: `/t/${n}`, image_url: `/i/${n}`, has_ocr: true,
});

describe("H5: the slide bands under the seek bar", () => {
  it("are decoration: no button inside them", () => {
    const player = { store: createTimeStore(30), state: createStore({ duration: 75, playing: false, volume: 1, muted: false, rate: 1 }) };
    render(<Seekbar player={player} chapters={[]} frames={[frame(1, 0, 25), frame(2, 25, 60)]} onSeek={vi.fn()} />);
    expect(within(screen.getByTestId("seekbar")).queryAllByRole("button")).toEqual([]);
  });
});
