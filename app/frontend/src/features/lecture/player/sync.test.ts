import { describe, expect, it } from "vitest";
import type { FrameSummary } from "@/contracts/_generated";
import { activeChapterIndex, activeFrame, activeSegmentIndex, bandsFromFrames, clampTime } from "./sync";

const segments = [0, 5, 10, 15.5, 30].map((start) => ({ start }));

describe("transcript sync", () => {
  it("selects the segment whose start <= t < the next segment's start", () => {
    expect(activeSegmentIndex(segments, 0)).toBe(0);
    expect(activeSegmentIndex(segments, 4.99)).toBe(0);
    expect(activeSegmentIndex(segments, 5)).toBe(1);
    expect(activeSegmentIndex(segments, 15.49)).toBe(2);
    expect(activeSegmentIndex(segments, 15.5)).toBe(3);
    expect(activeSegmentIndex(segments, 9999)).toBe(4); // the last segment stays active to the end
  });

  it("has no active segment before the first one starts, or in an empty transcript", () => {
    expect(activeSegmentIndex([{ start: 3 }], 2)).toBe(-1);
    expect(activeSegmentIndex([], 10)).toBe(-1);
  });

  it("clamps seeks into the video", () => {
    expect(clampTime(-4, 100)).toBe(0);
    expect(clampTime(140, 100)).toBe(100);
    expect(clampTime(50, null)).toBe(50);
  });
});

const frame = (id: string, start: number, end: number, kind: FrameSummary["visual_kind"] = "slide"): FrameSummary => ({
  frame_id: id, span_start: start, span_end: end, start_hms: "00:00:00", end_hms: "00:00:00", visual_kind: kind,
  thumb_url: `/media/frames/v/${id}/thumb`, image_url: `/media/frames/v/${id}`, has_ocr: true,
});

describe("frames and chapters follow playback", () => {
  const frames = [frame("kf_00001", 0, 25), frame("kf_00002", 25, 60, "code"), frame("kf_00003", 60, 75, "chart")];

  it("finds the frame whose span contains t", () => {
    expect(activeFrame(frames, 0)?.frame_id).toBe("kf_00001");
    expect(activeFrame(frames, 24.9)?.frame_id).toBe("kf_00001");
    expect(activeFrame(frames, 25)?.frame_id).toBe("kf_00002");
    expect(activeFrame(frames, 75)).toBeNull();
  });

  it("finds the current chapter", () => {
    const chapters = [{ start: 0, end: 25 }, { start: 25, end: 60 }, { start: 60, end: 75 }];
    expect(activeChapterIndex(chapters, 30)).toBe(1);
    expect(activeChapterIndex(chapters, 0)).toBe(0);
  });

  it("builds the heatmap bands from the frame spans (I17)", () => {
    const bands = bandsFromFrames(frames, 75);
    expect(bands.map((b) => [b.frameId, b.kind, b.start, b.end])).toEqual([
      ["kf_00001", "slide", 0, 25], ["kf_00002", "code", 25, 60], ["kf_00003", "chart", 60, 75],
    ]);
    // position and width are the span as a fraction of the duration
    expect(bands[1].left).toBeCloseTo(25 / 75);
    expect(bands[1].width).toBeCloseTo(35 / 75);
    expect(bands[0].left + bands[0].width).toBeCloseTo(bands[1].left); // spans that touch give bands that touch
    expect(bands[2].thumbUrl).toBe("/media/frames/v/kf_00003/thumb");
  });

  it("keeps bands inside the video and builds none without a duration", () => {
    const [band] = bandsFromFrames([frame("kf_00009", 70, 90)], 75);
    expect(band.left + band.width).toBeLessThanOrEqual(1);
    expect(bandsFromFrames(frames, 0)).toEqual([]);
  });
});
