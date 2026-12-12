import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  MAX_RANGES, PROGRESS_EVENT, coverage, emptyProgress, extend, isDone, lectureFraction, readProgress, saveProgress, toggleMarked,
} from "./progress";
import { forgetVideo } from "./resume";

beforeEach(() => window.localStorage.clear());

describe("F2: chapter progress", () => {
  it("extend joins stretches 2 s apart or less, and keeps them apart beyond that", () => {
    let p = extend(emptyProgress(), 10, 20);
    p = extend(p, 22, 30); // 2 s gap: one stretch
    expect(p.ranges).toEqual([[10, 30]]);
    p = extend(p, 40, 50); // 10 s gap: two
    expect(p.ranges).toEqual([[10, 30], [40, 50]]);
    p = extend(p, 25, 45); // bridges both
    expect(p.ranges).toEqual([[10, 50]]);
    expect(extend(p, 5, 5)).toBe(p); // nothing watched: unchanged
  });

  it("coverage is the share of a span that was watched", () => {
    const p = extend(extend(emptyProgress(), 0, 30), 60, 90);
    expect(coverage(p, 0, 60)).toBeCloseTo(0.5);
    expect(coverage(p, 0, 100)).toBeCloseTo(0.6);
    expect(coverage(p, 30, 60)).toBe(0);
  });

  it("a chapter is done at 90 % watched, or when marked by hand", () => {
    const chapter = { start: 100, end: 200 };
    expect(isDone(extend(emptyProgress(), 100, 189), chapter)).toBe(false);
    expect(isDone(extend(emptyProgress(), 100, 190), chapter)).toBe(true);
    expect(isDone({ ...emptyProgress(), marked: [100] }, chapter)).toBe(true);
  });

  it("lectureFraction counts done chapters; without chapters the lecture is one", () => {
    const p = extend(emptyProgress(), 0, 100);
    expect(lectureFraction(p, [{ start: 0, end: 100 }, { start: 100, end: 200 }])).toEqual({ done: 1, total: 2 });
    expect(lectureFraction(p, [], 100)).toEqual({ done: 1, total: 1 });
    expect(lectureFraction(p, [], null)).toEqual({ done: 0, total: 0 });
  });

  it("keeps at most 200 stretches, joining the two closest first", () => {
    let p = emptyProgress();
    for (let i = 0; i < MAX_RANGES + 1; i++) p = extend(p, i * 10, i * 10 + 5); // 5 s gaps everywhere
    p = extend(p, 3000, 3001.5); // one more, far away: 202 stretches, so the closest pairs join until 200 remain
    expect(p.ranges.length).toBe(MAX_RANGES);
    expect(p.ranges[p.ranges.length - 1]).toEqual([3000, 3002]);
  });

  it("clips stretches beyond a new, shorter duration when read", () => {
    saveProgress("v1", extend(extend(emptyProgress(), 0, 50), 80, 120));
    expect(readProgress("v1", 100).ranges).toEqual([[0, 50], [80, 100]]);
    expect(readProgress("v1", 60).ranges).toEqual([[0, 50]]);
  });

  it("saves, marks, tells the screens, and is forgotten with the lecture", () => {
    const heard = vi.fn();
    window.addEventListener(PROGRESS_EVENT, heard);
    expect(saveProgress("v1", extend(emptyProgress(), 0, 10))).toBe(true);
    expect(toggleMarked("v1", 120.4).marked).toEqual([120]);
    expect(toggleMarked("v1", 120).marked).toEqual([]);
    expect(heard).toHaveBeenCalledTimes(3);
    expect(readProgress("v1").ranges).toEqual([[0, 10]]);
    forgetVideo("v1");
    expect(window.localStorage.getItem("wele.progress.v1")).toBeNull();
    window.removeEventListener(PROGRESS_EVENT, heard);
  });
});
