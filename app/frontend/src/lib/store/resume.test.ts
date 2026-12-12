import { beforeEach, describe, expect, it } from "vitest";
import { readResume, resumePoint, saveResume } from "./resume";

beforeEach(() => window.localStorage.clear());

describe("resume positions", () => {
  it("remembers where a video was left", () => {
    expect(readResume("v1")).toBeNull();
    saveResume("v1", 300.4, 1200, 1000);
    expect(readResume("v1")).toEqual({ t: 300, d: 1200, at: 1000 });
    expect(resumePoint(readResume("v1"))).toBe(300);
  });

  it("starts from the beginning when the video was barely started or is finished", () => {
    saveResume("a", 4, 600);
    saveResume("b", 595, 600);
    expect(resumePoint(readResume("a"))).toBeNull();
    expect(resumePoint(readResume("b"))).toBeNull();
    expect(resumePoint(null)).toBeNull();
  });

  it("ignores positions without a duration", () => {
    saveResume("v1", 30, 0);
    expect(readResume("v1")).toBeNull();
  });
});

