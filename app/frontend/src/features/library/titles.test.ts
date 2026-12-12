import { describe, expect, it } from "vitest";
import { looksLikeFileName } from "./titles";

describe("home", () => {
  it("spots titles that are file names", () => {
    for (const t of ["videoplayback", "untitled (3)", "IMG_2041", "VID_20251103", "3f2a9c1e-77aa"]) expect(looksLikeFileName(t), t).toBe(true);
    for (const t of ["Lecture 4: Backpropagation", "गणित का परिचय"]) expect(looksLikeFileName(t), t).toBe(false);
  });
});

describe("H7: one-word titles", () => {
  it("are names, not file names", () => {
    for (const t of ["Thermodynamics", "ऊष्मागतिकी", "Lecture 4"]) expect(looksLikeFileName(t), t).toBe(false);
  });

  it("while real file names are still spotted", () => {
    for (const t of ["videoplayback", "IMG_1234", "lec_04_final_v2", "a1b2c3d4-e5f6", "week3.mp4"]) expect(looksLikeFileName(t), t).toBe(true);
  });
});
