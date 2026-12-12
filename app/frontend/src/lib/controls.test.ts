import { describe, expect, it } from "vitest";
import { youtubeLinkProblem } from "@/lib/youtube";

// Bugs found by clicking every control against a running stack (STUDENT_EXPERIENCE_PLAN P-1, docs/audit/CONTROL_TABLE.md).

describe("youtubeLinkProblem", () => {
  it("accepts every video link form the server accepts", () => {
    for (const url of [
      "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
      "https://youtube.com/watch?feature=share&v=dQw4w9WgXcQ",
      "https://youtu.be/dQw4w9WgXcQ",
      "https://m.youtube.com/shorts/dQw4w9WgXcQ",
      "https://www.youtube.com/live/dQw4w9WgXcQ",
      "https://www.youtube.com/embed/dQw4w9WgXcQ",
      "https://music.youtube.com/watch?v=dQw4w9WgXcQ&list=PL123",
      "  https://youtu.be/dQw4w9WgXcQ  ",
    ]) expect(youtubeLinkProblem(url), url).toBeNull();
  });

  it("says why a playlist link is refused, instead of calling it not a YouTube link", () => {
    expect(youtubeLinkProblem("https://www.youtube.com/playlist?list=PL0123456789")).toBe("Playlists are not supported. Add one video at a time.");
  });

  it("tells a non-YouTube link and a link without a video apart", () => {
    expect(youtubeLinkProblem("https://example.com/video")).toBe("That is not a YouTube link.");
    expect(youtubeLinkProblem("not a link")).toBe("That is not a YouTube link.");
    expect(youtubeLinkProblem("https://www.youtube.com/@channel")).toBe("That link does not point to one YouTube video.");
  });
});

