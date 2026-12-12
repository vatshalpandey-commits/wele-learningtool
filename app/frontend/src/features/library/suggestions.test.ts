import { describe, expect, it } from "vitest";
import type { Chapters, VideoSummary } from "@/contracts/_generated";
import { suggestionsFor } from "./suggestions";

describe("home", () => {
  it("suggests lectures and chapters that match, with a link to the moment", () => {
    const videos = [{ video_id: "v1", title: "Gradient descent", status: "ready" }, { video_id: "v2", title: "Not ready", status: "indexing" }] as VideoSummary[];
    const chapters = [{ video_id: "v1", chapters: [{ chapter_id: "c1", start: 25.4, end: 60, title: "A worked example" }] }] as unknown as Chapters[];
    expect(suggestionsFor("grad", videos, chapters).map((x) => x.to)).toEqual(["/videos/v1"]);
    expect(suggestionsFor("worked", videos, chapters)).toEqual([expect.objectContaining({ label: "A worked example", to: "/videos/v1?t=25" })]);
    expect(suggestionsFor("n", videos, chapters)).toEqual([]); // one letter is not a search
  });
});
