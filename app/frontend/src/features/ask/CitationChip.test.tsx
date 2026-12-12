import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { Citation } from "@/contracts/_generated";
import { TooltipProvider } from "@/design";
import { CitationChip } from "./CitationChip";

const citation: Citation = {
  key: "E1", kind: "record", video_id: "v1", video_title: null, record_id: "r1", chapter_id: null, content_type: "audio_transcript", start: 54, end: 57,
  start_hms: "00:00:54", end_hms: "00:00:57", frame_id: null, thumb_url: null, segment_refs: [],
};

describe("M15: one tooltip provider for the whole app", () => {
  it("a chip has no provider of its own: it needs the app's", () => {
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    expect(() => render(<QueryClientProvider client={new QueryClient()}><CitationChip citation={citation} onCitation={vi.fn()} /></QueryClientProvider>)).toThrow();
    vi.restoreAllMocks();
  });

  it("works under the app's provider", () => {
    render(<QueryClientProvider client={new QueryClient()}><TooltipProvider><CitationChip citation={citation} onCitation={vi.fn()} /></TooltipProvider></QueryClientProvider>);
    expect(screen.getByRole("button", { name: "Play from 00:54" })).toBeInTheDocument();
  });
});
