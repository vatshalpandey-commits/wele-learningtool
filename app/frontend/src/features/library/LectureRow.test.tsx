import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { VideoSummary } from "@/contracts/_generated";
import { readResumes, saveResume } from "@/lib/store/resume";

vi.mock("sonner", () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }) }));

import { LectureRow } from "./LectureRow";

function video(over: Partial<VideoSummary> = {}): VideoSummary {
  return {
    video_id: "a", title: "Thermodynamics", status: "ready", progress: 1, duration_s: 2530, primary_language: "en", languages: ["en"],
    source_type: "upload", poster_url: null, created_at: "2026-11-01T00:00:00Z", ready_at: null, chapters_ready: true, needs_input: null, active_job: null, last_error: null,
    ...over,
  } as VideoSummary;
}

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
}

function renderRow(v: VideoSummary, props: { selecting?: boolean; selected?: boolean; onSelect?: (id: string, shift: boolean) => void } = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <ul><LectureRow video={v} resume={readResumes()[v.video_id]} selecting={props.selecting ?? false} selected={props.selected ?? false} onSelect={props.onSelect ?? vi.fn()} /></ul>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  localStorage.clear();
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const path = new URL(String(input), "http://localhost").pathname.replace("/api/v1", "");
    if (path === "/videos/a/chapters") return json({ video_id: "a", language: "en", video_summary: "Heat, work and entropy.", chapters: [] });
    return json({ error: { code: "E_NOT_FOUND", message: path, details: {} } }, 404);
  }));
});
afterEach(() => vi.unstubAllGlobals());

describe("M4: a lecture's status, as a screen reader hears it", () => {
  it("is said in words with its percentage, never as the pipeline's status name", () => {
    renderRow(video({ status: "analyzing_frames", progress: 0.4 }));
    const row = screen.getByTestId("video-card");
    expect(row).toHaveTextContent("Reading the slides · 40%");
    expect(row.textContent).not.toContain("analyzing_frames");
    expect(row).toHaveAttribute("data-status", "analyzing_frames");
    expect(screen.getByRole("link", { name: "Thermodynamics" })).toHaveAttribute("href", "/jobs"); // getting ready: its progress is on Activity
  });
});

describe("a lecture row (AUDIT_AND_UI_BLUEPRINT 6.1)", () => {
  it("is closed, links to the lecture and shows language and duration", () => {
    renderRow(video());
    expect(screen.getByRole("link", { name: "Thermodynamics" })).toHaveAttribute("href", "/videos/a");
    expect(screen.getByTestId("video-card")).toHaveTextContent("English");
    expect(screen.getByTestId("video-card")).toHaveTextContent("42:10");
    expect(screen.getByRole("button", { name: "More about Thermodynamics" })).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByText("Rename")).toBeNull();
  });

  it("opens in place: the summary, where to continue and the actions", async () => {
    saveResume("a", 760, 2530);
    renderRow(video());
    await userEvent.click(screen.getByRole("button", { name: "More about Thermodynamics" }));
    expect(await screen.findByText("Heat, work and entropy.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Continue from 12:40" })).toHaveAttribute("href", "/videos/a");
    for (const name of ["Rename", "Share", "Delete"]) expect(screen.getByRole("button", { name })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Stop getting it ready" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Try again" })).toBeNull();
  });

  it("offers to stop a lecture that is getting ready", async () => {
    renderRow(video({ status: "transcribing", progress: 0.2, chapters_ready: false }));
    await userEvent.click(screen.getByRole("button", { name: "More about Thermodynamics" }));
    expect(screen.getByRole("button", { name: "Stop getting it ready" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Share" })).toBeNull();
  });

  it("a failed lecture is open, says what happened in one sentence and keeps the code in Details", () => {
    renderRow(video({ status: "failed", chapters_ready: false, last_error: { code: "E_PROBE_FAILED", message: "ffprobe exited 1" } as VideoSummary["last_error"] }));
    expect(screen.getByRole("button", { name: "More about Thermodynamics" })).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("alert")).toHaveTextContent("This file could not be read as a video. Try another copy of it.");
    expect(screen.getByText("Details")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
    expect(screen.getByTestId("video-card")).toHaveTextContent("Something went wrong");
  });

  it("a near duplicate asks for a decision instead of opening", async () => {
    renderRow(video({ status: "queued", needs_input: { matched_video_id: "b", matched_title: "Thermodynamics 1", similarity: 0.93 } as VideoSummary["needs_input"] }));
    expect(screen.getByTestId("video-card")).toHaveTextContent("This looks like a lecture you already have. Open it to decide.");
    expect(screen.queryByRole("link", { name: "Thermodynamics" })).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Thermodynamics" }));
    expect(await screen.findByRole("dialog")).toHaveTextContent("93% alike");
  });

  it("a file name asks for a real one", () => {
    renderRow(video({ title: "lec_04_final_v2" }));
    expect(screen.getByRole("button", { name: /Lecture name: lec_04_final_v2/ })).toHaveTextContent("Give this lecture a name");
  });

  it("in selection mode the lead is a checkbox and the title toggles the row", async () => {
    const onSelect = vi.fn();
    renderRow(video(), { selecting: true, selected: true, onSelect });
    const box = screen.getByRole("checkbox", { name: "Select Thermodynamics" });
    expect(box).toBeChecked();
    expect(screen.getByTestId("video-card")).toHaveAttribute("data-selected", "true");
    await userEvent.click(box);
    expect(onSelect).toHaveBeenLastCalledWith("a", false);
    await userEvent.click(screen.getByRole("button", { name: "Thermodynamics" }));
    expect(onSelect).toHaveBeenCalledTimes(2);
    await waitFor(() => expect(screen.queryByRole("link", { name: "Thermodynamics" })).toBeNull());
  });
});
