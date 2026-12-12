import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Job, VideoSummary } from "@/contracts/_generated";

vi.mock("sonner", () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }) }));

import { JobTracker } from "./JobTracker";

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
}

const job = {
  job_id: "j1", job_type: "ingest", video_id: "z", intake_id: null, status: "running", priority: 0, attempt: 1, current_stage: "asr", progress: 0.4,
  eta_s: 300, error: null, created_at: "2026-11-12T00:00:00Z", started_at: "2026-11-12T00:00:00Z", finished_at: null, stages: [],
} as unknown as Job;

beforeEach(() => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const path = new URL(String(input), "http://localhost").pathname.replace("/api/v1", "");
    if (path === "/jobs") return json({ items: [job], next_cursor: null });
    if (path === "/videos/z") return json({ video: { video_id: "z", title: "Lecture 37: Entropy" } as VideoSummary, media: {}, counts: {}, storage_bytes: 1, pipeline_version: null });
    return json({ error: { code: "E_NOT_FOUND", message: path, details: {} } }, 404);
  }));
});
afterEach(() => vi.unstubAllGlobals());

describe("ADR-0030: Activity can remove finished rows", () => {
  const at = (id: string, status: Job["status"], created: string, video: string) =>
    ({ ...job, job_id: id, status, video_id: video, current_stage: null, progress: 1, created_at: created, finished_at: created } as unknown as Job);
  const jobs = [
    { ...job, job_id: "now", video_id: "c" },
    at("old-fail", "failed", "2026-11-10T15:43:56.134Z", "a"),
    at("later-ok", "succeeded", "2026-11-17T15:10:25.672Z", "a"),
    at("still-failed", "failed", "2026-11-12T10:00:00.000Z", "b"),
  ];
  const videos = new Map(["a", "b", "c"].map((id) => [id, { video_id: id, title: `Lecture ${id.toUpperCase()}` } as VideoSummary]));

  beforeEach(() => {
    window.localStorage.clear();
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const path = new URL(String(input), "http://localhost").pathname.replace("/api/v1", "");
      if (path === "/jobs") return json({ items: jobs, next_cursor: null });
      return json({ error: { code: "E_NOT_FOUND", message: path, details: {} } }, 404);
    }));
  });

  function renderTracker(clearable: boolean) {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(<QueryClientProvider client={client}><MemoryRouter><JobTracker videos={videos} clearable={clearable} empty={<p>Nothing here</p>} /></MemoryRouter></QueryClientProvider>);
  }
  const statuses = () => screen.queryAllByTestId("job-row").map((row) => row.getAttribute("data-status"));

  it("hides a failure a later run fixed, and shows it again on request", async () => {
    const user = userEvent.setup();
    renderTracker(true);
    expect(await screen.findByText("1 older entry hidden")).toBeInTheDocument();
    expect(statuses()).toEqual(["running", "failed", "succeeded"]);
    await user.click(screen.getByRole("button", { name: "Show them" }));
    expect(statuses()).toEqual(["running", "failed", "failed", "succeeded"]);
    await user.click(screen.getByRole("button", { name: "Hide them again" }));
    expect(statuses()).toEqual(["running", "failed", "succeeded"]);
  });

  it("removes one finished row and remembers it; work in progress has no Remove", async () => {
    const user = userEvent.setup();
    renderTracker(true);
    await user.click(await screen.findByRole("button", { name: "Remove from this list" })); // the open failed row
    expect(statuses()).toEqual(["running", "succeeded"]);
    expect(screen.getByText("2 older entries hidden")).toBeInTheDocument();
    expect(JSON.parse(window.localStorage.getItem("wele.hidden_jobs") ?? "[]")).toEqual(["still-failed"]);
  });

  it("Clear finished leaves only the work in progress", async () => {
    const user = userEvent.setup();
    renderTracker(true);
    await user.click(await screen.findByRole("button", { name: "Clear finished" }));
    expect(statuses()).toEqual(["running"]);
    expect(screen.getByText("3 older entries hidden")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Clear finished" })).toBeNull();
  });

  it("a lecture that is getting ready lists everything, with nothing to remove", async () => {
    renderTracker(false);
    await screen.findAllByTestId("job-row");
    expect(statuses()).toEqual(["running", "failed", "failed", "succeeded"]);
    expect(screen.queryByRole("button", { name: "Clear finished" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Remove from this list" })).toBeNull();
  });
});

describe("M2: a lecture beyond the loaded pages", () => {
  it("is named by its own title on Activity, fetched for it", async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(<QueryClientProvider client={client}><MemoryRouter><JobTracker videos={new Map()} /></MemoryRouter></QueryClientProvider>);
    expect(await screen.findByText("Lecture 37: Entropy")).toBeInTheDocument();
  });
});
