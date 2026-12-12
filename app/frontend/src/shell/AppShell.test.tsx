import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, useNavigate, type NavigateFunction } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { SseEvent, VideoSummary } from "@/contracts/_generated";

const toast = vi.hoisted(() => Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn(), info: vi.fn(), warning: vi.fn() }));
vi.mock("sonner", () => ({ toast, Toaster: () => null }));

import { App } from "@/app/App";
import { hub } from "@/api/events";

/** The browser's EventSource, counted: H4 is about how many the app opens. */
class FakeSource {
  static all: FakeSource[] = [];
  listeners = new Map<string, ((e: MessageEvent<string>) => void)[]>();
  closed = false;
  onerror: ((e: Event) => void) | null = null;
  onopen: ((e: Event) => void) | null = null;
  constructor(readonly url: string) { FakeSource.all.push(this); }
  addEventListener(type: string, listener: (e: MessageEvent<string>) => void) { this.listeners.set(type, [...(this.listeners.get(type) ?? []), listener]); }
  close() { this.closed = true; }
  emit(event: SseEvent) { for (const l of this.listeners.get(event.type) ?? []) l({ data: JSON.stringify(event) } as MessageEvent<string>); }
}
const open = () => FakeSource.all.filter((s) => !s.closed);

function summary(id: string, title: string): VideoSummary {
  return {
    video_id: id, title, status: "ready", progress: 1, duration_s: 600, primary_language: "en", languages: ["en"], source_type: "upload",
    poster_url: null, created_at: "2026-11-01T00:00:00Z", ready_at: "2026-11-01T00:00:00Z", chapters_ready: false, needs_input: null, active_job: null, last_error: null,
  };
}

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
}

beforeEach(() => {
  FakeSource.all = [];
  toast.mockClear();
  toast.success.mockClear();
  vi.stubGlobal("EventSource", FakeSource);
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const path = new URL(String(input), "http://localhost").pathname.replace("/api/v1", "");
    if (path === "/setup/status") return json({ setup_complete: true });
    if (path === "/videos") return json({ items: [summary("a", "Lecture a")], next_cursor: null });
    const video = path.match(/^\/videos\/([^/]+)$/);
    if (video) return json({ video: summary(video[1], `Lecture ${video[1]}`), media: {}, counts: { segments: 0, frames: 0, records: 0 }, storage_bytes: 1, pipeline_version: null });
    if (/\/frames$/.test(path)) return json({ video_id: "x", frames: [] });
    if (/\/transcript$/.test(path)) return json({ video_id: "x", view: "orig", status: "ready", job_id: null, segments: [] });
    if (path === "/jobs" || path === "/qa/turns" || path === "/quiz/cards") return json({ items: [], next_cursor: null });
    if (path === "/backups" || path === "/models") return json([]);
    return json({ error: { code: "E_NOT_FOUND", message: path, details: {} } }, 404);
  }));
});
afterEach(() => {
  hub.close();
  vi.unstubAllGlobals();
});

let navigate!: NavigateFunction;
function Navigator() {
  navigate = useNavigate();
  return null;
}

function renderApp(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}><Navigator /><App /></MemoryRouter>
    </QueryClientProvider>,
  );
}

const ready = (id: number, videoId: string): SseEvent => ({
  id, type: "status_changed", created_at: "2026-11-12T10:00:00Z", video_id: videoId, job_id: null, intake_id: null, turn_id: null,
  data: { scope: "video", old: "indexing", new: "ready" },
});

describe("H4: one event stream for the whole app", () => {
  it("opens one EventSource and keeps it across three route changes", async () => {
    renderApp("/");
    await screen.findByRole("navigation", { name: "Main" });
    for (const to of ["/jobs", "/settings", "/storage"]) {
      act(() => navigate(to));
      await waitFor(() => expect(screen.getAllByRole("heading", { level: 1 }).length).toBeGreaterThan(0));
    }
    expect(FakeSource.all).toHaveLength(1);
    expect(FakeSource.all[0].url).toBe("/api/v1/events");
  });

  it("raises the ready toast on /settings", async () => {
    renderApp("/settings");
    await screen.findByRole("navigation", { name: "Main" });
    await waitFor(() => expect(open()).toHaveLength(1));
    act(() => open()[0].emit(ready(101, "z")));
    expect(toast.success).toHaveBeenCalledWith(expect.stringMatching(/is ready$/));
  });

  it("raises the ready toast for another lecture while a lecture is open", async () => {
    renderApp("/videos/a");
    await screen.findByTestId("video");
    await waitFor(() => expect(open().length).toBeGreaterThan(0));
    // The server ANDs its filters: a stream opened for video a never carries video z's events.
    const delivered = open().filter((s) => !new URL(s.url, "http://localhost").searchParams.has("video_id"));
    act(() => delivered.forEach((s) => s.emit(ready(102, "z"))));
    expect(toast.success).toHaveBeenCalledWith(expect.stringMatching(/is ready$/));
  });
});

describe("D6: landmarks", () => {
  it("has one main and one Main navigation, on Learn and on a lecture", async () => {
    renderApp("/");
    await screen.findByRole("navigation", { name: "Main" });
    expect(document.querySelectorAll("main")).toHaveLength(1);
    expect(screen.getAllByRole("navigation", { name: "Main" })).toHaveLength(1);
    act(() => navigate("/videos/a"));
    await screen.findByTestId("video");
    expect(document.querySelectorAll("main")).toHaveLength(1);
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
  });
});
