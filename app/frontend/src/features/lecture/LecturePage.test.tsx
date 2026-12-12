import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Suspense } from "react";
import { MemoryRouter, Route, Routes, useNavigate, type NavigateFunction } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { VideoDetail, VideoSummary } from "@/contracts/_generated";

const toast = vi.hoisted(() => Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn(), info: vi.fn(), warning: vi.fn() }));
vi.mock("sonner", () => ({ toast, Toaster: () => null }));
const panelRenders = vi.hoisted(() => ({ count: 0, requests: null as null | { take: () => unknown } }));
vi.mock("@/features/ask", async (original) => {
  const { forwardRef } = await import("react");
  return { ...(await original<object>()), QuestionPanel: forwardRef(function QuestionPanel(props: { requests?: { take: () => unknown } }) {
    panelRenders.count += 1;
    panelRenders.requests = props.requests ?? null;
    return null;
  }) };
});

import { LectureRoute } from "@/app/App";
import { saveResume } from "@/lib/store/resume";
import { SHORTCUTS } from "@/lib/shortcuts";

function summary(id: string): VideoSummary {
  return {
    video_id: id, title: `Lecture ${id}`, status: "ready", progress: 1, duration_s: 600, primary_language: "en", languages: ["en"],
    source_type: "upload", poster_url: null, created_at: "2026-11-01T00:00:00Z", ready_at: "2026-11-01T00:00:00Z", chapters_ready: false,
    needs_input: null, active_job: null, last_error: null,
  };
}

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
}

/** The API for two ready lectures, `a` and `b`, with no slides, chapters, speech or questions yet. */
function fakeApi(opts: { chapters?: boolean | "failed" } = {}) {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = new URL(String(input), "http://localhost");
    const path = url.pathname.replace("/api/v1", "");
    const video = path.match(/^\/videos\/([^/]+)$/);
    if (video) return json({ video: summary(video[1]), media: {}, counts: { segments: 0, frames: 0, records: 0 }, storage_bytes: 1, pipeline_version: null } as unknown as VideoDetail);
    if (/\/frames$/.test(path)) return json({ video_id: "x", frames: [] });
    if (/\/chapters$/.test(path)) {
      if (opts.chapters === "failed") return json({ error: { code: "E_NOT_READY", message: "failed", details: { chapters_status: "failed" } } }, 409);
      return opts.chapters
        ? json({ video_id: "a", language: "en", video_summary: "A lecture.", chapters: [
          { chapter_id: "ch_001", start: 0, end: 60, start_hms: "00:00:00", title: "Backpropagation", summary: "The chain rule.", frame_ids: [] },
          { chapter_id: "ch_002", start: 60, end: 600, start_hms: "00:01:00", title: "Dropout", summary: "Forgetting on purpose.", frame_ids: [] },
        ] })
        : json({ error: { code: "E_NOT_READY", message: "not yet", details: { chapters_status: "pending" } } }, 409);
    }
    if (/\/transcript$/.test(path)) return json({ video_id: "x", view: "orig", status: "ready", job_id: null, segments: [] });
    if (path === "/qa/turns") return json({ items: [], next_cursor: null });
    if (path === "/settings") return json({});
    return json({ error: { code: "E_NOT_FOUND", message: path, details: {} } }, 404);
  }));
}

let navigate!: NavigateFunction;
function Navigator() {
  navigate = useNavigate();
  return null;
}

function renderLecture(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <Navigator />
        <Suspense fallback={null}>
          <Routes><Route path="/videos/:videoId" element={<LectureRoute />} /></Routes>
        </Suspense>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

/** jsdom's <video> keeps no time: give it one we can read back, as a browser has. */
function instrument(video: HTMLVideoElement): { time: () => number } {
  let time = 0;
  Object.defineProperty(video, "currentTime", { get: () => time, set: (v: number) => { time = v; }, configurable: true });
  Object.defineProperty(video, "duration", { get: () => 600, configurable: true });
  return { time: () => time };
}

beforeEach(() => {
  window.localStorage.clear();
  toast.mockClear();
  fakeApi();
});
afterEach(() => vi.unstubAllGlobals());

describe("C1: a citation into another lecture", () => {
  it("opens the other lecture at the cited moment, not at 0:00 or at the first lecture's resume point", async () => {
    saveResume("a", 120, 600); // lecture a continues from 2:00
    saveResume("b", 300, 600); // lecture b would continue from 5:00, but the link names 1:30
    renderLecture("/videos/a");
    await screen.findByTestId("video");
    toast.mockClear();

    act(() => navigate("/videos/b?t=90"));
    await waitFor(() => expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Lecture b"));
    const video = screen.getByTestId("video") as HTMLVideoElement;
    const clock = instrument(video);
    act(() => { video.dispatchEvent(new Event("loadedmetadata")); });

    expect(clock.time()).toBe(90);
    expect(toast.mock.calls.filter(([text]) => String(text).startsWith("Continuing from"))).toEqual([]);
  });
});

describe("H1: time ticks re-render only what shows the time", () => {
  it("20 ticks of playback do not render the question panel again", async () => {
    renderLecture("/videos/a");
    const video = (await screen.findByTestId("video")) as HTMLVideoElement;
    const clock = instrument(video);
    await act(async () => { await new Promise((r) => setTimeout(r, 50)); }); // let the lecture's data arrive
    const mounted = panelRenders.count;
    expect(mounted).toBeGreaterThan(0);
    for (let i = 1; i <= 20; i++) { // one tick at a time, as the browser sends them
      act(() => {
        video.currentTime = i * 0.25;
        video.dispatchEvent(new Event("timeupdate"));
      });
    }
    expect(clock.time()).toBe(5);
    expect(panelRenders.count).toBe(mounted);
  });
});

describe("F5: the lecture answers to exactly the keys of the map", () => {
  const press = (key: string) => {
    const event = new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true });
    act(() => { document.body.dispatchEvent(event); });
    return event.defaultPrevented;
  };

  async function openLecture() {
    Object.defineProperty(HTMLMediaElement.prototype, "play", { value: () => Promise.resolve(), configurable: true });
    Object.defineProperty(HTMLMediaElement.prototype, "pause", { value: () => undefined, configurable: true });
    renderLecture("/videos/a");
    await screen.findByTestId("video");
  }

  it("uses every listed key and the C alias, and leaves other keys alone", async () => {
    await openLecture();
    for (const shortcut of SHORTCUTS.filter((s) => s.scope === "lecture")) {
      for (const key of shortcut.match) {
        if (shortcut.id === "leave") press("z"); // Escape leaves focus mode, so enter it first
        expect(press(key), `${shortcut.id}: ${key}`).toBe(true);
        if (shortcut.id === "focus") press("z"); // and leave it again
      }
    }
    expect(press("c")).toBe(true);
    expect(press("q")).toBe(false);
  });

  it("with letter shortcuts off, letters do nothing and Space still plays", async () => {
    window.localStorage.setItem("wele.shortcuts", JSON.stringify("off"));
    await openLecture();
    expect(press("j")).toBe(false);
    expect(press("o")).toBe(false);
    expect(press(" ")).toBe(true);
    expect(press("ArrowRight")).toBe(true);
  });
});

describe("F3: a check after a chapter finished by watching", () => {
  async function watchFirstChapter() {
    fakeApi({ chapters: true });
    const pause = vi.fn();
    Object.defineProperty(HTMLMediaElement.prototype, "pause", { value: pause, configurable: true });
    renderLecture("/videos/a");
    const video = (await screen.findByTestId("video")) as HTMLVideoElement;
    await screen.findAllByText("Backpropagation");
    instrument(video);
    act(() => { video.dispatchEvent(new Event("loadedmetadata")); video.dispatchEvent(new Event("play")); });
    const tickTo = (from: number, to: number) => {
      for (let t = from; t <= to; t += 0.5) act(() => { video.currentTime = t; video.dispatchEvent(new Event("timeupdate")); });
    };
    return { tickTo, pause };
  }

  it("offers it once, without pausing; Not now removes it", async () => {
    const { tickTo, pause } = await watchFirstChapter();
    tickTo(0.5, 50);
    expect(screen.queryByTestId("check-offer")).toBeNull(); // 83 %: not done yet
    tickTo(50.5, 56);
    expect(screen.getByTestId("check-offer")).toHaveTextContent('Finished "Backpropagation". Check yourself with 2 questions.');
    expect(pause).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(document.body); // it does not take focus
    await userEvent.click(screen.getByRole("button", { name: "Not now" }));
    expect(screen.queryByTestId("check-offer")).toBeNull();
    tickTo(56.5, 59);
    expect(screen.queryByTestId("check-offer")).toBeNull(); // the chapter was already done: no second offer
  });

  it("never offers it when the learner switched checks off", async () => {
    window.localStorage.setItem("wele.chapter_checks", JSON.stringify(false));
    const { tickTo } = await watchFirstChapter();
    tickTo(0.5, 59);
    expect(screen.queryByTestId("check-offer")).toBeNull();
  });
});

describe("F4: Watch · Read", () => {
  const press = (key: string) => {
    const event = new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true });
    act(() => { document.body.dispatchEvent(event); });
    return event.defaultPrevented;
  };

  it("Read replaces the columns with reading mode, keeps the same video playing, and is remembered", async () => {
    renderLecture("/videos/a");
    const video = await screen.findByTestId("video");
    expect(screen.getByRole("tab", { name: "Watch" })).toHaveAttribute("aria-selected", "true");
    await userEvent.click(screen.getByRole("tab", { name: "Read" }));
    expect(await screen.findByTestId("reading-mode")).toBeInTheDocument();
    expect(screen.getByTestId("mini-player")).toBeInTheDocument();
    expect(screen.getByTestId("video")).toBe(video); // the same <video>: playback goes on
    expect(screen.queryByRole("tablist", { name: "Lecture panels" })).toBeNull();
    expect(screen.queryByRole("complementary", { name: "Questions" })).toBeNull();
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    expect(JSON.parse(window.localStorage.getItem("wele.layout") ?? "null")).toBe("read");
    await userEvent.click(screen.getByRole("button", { name: "Show video" }));
    expect(screen.queryByTestId("reading-mode")).toBeNull();
    expect(screen.getByTestId("video")).toBe(video);
    expect(JSON.parse(window.localStorage.getItem("wele.layout") ?? "null")).toBe("watch");
  });

  it("opens in Read when that was the last choice; an old study layout opens in Watch", async () => {
    window.localStorage.setItem("wele.layout", JSON.stringify("read"));
    const first = renderLecture("/videos/a");
    expect(await screen.findByTestId("reading-mode")).toBeInTheDocument();
    first.unmount();
    window.localStorage.setItem("wele.layout", JSON.stringify("study"));
    renderLecture("/videos/a");
    await screen.findByTestId("video");
    expect(screen.queryByTestId("reading-mode")).toBeNull();
    expect(screen.getByRole("tab", { name: "Watch" })).toHaveAttribute("aria-selected", "true");
  });

  it("R toggles it; in Read, / and the mini player's Ask open the Ask sheet", async () => {
    renderLecture("/videos/a");
    await screen.findByTestId("video");
    expect(press("r")).toBe(true);
    expect(screen.getByTestId("reading-mode")).toBeInTheDocument();
    expect(press("/")).toBe(true);
    expect(await screen.findByRole("dialog", { name: "Ask this lecture" })).toBeInTheDocument();
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await userEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(await screen.findByRole("dialog", { name: "Ask this lecture" })).toBeInTheDocument();
    await userEvent.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(press("r")).toBe(true);
    expect(screen.queryByTestId("reading-mode")).toBeNull();
  });
});

describe("F1: the outline on the lecture screen", () => {
  it("Ask about this chapter hands its question to the question panel", async () => {
    fakeApi({ chapters: true });
    renderLecture("/videos/a");
    await userEvent.click(await screen.findByRole("button", { name: "More about Dropout" }));
    await userEvent.click(screen.getByRole("button", { name: "Ask about this chapter" }));
    expect(panelRenders.requests?.take()).toEqual({ kind: "text", text: 'Explain the chapter "Dropout" of this lecture.', atS: 60 });
  });

  it("Check yourself starts a check in the chapter's row", async () => {
    fakeApi({ chapters: true });
    renderLecture("/videos/a");
    await userEvent.click(await screen.findByRole("button", { name: "More about Dropout" }));
    await userEvent.click(screen.getByRole("button", { name: "Check yourself" }));
    expect(await screen.findByRole("button", { name: "Try again" })).toBeInTheDocument(); // the fake API has no quiz endpoint
  });

  it("opens on Transcript when no outline could be made", async () => {
    fakeApi({ chapters: "failed" });
    renderLecture("/videos/a");
    await screen.findByTestId("video");
    await waitFor(() => expect(screen.getByRole("tab", { name: "Transcript" })).toHaveAttribute("aria-selected", "true"));
  });
});
