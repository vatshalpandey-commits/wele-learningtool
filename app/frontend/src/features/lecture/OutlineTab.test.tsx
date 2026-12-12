import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ERROR_MESSAGES } from "@/lib/messages";
const state = vi.hoisted(() => ({ writing: null as string | null }));
vi.mock("@/features/quiz", () => ({ useCheckWriting: () => state.writing }));

import { ChaptersTab, firstFrameOf } from "./OutlineTab";
import { createTimeStore } from "./player/timeStore";

afterEach(() => { vi.unstubAllGlobals(); state.writing = null; });
beforeEach(() => localStorage.clear());

const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
const chapter = (n: number, start: number, end: number, title: string) => ({
  chapter_id: `ch_00${n}`, start, end, start_hms: "00:00:00", title, summary: `About ${title}.`, frame_ids: [],
});
const CHAPTERS = [chapter(1, 0, 495, "Introduction"), chapter(2, 495, 1500, "Backpropagation"), chapter(3, 1500, 2530, "Gradient descent")];
const FRAMES = [{ frame_id: "f1", span_start: 600, span_end: 700, start_hms: "", end_hms: "", visual_kind: "slide", thumb_url: "/thumb/f1.jpg", image_url: "/img/f1.jpg", has_ocr: true }];

function api(chapters: Response | (() => Response) = json({ video_id: "v1", language: "en", video_summary: "Heat and work.", chapters: CHAPTERS })) {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const path = new URL(String(input), "http://localhost").pathname.replace("/api/v1", "");
    if (path === "/videos/v1/chapters") return typeof chapters === "function" ? chapters() : chapters.clone();
    if (path === "/videos/v1/frames") return json({ video_id: "v1", frames: FRAMES });
    return json({ error: { code: "E_NOT_FOUND", message: path, details: {} } }, 404);
  }));
}

function renderTab(props: Partial<React.ComponentProps<typeof ChaptersTab>> = {}) {
  const store = createTimeStore();
  const onSeek = vi.fn();
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><ChaptersTab videoId="v1" lang="en" player={{ store }} onSeek={onSeek} {...props} /></QueryClientProvider>);
  return { store, onSeek };
}

describe("M9: the chapters did not load", () => {
  it("says so in a sentence, with the raw message only under Details", async () => {
    api(json({ error: { code: "E_INTERNAL", message: "KeyError: 'chapters' in chaptering.py", details: {} } }, 500));
    renderTab();
    const alert = await screen.findByRole("alert", {}, { timeout: 6000 });
    expect(alert).toHaveTextContent(ERROR_MESSAGES.E_INTERNAL);
    expect(alert.querySelector("details")).toHaveTextContent("KeyError: 'chapters' in chaptering.py");
  });
});

describe("F1: the outline as an accordion", () => {
  it("shows the lecture summary, how many chapters are done, and every chapter closed", async () => {
    api();
    renderTab();
    expect(await screen.findByText("Heat and work.")).toBeInTheDocument();
    expect(screen.getByTestId("outline-progress")).toHaveTextContent("0 of 3 chapters");
    const rows = screen.getAllByRole("listitem");
    expect(rows).toHaveLength(3);
    for (const row of rows) expect(within(row).getByRole("button", { name: /^More about/ })).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByText("About Introduction.")).toBeNull();
  });

  it("the title seeks and does not open; the plus button opens one row at a time", async () => {
    api();
    const { onSeek } = renderTab();
    await userEvent.click(await screen.findByRole("button", { name: "Backpropagation, play from 08:15" }));
    expect(onSeek).toHaveBeenCalledWith(495);
    expect(screen.queryByText("About Backpropagation.")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "More about Backpropagation" }));
    expect(screen.getByText("About Backpropagation.")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "More about Introduction" }));
    expect(screen.getByText("About Introduction.")).toBeInTheDocument();
    expect(screen.queryByText("About Backpropagation.")).toBeNull(); // one open at a time
  });

  it("an open row has the summary, the first slide of the chapter, and the text actions", async () => {
    api();
    const requests = { push: vi.fn() };
    const { onSeek } = renderTab({ requests });
    await userEvent.click(await screen.findByRole("button", { name: "More about Backpropagation" }));
    const row = screen.getByText("About Backpropagation.").closest("li")!;
    const img = await within(row).findByRole("presentation", {}, { timeout: 3000 }).catch(() => row.querySelector("img"));
    expect((img as HTMLElement).getAttribute("src")).toBe("/thumb/f1.jpg"); // the slide at 10:00 is inside 08:15 to 25:00
    expect(img).toHaveAttribute("width", "160");
    await userEvent.click(within(row).getByRole("button", { name: "Play from 08:15" }));
    expect(onSeek).toHaveBeenCalledWith(495);
    await userEvent.click(within(row).getByRole("button", { name: "Ask about this chapter" }));
    expect(requests.push).toHaveBeenCalledWith({ kind: "text", text: 'Explain the chapter "Backpropagation" of this lecture.', atS: 495 });
    expect(within(row).queryByRole("button", { name: "Check yourself" })).toBeNull(); // not wired: not shown
  });

  it("the chapter playing now says so, and a chapter watched to the end says Done", async () => {
    api();
    localStorage.setItem("wele.progress.v1", JSON.stringify({ v: 1, ranges: [[0, 480]], marked: [], at: Date.now() }));
    const { store } = renderTab();
    await screen.findByText("Heat and work.");
    act(() => store.set(600));
    const rows = screen.getAllByRole("listitem");
    expect(within(rows[0]).getByText("Done")).toBeInTheDocument();
    expect(within(rows[1]).getByText("Playing now")).toBeInTheDocument();
    expect(rows[1]).toHaveAttribute("aria-current", "true");
    expect(screen.getByTestId("outline-progress")).toHaveTextContent("1 of 3 chapters");
  });

  it("Mark as done and Mark as not done change the count", async () => {
    api();
    renderTab();
    await userEvent.click(await screen.findByRole("button", { name: "More about Gradient descent" }));
    await userEvent.click(screen.getByRole("button", { name: "Mark as done" }));
    expect(await screen.findByRole("button", { name: "Mark as not done" })).toBeInTheDocument();
    expect(screen.getByTestId("outline-progress")).toHaveTextContent("1 of 3 chapters");
    await userEvent.click(screen.getByRole("button", { name: "Mark as not done" }));
    expect(screen.getByTestId("outline-progress")).toHaveTextContent("0 of 3 chapters");
  });

  it("Check yourself is offered when wired, and disabled with its reason while another check is written", async () => {
    api();
    const onCheck = vi.fn();
    const { store } = renderTab({ onCheck });
    await userEvent.click(await screen.findByRole("button", { name: "More about Introduction" }));
    const button = screen.getByRole("button", { name: "Check yourself" });
    await userEvent.click(button);
    expect(onCheck).toHaveBeenCalledWith(expect.objectContaining({ title: "Introduction" }));
    state.writing = "v1:495";
    act(() => store.set(600)); // a render of the tab (the chapter changed) picks the new state up
    expect(button).toBeDisabled();
    expect(button).toHaveAttribute("title", "A check is already being written");
  });

  it("opens the row whose check is being shown, and renders the check in it", async () => {
    api();
    renderTab({ renderCheck: (c) => (c.title === "Gradient descent" ? <p data-testid="the-check">checking</p> : null) });
    expect(await screen.findByTestId("the-check")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "More about Gradient descent" })).toHaveAttribute("aria-expanded", "true");
  });

  it("is one tab stop; arrows, Home and End move between rows, Space or Right opens, Left closes, Enter seeks", async () => {
    api();
    const { onSeek } = renderTab();
    await screen.findByText("Heat and work.");
    const stops = () => document.querySelectorAll('[data-roving-item][tabindex="0"]');
    expect(stops()).toHaveLength(1);
    const first = screen.getByRole("button", { name: "Introduction, play from 00:00" });
    first.focus();
    await userEvent.keyboard("{ArrowDown}");
    expect(screen.getByRole("button", { name: "Backpropagation, play from 08:15" })).toHaveFocus();
    await userEvent.keyboard("{End}");
    expect(screen.getByRole("button", { name: "Gradient descent, play from 25:00" })).toHaveFocus();
    await userEvent.keyboard("{Home}");
    expect(first).toHaveFocus();
    await userEvent.keyboard("{ArrowRight}");
    expect(screen.getByRole("button", { name: "More about Introduction" })).toHaveAttribute("aria-expanded", "true");
    await userEvent.keyboard("{ArrowLeft}");
    expect(screen.getByRole("button", { name: "More about Introduction" })).toHaveAttribute("aria-expanded", "false");
    await userEvent.keyboard(" ");
    expect(screen.getByRole("button", { name: "More about Introduction" })).toHaveAttribute("aria-expanded", "true");
    expect(onSeek).not.toHaveBeenCalled(); // Space opens; it does not also seek
    await userEvent.keyboard("{Enter}");
    expect(onSeek).toHaveBeenCalledWith(0);
    expect(stops()).toHaveLength(1);
  });
});

describe("F1: edge cases", () => {
  it("shows the shape of the rows while loading", () => {
    api(() => new Promise<Response>(() => undefined) as unknown as Response);
    renderTab();
    expect(screen.getByRole("status", { name: "Loading the outline" })).toBeInTheDocument();
    expect(screen.getAllByTestId("lecture-row-skeleton")).toHaveLength(3);
  });

  it("not made yet", async () => {
    api(json({ error: { code: "E_NOT_READY", message: "x", details: { chapters_status: "pending" } } }, 409));
    renderTab();
    expect(await screen.findByText("The outline is still being made. It appears here when it is ready.")).toBeInTheDocument();
  });

  it("failed", async () => {
    api(json({ error: { code: "E_NOT_READY", message: "x", details: { chapters_status: "failed" } } }, 409));
    renderTab();
    expect(await screen.findByText("An outline could not be made for this lecture.")).toBeInTheDocument();
  });

  it("zero chapters is the same as failed", async () => {
    api(json({ video_id: "v1", language: "en", video_summary: "", chapters: [] }));
    renderTab();
    expect(await screen.findByText("An outline could not be made for this lecture.")).toBeInTheDocument();
  });
});

describe("firstFrameOf", () => {
  const frame = (id: string, at: number) => ({ frame_id: id, span_start: at }) as never;
  it("is the first slide that appears inside the chapter, and none when there is none", () => {
    const frames = [frame("a", 100), frame("b", 600), frame("c", 900)];
    expect(firstFrameOf({ start: 495, end: 1500 }, frames)?.frame_id).toBe("b");
    expect(firstFrameOf({ start: 1500, end: 2000 }, frames)).toBeUndefined();
    expect(firstFrameOf({ start: 0, end: 100 }, frames)).toBeUndefined(); // the end is exclusive
  });
});
