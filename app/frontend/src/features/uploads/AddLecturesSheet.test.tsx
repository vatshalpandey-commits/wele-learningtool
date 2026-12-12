import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { writeUnfinished } from "@/lib/prefs";

const toast = vi.hoisted(() => Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn(), info: vi.fn() }));
vi.mock("sonner", () => ({ toast }));

import { AddLecturesProvider, useAddLectures } from "./AddLecturesContext";
import { AddVideosSheet } from "./AddLecturesSheet";
import { UploadRow } from "./UploadRow";
import type { UploadItem, UploadQueue } from "./queue";

const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });

function Opener() {
  const { setAddOpen } = useAddLectures();
  return <button type="button" onClick={() => setAddOpen(true)}>Add lectures</button>;
}

function renderSheet() {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter><AddLecturesProvider><Opener /><AddVideosSheet /></AddLecturesProvider></MemoryRouter>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  localStorage.clear();
  toast.error.mockClear();
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const path = new URL(String(input), "http://localhost").pathname.replace("/api/v1", "");
    if (path === "/health") return json({ disk_free_bytes: 1e12 });
    if (path === "/intakes") return json({ items: [], next_cursor: null });
    return json({ error: { code: "E_NOT_FOUND", message: path, details: {} } }, 404);
  }));
});
afterEach(() => vi.unstubAllGlobals());

describe("Add lectures sheet (AUDIT_AND_UI_BLUEPRINT 6.10)", () => {
  it("is a sheet with the title, a drop zone with Choose files, and a YouTube link field with Add", async () => {
    renderSheet();
    expect(screen.queryByRole("dialog")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: "Add lectures" }));
    const sheet = await screen.findByRole("dialog", { name: "Add lectures" });
    expect(within(sheet).getByText("Drop lecture videos here")).toBeInTheDocument();
    expect(within(sheet).getByRole("button", { name: "Choose files" })).toBeInTheDocument();
    const link = within(sheet).getByLabelText("Or paste a YouTube link");
    const add = within(sheet).getByRole("button", { name: "Add" });
    expect(add).toBeDisabled();
    await userEvent.type(link, "https://example.com/video");
    expect(add).toBeEnabled();
    await userEvent.click(add);
    expect(toast.error).toHaveBeenCalledWith("That is not a YouTube link.");
  });

  it("a file of a kind WeLe cannot open becomes a row with its reason, and X dismisses it", async () => {
    renderSheet();
    await userEvent.click(screen.getByRole("button", { name: "Add lectures" }));
    const input = await screen.findByTestId("file-input");
    await userEvent.upload(input, new File(["x"], "notes.txt"), { applyAccept: false });
    const row = await screen.findByTestId("upload-row");
    expect(row).toHaveAttribute("data-state", "rejected");
    expect(row).toHaveTextContent("notes.txt");
    expect(within(row).getByRole("alert")).toHaveTextContent(".txt files are not supported");
    await userEvent.click(within(row).getByRole("button", { name: "Dismiss notes.txt" }));
    expect(screen.queryByTestId("upload-row")).toBeNull();
  });

  it("lists unfinished uploads with 'Choose the file again' and a way to forget them", async () => {
    writeUnfinished([{ intakeId: "i1", filename: "lecture.mp4", size: 1000 }]);
    renderSheet();
    await userEvent.click(screen.getByRole("button", { name: "Add lectures" }));
    const sheet = await screen.findByRole("dialog");
    expect(within(sheet).getByRole("heading", { name: "Unfinished uploads" })).toBeInTheDocument();
    expect(within(sheet).getByRole("button", { name: "Choose the file again" })).toBeInTheDocument();
    await userEvent.click(within(sheet).getByRole("button", { name: "Forget lecture.mp4" }));
    expect(within(sheet).queryByRole("button", { name: "Choose the file again" })).toBeNull();
  });
});

describe("the drop target", () => {
  it("covers the window while files are dragged over it, and goes when they leave", async () => {
    renderSheet();
    const drag = (type: string) => {
      const event = new Event(type, { bubbles: true, cancelable: true });
      Object.defineProperty(event, "dataTransfer", { value: { types: ["Files"], files: [] } });
      act(() => { window.dispatchEvent(event); });
    };
    drag("dragenter");
    const target = await screen.findByTestId("drop-target");
    expect(target).toHaveTextContent("Drop to add these lectures");
    expect(target).toHaveAttribute("aria-hidden", "true");
    drag("dragleave");
    expect(screen.queryByTestId("drop-target")).toBeNull();
  });
});

describe("an upload row", () => {
  const fake = () => ({ pause: vi.fn(), continue: vi.fn(), cancel: vi.fn(async () => undefined), remove: vi.fn() }) as unknown as UploadQueue & Record<string, ReturnType<typeof vi.fn>>;
  const item = (over: Partial<UploadItem>): UploadItem => ({
    id: "u1", file: new File([new Uint8Array(1000)], "lecture.mp4"), state: "uploading", intakeId: "i1", bytesSent: 400, speedBps: 100, error: null, videoId: null, duplicateOf: null, startedAt: 0, ...over,
  });
  const view = (i: UploadItem, queue = fake()) => {
    render(<MemoryRouter><ul><UploadRow item={i} queue={queue} /></ul></MemoryRouter>);
    return queue;
  };

  it("uploading: a progress line with its percentage, Pause, and Cancel", async () => {
    const queue = view(item({}));
    const row = screen.getByTestId("upload-row");
    expect(within(row).getByRole("progressbar")).toHaveAttribute("aria-valuenow", "40");
    expect(row).toHaveTextContent("40%");
    await userEvent.click(within(row).getByRole("button", { name: /^Pause$/ }));
    expect(queue.pause).toHaveBeenCalledWith("u1");
    await userEvent.click(within(row).getByRole("button", { name: "Cancel lecture.mp4" }));
    expect(queue.cancel).toHaveBeenCalledWith("u1");
  });

  it("paused: Resume continues it", async () => {
    const queue = view(item({ state: "paused" }));
    await userEvent.click(screen.getByRole("button", { name: "Resume" }));
    expect(queue.continue).toHaveBeenCalledWith("u1");
    expect(screen.getByTestId("upload-row")).toHaveTextContent("Paused");
  });

  it("waiting and done have their status in words", () => {
    view(item({ state: "waiting", bytesSent: 0 }));
    expect(screen.getByTestId("upload-row")).toHaveTextContent("Waiting");
    document.body.innerHTML = "";
    view(item({ state: "done", videoId: "v1" }));
    expect(screen.getByTestId("upload-row")).toHaveTextContent("Added to your library");
  });

  it("failed says why, and offers Resume", () => {
    view(item({ state: "failed", error: "The connection dropped" }));
    expect(screen.getByRole("alert")).toHaveTextContent("The connection dropped");
    expect(screen.getByRole("button", { name: "Resume" })).toBeInTheDocument();
  });

  it("a duplicate names the lecture it matches", () => {
    view(item({ state: "duplicate", videoId: "v9", duplicateOf: { video_id: "v9", title: "Thermodynamics" } }));
    expect(screen.getByTestId("upload-row")).toHaveTextContent("Thermodynamics is already in your library");
    expect(screen.getByRole("link", { name: "Open" })).toHaveAttribute("href", "/videos/v9");
    fireEvent.click(screen.getByRole("button", { name: "Dismiss lecture.mp4" }));
  });
});
