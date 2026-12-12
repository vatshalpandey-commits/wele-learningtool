import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { VideoSummary } from "@/contracts/_generated";

const toast = vi.hoisted(() => Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn(), info: vi.fn(), warning: vi.fn() }));
vi.mock("sonner", () => ({ toast }));
vi.mock("@/features/uploads", () => ({ useAddLectures: () => ({ setAddOpen: vi.fn() }) }));

import { Library } from "./LibraryPage";

function summary(id: string, title: string): VideoSummary {
  return {
    video_id: id, title, status: "ready", progress: 1, duration_s: 600, primary_language: "en", languages: ["en"], source_type: "upload",
    poster_url: null, created_at: "2026-11-01T00:00:00Z", ready_at: "2026-11-01T00:00:00Z", chapters_ready: false, needs_input: null, active_job: null, last_error: null,
  };
}

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
}

const deletes: string[] = [];

beforeEach(() => {
  deletes.length = 0;
  toast.success.mockClear();
  toast.error.mockClear();
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = new URL(String(input), "http://localhost").pathname.replace("/api/v1", "");
    if (init?.method === "DELETE") {
      deletes.push(path);
      return path === "/videos/b" ? json({ error: { code: "E_INTERNAL", message: "boom", details: {} } }, 500) : new Response(null, { status: 204 });
    }
    if (path === "/videos") return json({ items: [summary("a", "Thermodynamics 1"), summary("b", "Thermodynamics 2")], next_cursor: null });
    if (path === "/quiz/cards") return json({ items: [] });
    return json({ error: { code: "E_NOT_FOUND", message: path, details: {} } }, 404);
  }));
});
afterEach(() => vi.unstubAllGlobals());

function renderLibrary() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}><MemoryRouter><Library /></MemoryRouter></QueryClientProvider>);
}

describe("H6: deleting several lectures when one fails", () => {
  it("counts only the deleted ones and keeps the failed one selected", async () => {
    renderLibrary();
    await screen.findAllByTestId("video-card");
    await userEvent.click(screen.getByRole("button", { name: "Select" }));
    await userEvent.click(screen.getByRole("checkbox", { name: "Select Thermodynamics 1" }));
    await userEvent.click(screen.getByRole("checkbox", { name: "Select Thermodynamics 2" }));
    await userEvent.click(within(screen.getByTestId("selection-bar")).getByRole("button", { name: /Delete/ }));
    await userEvent.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Delete" }));

    await waitFor(() => expect(deletes).toEqual(["/videos/a", "/videos/b"]));
    await waitFor(() => expect(toast.success).toHaveBeenCalled());
    expect(toast.success).toHaveBeenCalledWith("Deleted 1 lecture");
    expect(toast.error).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("selection-bar")).toBeInTheDocument();
    const selected = screen.getAllByTestId("video-card").filter((c) => c.dataset.selected);
    expect(selected.map((c) => c.dataset.videoId)).toEqual(["b"]);
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});

const cardIds = () => screen.queryAllByTestId("video-card").map((c) => c.dataset.videoId);

describe("M1: the library loads page by page", () => {
  it("fetches the next page only when the end of the list comes near, and shows counts as N+ until then", async () => {
    const lists: string[] = [];
    vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), "http://localhost");
      const path = url.pathname.replace("/api/v1", "");
      if (path === "/videos") {
        lists.push(url.searchParams.get("cursor") ?? "first");
        return url.searchParams.get("cursor") === "c2"
          ? json({ items: [summary("b", "Thermodynamics 2")], next_cursor: null })
          : json({ items: [summary("a", "Thermodynamics 1")], next_cursor: "c2" });
      }
      if (path === "/quiz/cards") return json({ items: [] });
      return json({ error: { code: "E_NOT_FOUND", message: path, details: {} } }, 404);
    }));
    const seen: ((entries: { isIntersecting: boolean }[]) => void)[] = [];
    vi.stubGlobal("IntersectionObserver", class {
      constructor(callback: (entries: { isIntersecting: boolean }[]) => void) { seen.push(callback); }
      observe() {}
      unobserve() {}
      disconnect() {}
    });

    renderLibrary();
    await waitFor(() => expect(cardIds()).toEqual(["a"]));
    await new Promise((r) => setTimeout(r, 100));
    expect(lists).toEqual(["first"]);
    expect(screen.getByRole("tab", { name: /^All ?1\+$/ })).toBeInTheDocument();

    seen.forEach((callback) => callback([{ isIntersecting: true }]));
    await waitFor(() => expect(cardIds()).toEqual(["a", "b"]));
    expect(lists).toEqual(["first", "c2"]);
    expect(screen.getByRole("tab", { name: /^All ?2$/ })).toBeInTheDocument();
  });
});
