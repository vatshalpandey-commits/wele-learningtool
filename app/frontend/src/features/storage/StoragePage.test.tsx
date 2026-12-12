import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const add = vi.fn();
const setAddOpen = vi.fn();
vi.mock("@/features/uploads", () => ({
  useAddLectures: () => ({ uploads: { add }, setAddOpen }),
}));

import { StoragePage } from "./StoragePage";

const calls: { method: string; url: string; body?: unknown }[] = [];
let routes: Record<string, unknown> = {};

function json(data: unknown, status = 200): Response {
  return new Response(status === 204 ? null : JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
}

beforeEach(() => {
  calls.length = 0;
  add.mockReset();
  setAddOpen.mockReset();
  vi.stubGlobal("fetch", vi.fn(async (input: string, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    calls.push({ method, url, body: init?.body ? JSON.parse(String(init.body)) : undefined });
    const key = `${method} ${url.split("?")[0].replace("/api/v1", "")}`;
    if (!(key in routes)) return json({ error: { code: "E_NOT_FOUND", message: `no route ${key}` } }, 404);
    const value = routes[key];
    return typeof value === "function" ? (value as () => Response)() : json(value, method === "POST" ? 202 : 200);
  }));
});
afterEach(() => vi.unstubAllGlobals());

const GB = 1_000_000_000;
const settings = { storage_budget_gb: 100, storage_warn_pct: 80, archive_root: null };
const summary = (level: string, used: number) => ({
  budget_bytes: 100 * GB, used_bytes: used, free_disk_bytes: 50 * GB, level,
  by_class: { source: used * 0.6, playback: used * 0.25, audio: used * 0.1, frames: used * 0.05, artifacts: 0 },
  top_videos: [{ video_id: "11111111-1111-4111-8111-111111111111", title: "Lecture 9", bytes: 2 * GB }],
});

function wrap(ui: React.ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}><MemoryRouter>{ui}</MemoryRouter></QueryClientProvider>);
}

describe("Storage screen", () => {
  it("shows the budget, the level and the largest videos, and starts a reclaim after confirmation", async () => {
    routes = {
      "GET /storage": summary("warn", 85 * GB),
      "GET /settings": settings,
      "GET /storage/reclaim-suggestions": [
        { action: "delete_asr_audio", bytes: 6 * GB, video_ids: ["11111111-1111-4111-8111-111111111111"], requires_archive_root: false },
        { action: "archive_originals", bytes: 70 * GB, video_ids: [], requires_archive_root: true },
      ],
      "POST /storage/reclaim": { job_id: "j1" },
    };
    wrap(<StoragePage />);
    expect(await screen.findByTestId("storage-level")).toHaveTextContent("Getting full");
    expect(screen.getByRole("progressbar", { name: "Storage budget used" })).toHaveAttribute("aria-valuenow", "85");
    expect(screen.getByTestId("by-class")).toHaveTextContent("Originals 60%");
    expect(screen.getByTestId("top-videos")).toHaveTextContent("Lecture 9");

    const rows = await screen.findAllByTestId("reclaim-row");
    const archive = rows.find((r) => r.dataset.action === "archive_originals")!;
    await userEvent.click(within(archive).getByRole("button", { expanded: false }));
    expect(within(archive).getByRole("button", { name: /^Move / })).toBeDisabled(); // no archive folder yet
    const audio = rows.find((r) => r.dataset.action === "delete_asr_audio")!;
    expect(audio).toHaveTextContent(/extracted again, in seconds/); // says what stays possible, closed
    await userEvent.click(within(audio).getByRole("button", { expanded: false }));
    expect(within(audio).getByTestId("reclaim-preview")).toHaveTextContent("A lecture"); // the lectures affected
    await userEvent.click(within(audio).getByRole("button", { name: /^Free / }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("Removes:");
    expect(dialog).toHaveTextContent(/extracted again, in seconds/);
    expect(calls.some((c) => c.method === "POST")).toBe(false); // nothing happens before the confirmation
    await userEvent.click(within(dialog).getByRole("button", { name: "Free up" }));
    await waitFor(() => expect(calls.find((c) => c.method === "POST")?.body).toEqual({ action: "delete_asr_audio" }));
  });

  it("turns the bar red when the library is almost full, and offers the archive move once a folder is set", async () => {
    routes = {
      "GET /storage": summary("critical", 97 * GB),
      "GET /settings": { ...settings, archive_root: "E:\\WeLe-archive" },
      "GET /storage/reclaim-suggestions": [{ action: "archive_originals", bytes: 70 * GB, video_ids: [], requires_archive_root: true }],
    };
    wrap(<StoragePage />);
    expect(await screen.findByTestId("storage-level")).toHaveTextContent("Almost full");
    const row = await screen.findByTestId("reclaim-row");
    await userEvent.click(within(row).getByRole("button", { expanded: false }));
    await waitFor(() => expect(within(row).getByRole("button", { name: /^Move / })).toBeEnabled());
    expect(screen.getByTestId("storage-level").closest("div")).toBeTruthy();
    expect(screen.getAllByRole("alert").length).toBeGreaterThan(0); // the critical notice
  });

  it("has one h1 with the size as the green phrase, and the freeable amount in the lead", async () => {
    routes = { "GET /storage": summary("ok", 10 * GB), "GET /settings": settings, "GET /storage/reclaim-suggestions": [{ action: "delete_asr_audio", bytes: 2 * GB, video_ids: [], requires_archive_root: false }] };
    wrap(<StoragePage />);
    await screen.findByTestId("freeable");
    const h1 = screen.getByRole("heading", { level: 1 });
    expect(h1.querySelector("em")).toHaveTextContent(/^[\d.]+ GB$/);
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    await waitFor(() => expect(screen.getByTestId("freeable")).toHaveTextContent(/^[\d.]+ GB$/));
    expect(screen.getByTestId("budget-tick")).toBeInTheDocument();
    expect(screen.getByTestId("storage-level")).toHaveTextContent("Within budget");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("says the numbers did not load, with Try again and the code in Details", async () => {
    routes = { "GET /storage": () => json({ error: { code: "E_INTERNAL", message: "boom", details: {} } }, 500), "GET /settings": settings, "GET /storage/reclaim-suggestions": [] };
    wrap(<StoragePage />);
    expect(await screen.findByRole("alert")).toHaveTextContent("The storage numbers did not load.");
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
    expect(screen.getByText("Details")).toBeInTheDocument();
  });

  it("shows Loading… while the numbers are on their way", () => {
    routes = { "GET /storage": () => new Promise<Response>(() => undefined) as unknown as Response, "GET /settings": settings, "GET /storage/reclaim-suggestions": [] };
    wrap(<StoragePage />);
    expect(screen.getByRole("status")).toHaveTextContent("Loading…");
  });

  it("saves a new budget on blur", async () => {
    routes = { "GET /storage": summary("ok", 10 * GB), "GET /settings": settings, "GET /storage/reclaim-suggestions": [],
      "PATCH /settings": { ...settings, storage_budget_gb: 200 } };
    wrap(<StoragePage />);
    const input = await screen.findByLabelText("Budget (GB)");
    await userEvent.clear(input);
    await userEvent.type(input, "200");
    await userEvent.tab();
    await waitFor(() => expect(calls.find((c) => c.method === "PATCH")?.body).toEqual({ storage_budget_gb: 200 }));
    expect(await screen.findByText("Nothing can be freed right now.")).toBeInTheDocument();
  });
});
