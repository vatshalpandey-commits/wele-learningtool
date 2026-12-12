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
vi.mock("sonner", () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }) }));

import { BundlesPage } from "./SharePage";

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
    if (key === "GET /jobs") return json({ items: [], next_cursor: null });
    if (!(key in routes)) return json({ error: { code: "E_NOT_FOUND", message: `no route ${key}` } }, 404);
    const value = routes[key];
    return typeof value === "function" ? (value as () => Response)() : json(value, method === "POST" ? 202 : 200);
  }));
});
afterEach(() => vi.unstubAllGlobals());
const GB = 1_000_000_000;

function wrap(ui: React.ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}><MemoryRouter>{ui}</MemoryRouter></QueryClientProvider>);
}

const exportRow = (status: string) => ({
  bundle_id: "22222222-2222-4222-8222-222222222222", status, job_id: "j", video_count: 2, size_bytes: status === "ready" ? 5 * GB : null,
  download_url: status === "ready" ? "/media/bundles/22222222-2222-4222-8222-222222222222" : null,
  created_at: "2026-11-01T10:00:00.000Z", expires_at: "2026-11-08T10:00:00.000Z",
});

describe("Share screen (AUDIT_AND_UI_BLUEPRINT 6.5)", () => {
  it("shows only the history until a flow is chosen, with one h1 and the green phrase", async () => {
    routes = { "GET /videos": { items: [], next_cursor: null }, "GET /bundles/exports": [] };
    wrap(<BundlesPage />);
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    expect(screen.getByRole("heading", { level: 1 }).querySelector("em")).toHaveTextContent("ready to study.");
    expect(screen.queryByRole("heading", { name: "Send lectures" })).toBeNull();
    expect(screen.queryByRole("heading", { name: "Receive lectures" })).toBeNull();
    expect(await screen.findByText("You have not made a share file yet.")).toBeInTheDocument();
  });

  it("exports the picked videos and lists past exports with a download link", async () => {
    routes = {
      "GET /videos": { items: [{ video_id: "11111111-1111-4111-8111-111111111111", title: "Lecture 9", status: "ready" }], next_cursor: null },
      "GET /bundles/exports": [exportRow("ready")],
      "POST /bundles/exports": exportRow("building"),
    };
    wrap(<BundlesPage />);
    await userEvent.click(screen.getByRole("button", { name: "Send lectures" })); // the guided Send flow (ADR-0018)
    // step 01 is the one open; step 02 stays closed until it is reached
    expect(screen.getByRole("button", { name: "Choose lectures" })).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("button", { name: "Make the share file" })).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(await screen.findByRole("checkbox", { name: "Lecture 9" }));
    await userEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(screen.getByRole("button", { name: "Make the share file" })).toHaveAttribute("aria-expanded", "true");
    await userEvent.click(screen.getByRole("switch", { name: "Include the original videos" }));
    await userEvent.click(screen.getByRole("button", { name: /^Make the share file for 1 lecture/ }));
    await waitFor(() => expect(calls.find((c) => c.method === "POST")?.body).toEqual({
      video_ids: ["11111111-1111-4111-8111-111111111111"], include_originals: true, include_notes: false }));
    const history = await screen.findByTestId("export-history");
    expect(within(history).getByRole("link", { name: /Download/ })).toHaveAttribute("href", "/media/bundles/22222222-2222-4222-8222-222222222222");
    expect(history).toHaveTextContent("2 lectures");
    expect(history).toHaveTextContent("Ready");
  });

  it("the make button is disabled until a lecture is chosen; with no ready lecture it says so", async () => {
    routes = { "GET /videos": { items: [], next_cursor: null }, "GET /bundles/exports": [] };
    wrap(<BundlesPage />);
    await userEvent.click(screen.getByRole("button", { name: "Send lectures" }));
    expect(await screen.findByText("No lecture is ready to share yet.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Next" })).toBeDisabled();
    await userEvent.click(screen.getByRole("button", { name: "Make the share file" })); // open step 02
    const make = screen.getAllByRole("button", { name: /^Make the share file$/ }).at(-1)!;
    expect(make).toBeDisabled();
    expect(screen.getByText("Choose at least one lecture in step 01.")).toBeInTheDocument();
  });

  it("deletes an export, and sends a dropped .welepack to the upload queue (and nothing else)", async () => {
    routes = { "GET /videos": { items: [], next_cursor: null }, "GET /bundles/exports": [exportRow("ready")],
      "DELETE /bundles/exports/22222222-2222-4222-8222-222222222222": () => json(null, 204) };
    wrap(<BundlesPage />);
    await userEvent.click(await screen.findByRole("button", { name: "Delete this share file" }));
    await waitFor(() => expect(calls.some((c) => c.method === "DELETE")).toBe(true));

    const pack = new File(["x"], "library.welepack");
    const other = new File(["x"], "notes.txt");
    await userEvent.click(screen.getByRole("button", { name: "Receive lectures" }));
    const input = screen.getByLabelText("Choose a share file", { selector: "input" }) as HTMLInputElement;
    await userEvent.upload(input, [other], { applyAccept: false });
    expect(add).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent("That is not a share file");
    await userEvent.upload(input, [pack]);
    expect(add).toHaveBeenCalledWith([pack]);
    expect(setAddOpen).toHaveBeenCalledWith(true);
    // step 02 opens and says what happens next
    expect(screen.getByRole("button", { name: "Check and add" })).toHaveAttribute("aria-expanded", "true");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("a building share file shows its status with the job's progress; it cannot be deleted yet", async () => {
    routes = { "GET /videos": { items: [], next_cursor: null }, "GET /bundles/exports": [exportRow("building")] };
    vi.stubGlobal("fetch", vi.fn(async (input: string) => {
      const key = String(input).split("?")[0].replace("/api/v1", "");
      if (key === "/jobs") return json({ items: [{ job_id: "j", progress: 0.4, status: "running" }], next_cursor: null });
      return json(key === "/bundles/exports" ? [exportRow("building")] : { items: [], next_cursor: null });
    }));
    wrap(<BundlesPage />);
    const history = await screen.findByTestId("export-history");
    expect(await within(history).findByText(/Being made/)).toBeInTheDocument();
    await waitFor(() => expect(within(history).getByRole("progressbar")).toHaveAttribute("aria-valuenow", "40"));
    expect(within(history).getByRole("button", { name: "Delete this share file" })).toBeDisabled();
  });

  it("a history that did not load says so with Try again", async () => {
    routes = { "GET /videos": { items: [], next_cursor: null }, "GET /bundles/exports": () => json({ error: { code: "E_INTERNAL", message: "boom", details: {} } }, 500) };
    wrap(<BundlesPage />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Something went wrong inside WeLe");
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
  });
});
