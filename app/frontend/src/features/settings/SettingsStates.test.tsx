import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { chapterChecksOn } from "@/features/quiz";
import { readShortcutMode } from "@/lib/prefs";

vi.mock("sonner", () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }) }));

import { SettingsPage } from "./SettingsPage";

const json = (data: unknown, status = 200) => new Response(status === 204 ? null : JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
const settings = {
  foreign_models_policy: "evict", near_duplicate_threshold: 0.9, storage_budget_gb: null, storage_warn_pct: 80, archive_root: null,
  romanized_answers: "native", rerank_enabled: false, offline_guard_enabled: true, voice_auto_send: false, watch_folder: null,
  backup_folder: null, backup_time: null, backup_keep: 7, qa_history_days: null, backup_include_media: false, ui_locale: null,
};
let routes: Record<string, () => Response> = {};
const patches: unknown[] = [];

beforeEach(() => {
  patches.length = 0;
  localStorage.clear();
  document.documentElement.classList.remove("dark");
  routes = {
    "GET /settings": () => json(settings), "GET /health": () => json({ version: "1.0", pipeline_version: "3", offline_guard: { enabled: true, last_self_test_at: null, blocked_last_24h: 2 }, disk_free_bytes: 5e10 }),
    "GET /models": () => json([]), "GET /system/gpu": () => json({ error: { code: "E_NOT_FOUND", message: "", details: {} } }, 404), "GET /backups": () => json([]), "GET /jobs": () => json({ items: [], next_cursor: null }),
    "PATCH /settings": () => json(settings),
  };
  vi.stubGlobal("fetch", vi.fn(async (input: string, init?: RequestInit) => {
    const method = init?.method ?? "GET";
    const key = `${method} ${String(input).split("?")[0].replace("/api/v1", "")}`;
    if (method === "PATCH") patches.push(JSON.parse(String(init?.body)));
    return key in routes ? routes[key]() : json({ error: { code: "E_NOT_FOUND", message: key, details: {} } }, 404);
  }));
});
afterEach(() => vi.unstubAllGlobals());

function renderPage() {
  return render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter><SettingsPage /></MemoryRouter></QueryClientProvider>);
}

describe("Settings screen (AUDIT_AND_UI_BLUEPRINT 6.7)", () => {
  it("has one h1 with the green phrase, a list of anchors, and a section for each", async () => {
    renderPage();
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    expect(screen.getByRole("heading", { level: 1 }).querySelector("em")).toHaveTextContent("yours.");
    await screen.findByRole("heading", { level: 2, name: "Study" });
    const nav = screen.getByRole("navigation", { name: "Settings sections" });
    const links = within(nav).getAllByRole("link");
    expect(links.map((l) => l.textContent)).toEqual(["Study", "Languages", "Appearance", "Keyboard", "Processing", "Privacy", "Backups", "Diagnostics", "System"]);
    for (const link of links) expect(document.querySelector(link.getAttribute("href")!)).not.toBeNull();
    expect(screen.getAllByRole("heading", { level: 2 })).toHaveLength(9);
  });

  it("Study: the chapter-check switch is on by default and is kept in this browser, with a hidden Saved", async () => {
    renderPage();
    const toggle = await screen.findByRole("switch", { name: "Offer a check when I finish a chapter" });
    expect(toggle).toBeChecked();
    await userEvent.click(toggle);
    expect(toggle).not.toBeChecked();
    expect(chapterChecksOn()).toBe(false);
    expect(screen.getByRole("status")).toHaveTextContent("Saved");
    expect(screen.getByRole("status")).toHaveClass("sr-only");
  });

  it("Appearance: three native radios change the theme at once", async () => {
    renderPage();
    const group = await screen.findByRole("group", { name: "Theme" });
    const radios = within(group).getAllByRole("radio");
    expect(radios.map((r) => (r as HTMLInputElement).value)).toEqual(["system", "light", "dark"]);
    expect(within(group).getByRole("radio", { name: "System" })).toBeChecked();
    await userEvent.click(within(group).getByRole("radio", { name: "Dark" }));
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    await userEvent.click(within(group).getByRole("radio", { name: "Light" }));
    expect(document.documentElement.classList.contains("dark")).toBe(false);
  });

  it("Keyboard: On, Only with Alt, Off as radios, saved in this browser", async () => {
    renderPage();
    const group = await screen.findByRole("group", { name: "Letter shortcuts" });
    expect(within(group).getByRole("radio", { name: "On" })).toBeChecked();
    await userEvent.click(within(group).getByRole("radio", { name: "Only with Alt" }));
    expect(readShortcutMode()).toBe("with_alt");
    await userEvent.click(within(group).getByRole("radio", { name: "Off" }));
    expect(readShortcutMode()).toBe("off");
  });

  it("a server setting saves at once with no toast, and says Saved to a screen reader", async () => {
    routes["PATCH /settings"] = () => json({ ...settings, voice_auto_send: true });
    renderPage();
    await userEvent.click(await screen.findByRole("switch", { name: "Voice questions" }));
    await waitFor(() => expect(patches).toContainEqual({ voice_auto_send: true }));
    expect(await screen.findByRole("status")).toHaveTextContent("Saved");
  });

  it("a setting that was not saved goes back to its old value and says so under the row", async () => {
    routes["PATCH /settings"] = () => json({ error: { code: "E_INTERNAL", message: "boom", details: {} } }, 500);
    renderPage();
    const toggle = await screen.findByRole("switch", { name: "Voice questions" });
    await userEvent.click(toggle);
    const notice = await screen.findByRole("alert");
    expect(notice).toHaveTextContent("Something went wrong inside WeLe");
    expect(notice.closest("[data-setting]")).toHaveAttribute("data-setting", "voice_auto_send");
    await waitFor(() => expect(toggle).not.toBeChecked());
  });

  it("Backups with no run yet says so", async () => {
    renderPage();
    expect(await screen.findByText("No backup has been made yet.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Back up now" })).toBeDisabled(); // no folder yet
  });

  it("Backups: a run in progress says Backing up…, with its percentage", async () => {
    routes["GET /backups"] = () => json([{ run_id: "a", job_id: "j1", status: "running", started_at: new Date().toISOString(), finished_at: null, set_name: null, files_total: null, bytes_new: null, bytes_total: null, error: null }]);
    routes["GET /jobs"] = () => json({ items: [{ job_id: "j1", progress: 0.3, status: "running" }], next_cursor: null });
    renderPage();
    const status = await screen.findByTestId("backup-status");
    await waitFor(() => expect(status).toHaveTextContent("Backing up… 30%"));
    expect(within(status).getByRole("progressbar")).toHaveAttribute("aria-valuenow", "30");
  });

  it("Backups: the last finished run is a done line", async () => {
    routes["GET /backups"] = () => json([{ run_id: "a", job_id: "j1", status: "succeeded", started_at: new Date().toISOString(), finished_at: null, set_name: "20261113T020000Z", files_total: 1, bytes_new: 1, bytes_total: 2, error: null }]);
    renderPage();
    expect(await screen.findByText(/Last backup: today/)).toBeInTheDocument();
  });

  it("says the settings did not load, with Try again", async () => {
    routes["GET /settings"] = () => json({ error: { code: "E_INTERNAL", message: "boom", details: {} } }, 500);
    renderPage();
    expect(await screen.findByRole("alert")).toHaveTextContent("The settings did not load.");
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
  });

  it("shows Loading… under the intro first", () => {
    routes["GET /settings"] = () => new Promise<Response>(() => undefined) as unknown as Response;
    renderPage();
    expect(screen.getByRole("status")).toHaveTextContent("Loading…");
  });
});
