import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const setAddOpen = vi.fn();
vi.mock("@/features/uploads", () => ({
  useAddLectures: () => ({ setAddOpen }),
}));

import { SettingsPage, looksLikeOneDrive } from "./SettingsPage";
import { formatBytes } from "@/lib/format";

const calls: { method: string; url: string; body?: unknown }[] = [];
let routes: Record<string, unknown> = {};

function json(data: unknown, status = 200): Response {
  return new Response(status === 204 ? null : JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
}

beforeEach(() => {
  calls.length = 0;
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

function wrap(ui: React.ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={client}><MemoryRouter>{ui}</MemoryRouter></QueryClientProvider>);
}


const settings = {
  foreign_models_policy: "evict", near_duplicate_threshold: 0.9, storage_budget_gb: null, storage_warn_pct: 80, archive_root: null,
  romanized_answers: "native", rerank_enabled: false, offline_guard_enabled: true, voice_auto_send: false, watch_folder: null,
  backup_folder: "E:\\WeLe-backups", backup_time: "02:00", backup_keep: 7, qa_history_days: null, backup_include_media: false, ui_locale: null,
};

describe("Settings: backups, diagnostics and setup", () => {
  beforeEach(() => {
    routes = {
      "GET /settings": settings, "GET /health": { offline_guard: { enabled: true } }, "GET /models": [], "GET /system/gpu": null,
      "GET /backups": [
        { run_id: "a", job_id: "j1", status: "succeeded", started_at: "2026-11-09T02:00:00.000Z", finished_at: "2026-11-09T02:01:00.000Z",
          set_name: "20261109T020000Z", files_total: 120, bytes_new: 3_000_000, bytes_total: 450_000_000, error: null },
        { run_id: "b", job_id: "j2", status: "failed", started_at: "2026-11-08T02:00:00.000Z", finished_at: "2026-11-08T02:00:01.000Z",
          set_name: null, files_total: null, bytes_new: null, bytes_total: null,
          error: { code: "E_BACKUP_TARGET_UNAVAILABLE", message: "The drive is not connected" } },
      ],
      "POST /backups": { job_id: "j3", job_type: "backup", status: "queued" },
      "POST /diagnostics": () => json({ diagnostics_id: "44444444-4444-4444-8444-444444444444", download_url: "/media/diagnostics/44444444-4444-4444-8444-444444444444",
        size_bytes: 52_000, created_at: "2026-11-09T10:00:00.000Z", expires_at: "2026-11-16T10:00:00.000Z" }, 201),
    };
  });

  it("lists backup history and backs up now", async () => {
    wrap(<SettingsPage />);
    expect(await screen.findByText(/Failed · E_BACKUP_TARGET_UNAVAILABLE/)).toBeInTheDocument();
    expect(screen.getByText(formatBytes(3_000_000))).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Back up now" }));
    await waitFor(() => expect(calls.some((c) => c.method === "POST" && c.url.endsWith("/backups"))).toBe(true));
    expect(screen.getByText(/wele backup restore --set/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Run setup again" })).toHaveAttribute("href", "/setup");
  });

  it("warns about a OneDrive backup folder and turns the daily backup off", async () => {
    routes["PATCH /settings"] = { ...settings, backup_time: null };
    wrap(<SettingsPage />);
    const folder = await screen.findByLabelText("Backup folder");
    await userEvent.clear(folder);
    await userEvent.type(folder, "C:\\Users\\me\\OneDrive\\WeLe");
    expect(screen.getByRole("alert")).toHaveTextContent("sync to the cloud");
    await userEvent.click(screen.getByRole("switch", { name: "Daily backup" }));
    await waitFor(() => expect(calls.find((c) => c.method === "PATCH")?.body).toMatchObject({ backup_folder: "C:\\Users\\me\\OneDrive\\WeLe" }));
    await waitFor(() => expect(calls.filter((c) => c.method === "PATCH").some((c) => JSON.stringify(c.body) === JSON.stringify({ backup_time: null }))).toBe(true));
  });

  it("makes a diagnostics file and offers the download", async () => {
    wrap(<SettingsPage />);
    await userEvent.click(await screen.findByRole("button", { name: "Make a diagnostics file" }));
    expect(await screen.findByRole("link", { name: /Download/ })).toHaveAttribute("href", "/media/diagnostics/44444444-4444-4444-8444-444444444444");
    expect(screen.getByText(/Never included/).parentElement).toHaveTextContent("questions, answers, video titles, tokens");
  });

  it("recognises OneDrive folders", () => {
    expect(looksLikeOneDrive("C:\\Users\\me\\OneDrive\\x")).toBe(true);
    expect(looksLikeOneDrive("C:\\Users\\me\\OneDrive - Contoso\\x")).toBe(true);
    expect(looksLikeOneDrive("E:\\WeLe-backups")).toBe(false);
    expect(looksLikeOneDrive(null)).toBe(false);
  });
});
