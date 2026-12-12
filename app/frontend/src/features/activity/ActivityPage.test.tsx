import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Job } from "@/contracts/_generated";

vi.mock("sonner", () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }) }));
const setAddOpen = vi.fn();
vi.mock("@/features/uploads", () => ({ useAddLectures: () => ({ setAddOpen }) }));

import { JobsPage } from "./ActivityPage";
import { whenText } from "./JobRow";

const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
const job = (id: string, status: Job["status"], over: Partial<Job> = {}) => ({
  job_id: id, job_type: "ingest", video_id: "z", intake_id: null, status, priority: 0, attempt: 1, current_stage: "asr", progress: 0.4, eta_s: 360,
  error: null, created_at: "2026-11-12T00:00:00Z", started_at: null, finished_at: null, ...over,
}) as unknown as Job;
const stage = (name: string, status: string, done = 1, total = 1) => ({ stage: name, attempt: 1, status, items_done: done, items_total: total, duration_ms: 1000, lease_wait_ms: 0, peak_vram_mb: 500, gpu_temp_max_c: null, gpu_throttled: false, reused: false, error: null });

let jobs: Job[] = [];
let jobsFail = false;
let gpu: Record<string, unknown> | null = null;
let cancelled: string[] = [];
beforeEach(() => {
  cancelled = [];
  setAddOpen.mockClear();
  jobsFail = false;
  gpu = { name: "RTX", vram_total_mb: 12000, vram_used_mb: 4000, temperature_c: 60, throttled: false, throttle_reasons: [], lease: { holder_kind: null, purpose: null, since: null, waiting: 0 } };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = new URL(String(input), "http://localhost").pathname.replace("/api/v1", "");
    const stop = /^\/jobs\/([^/]+)\/cancel$/.exec(path);
    if (stop && init?.method === "POST") {
      cancelled.push(stop[1]);
      return json({ ...jobs.find((j) => j.job_id === stop[1]), status: "cancelled" }, 202);
    }
    if (path === "/jobs") return jobsFail ? json({ error: { code: "E_INTERNAL", message: "boom", details: {} } }, 500) : json({ items: jobs, next_cursor: null });
    if (path.startsWith("/jobs/")) return json({ job: jobs[0], stages: [stage("probe", "succeeded"), stage("asr", "running", 40, 100)] });
    if (path === "/videos") return json({ items: [], next_cursor: null });
    if (path === "/videos/z") return json({ video: { video_id: "z", title: "Thermodynamics" }, media: {}, counts: {}, storage_bytes: 1, pipeline_version: null });
    if (path === "/system/gpu") return gpu ? json(gpu) : json({ error: { code: "E_NOT_FOUND", message: "", details: {} } }, 404);
    return json({ error: { code: "E_NOT_FOUND", message: path, details: {} } }, 404);
  }));
});
afterEach(() => vi.unstubAllGlobals());

function renderPage() {
  return render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter><JobsPage /></MemoryRouter></QueryClientProvider>);
}

describe("Activity (AUDIT_AND_UI_BLUEPRINT 6.4)", () => {
  it("has one h1 with the green phrase and an Add lectures button", async () => {
    jobs = [];
    renderPage();
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    expect(screen.getByRole("heading", { level: 1 }).querySelector("em")).toHaveTextContent("working on.");
    await userEvent.click(screen.getAllByRole("button", { name: "Add lectures" })[0]);
    expect(setAddOpen).toHaveBeenCalledWith(true);
  });

  it("with no work says so, once, with a button", async () => {
    jobs = [];
    renderPage();
    const empty = await screen.findByTestId("empty-state");
    expect(empty).toHaveTextContent("Nothing is in progress");
    expect(empty).toHaveTextContent("Lectures you add show their progress here.");
  });

  it("shows the loading skeleton first", () => {
    jobs = [job("j1", "running")];
    renderPage();
    expect(screen.getByRole("status", { name: "Loading the activity list" })).toBeInTheDocument();
  });

  it("splits work into In progress and Finished; a running row has its four steps, a percentage and a Progress bar", async () => {
    jobs = [job("j1", "running"), job("j2", "succeeded", { progress: 1, finished_at: new Date().toISOString() })];
    renderPage();
    const rows = await screen.findAllByTestId("job-row");
    expect(rows).toHaveLength(2);
    expect(screen.getByRole("heading", { level: 2, name: "In progress" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { level: 2, name: "Finished" })).toBeInTheDocument();
    const running = rows[0];
    expect(running).toHaveTextContent("Working");
    expect(running).toHaveTextContent("40%");
    expect(running).toHaveTextContent("about 6 min left");
    expect(await within(running).findByTestId("stage-track")).toBeInTheDocument();
    expect(within(running).getByRole("progressbar")).toHaveAttribute("aria-valuenow", "40");
    expect(rows[1]).toHaveTextContent(/Done · today/);
    expect(await within(running).findByText("Thermodynamics")).toBeInTheDocument();
  });

  it("opens to the per-step table, and Stop asks first", async () => {
    jobs = [job("j1", "running")];
    renderPage();
    const row = (await screen.findAllByTestId("job-row"))[0];
    await userEvent.click(within(row).getByRole("button", { expanded: false }));
    expect(await within(row).findByRole("table")).toBeInTheDocument();
    await userEvent.click(within(row).getByTestId("job-stop"));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("Stop this?");
    expect(within(dialog).getByRole("button", { name: "Keep going" })).toBeInTheDocument();
  });

  it("every task in progress shows Stop in its row without opening it, and a finished one does not (ADR-0033)", async () => {
    jobs = [job("j1", "running"), job("j4", "queued", { job_type: "model_setup", video_id: null } as Partial<Job>),
      job("j2", "succeeded", { progress: 1, finished_at: new Date().toISOString() })];
    renderPage();
    const rows = await screen.findAllByTestId("job-row");
    const byStatus = (s: string) => rows.find((r) => r.getAttribute("data-status") === s)!;
    expect(within(byStatus("running")).getByRole("button", { name: /^Stop / })).toBeVisible();
    expect(within(byStatus("queued")).getByRole("button", { name: "Stop Downloading models" })).toBeVisible();
    expect(within(byStatus("succeeded")).queryByTestId("job-stop")).toBeNull();
    await userEvent.click(within(byStatus("queued")).getByTestId("job-stop"));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("Models already downloaded are kept.");
    await userEvent.click(within(dialog).getByRole("button", { name: "Stop it" }));
    await waitFor(() => expect(cancelled).toContain("j4"));
  });

  it("a failed row is open, says what happened in one sentence, offers Try again and keeps the code in Details", async () => {
    jobs = [job("j3", "failed", { progress: 0.1, error: { code: "E_PROBE_FAILED", message: "ffprobe exited 1", stage: "probe", retryable: false } as Job["error"] })];
    renderPage();
    const row = (await screen.findAllByTestId("job-row"))[0];
    expect(within(row).getByRole("button", { expanded: true })).toBeInTheDocument();
    expect(within(row).getByRole("alert")).toHaveTextContent("This file could not be read as a video. Try another copy of it.");
    expect(within(row).getByRole("button", { name: "Try again" })).toBeInTheDocument();
    expect(within(row).getByText("Details")).toBeInTheDocument();
    expect(row).toHaveTextContent("Did not finish");
  });

  it("a list that did not load says so with Try again", async () => {
    jobsFail = true;
    renderPage();
    expect(await screen.findByRole("alert")).toHaveTextContent("Something went wrong inside WeLe");
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
  });
});

describe("the graphics card line", () => {
  it("says free, or what the card is doing, with its model behind Details", async () => {
    jobs = [];
    renderPage();
    expect(await screen.findByText("Graphics card: free")).toBeInTheDocument();
    expect(screen.getByText("RTX: 4000 of 12000 MB in use, 60 °C")).toBeInTheDocument();
  });

  it("warns when it is slowed down", async () => {
    jobs = [];
    gpu = { ...gpu, throttled: true, throttle_reasons: ["heat"], lease: { holder_kind: "worker", purpose: "asr", since: null, waiting: 0 } };
    renderPage();
    expect(await screen.findByText("Graphics card: getting a lecture ready")).toBeInTheDocument();
    expect(await screen.findByText(/slowed down: heat/)).toBeInTheDocument();
  });
});

describe("whenText", () => {
  const now = new Date(2026, 10, 13, 15, 0);
  it("says today, yesterday, or the date", () => {
    expect(whenText(new Date(2026, 10, 13, 14, 2).toISOString(), now)).toBe("today 14:02");
    expect(whenText(new Date(2026, 10, 12, 9, 30).toISOString(), now)).toBe("yesterday 09:30");
    expect(whenText(new Date(2026, 9, 1, 9, 30).toISOString(), now)).toMatch(/09:30$/);
    expect(whenText(null)).toBe("");
  });
});
