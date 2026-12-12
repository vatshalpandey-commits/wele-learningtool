import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const setAddOpen = vi.fn();
vi.mock("@/features/uploads", () => ({
  useAddLectures: () => ({ setAddOpen }),
}));

import { dismissSetup, setupDismissed } from "./dismissed";
import { SetupWizard } from "./SetupWizard";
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

const GB = 1_000_000_000;
const TOKEN = "hf_wizardTestToken123";
const status = (over: Partial<{ complete: boolean; fail: boolean; missing: boolean }> = {}) => ({
  setup_complete: over.complete ?? false,
  checks: [
    { check: "Python", status: "ok", detail: "3.12.8", fix: null },
    { check: "FFmpeg", status: over.fail ? "fail" : "ok", detail: over.fail ? "not found" : "7.1", fix: over.fail ? "Install FFmpeg (runbook section 2)" : null },
    { check: "Model embed.bge-m3", status: "ok", detail: "BAAI/bge-m3", fix: null },
  ],
  models: [
    { model_key: "embed.bge-m3", role: "embedding", present: true, size_bytes: 2.3 * GB, gated: false },
    { model_key: "asr.indicconformer-600m", role: "asr", present: !over.missing, size_bytes: 2.5 * GB, gated: true },
    { model_key: "asr.whisper-large-v3", role: "asr", present: !over.missing, size_bytes: 3 * GB, gated: false },
    { model_key: "lid.whisper-large-v3", role: "lid", present: !over.missing, size_bytes: 3 * GB, gated: false },
    { model_key: "vlm.qwen3.6-35b-a3b", role: "vlm", present: false, size_bytes: 23 * GB, gated: false },
  ],
});
const job = { job_id: "33333333-3333-4333-8333-333333333333", job_type: "model_setup", status: "running", video_id: null };

describe("First-run wizard", () => {
  it("shows each failed check with its fix and keeps Next disabled until the checks pass", async () => {
    routes = { "GET /setup/status": status({ fail: true, missing: true }) };
    wrap(<SetupWizard />);
    expect(await screen.findByText("Install FFmpeg (runbook section 2)", { exact: false })).toBeInTheDocument();
    expect(screen.queryByText("Model embed.bge-m3")).not.toBeInTheDocument(); // model rows belong to the next step
    expect(screen.getByRole("button", { name: "Continue" })).toBeDisabled();
    routes["GET /setup/status"] = status({ missing: true });
    await userEvent.click(screen.getByRole("button", { name: "Check again" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Continue" })).toBeEnabled());
  });

  it("downloads with the token sent once in the body, then clears the field", async () => {
    routes = { "GET /setup/status": status({ missing: true }), "POST /setup/models": job, [`GET /jobs/${job.job_id}`]: { job, stages: [], events: [] } };
    wrap(<SetupWizard />);
    await userEvent.click(await screen.findByRole("button", { name: "Continue" }));
    const list = await screen.findByRole("list", { name: "Models" });
    expect(within(list).getByRole("link", { name: /Accept the model terms first/ })).toHaveAttribute("href", expect.stringContaining("huggingface.co/ai4bharat"));
    expect(screen.getByText(/Models to download/)).toHaveTextContent(formatBytes(5.5 * GB)); // shared files once, optional model not counted
    expect(within(list).getByText(/same files as asr.whisper-large-v3/)).toBeInTheDocument();
    expect(within(list).getByText(/optional \(deep mode\)/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Continue" })).toBeDisabled(); // a required model is missing
    const field = screen.getByLabelText(/Hugging Face read token/);
    expect(field).toHaveAttribute("type", "password");
    expect(field).toHaveAttribute("autocomplete", "off");
    await userEvent.type(field, TOKEN);
    await userEvent.click(screen.getByRole("button", { name: "Download" }));
    await waitFor(() => expect(calls.find((c) => c.method === "POST")?.body).toEqual({ hf_token: TOKEN }));
    await waitFor(() => expect(field).toHaveValue(""));
    expect(calls.filter((c) => c.url.includes(TOKEN) || (c.body && c.method !== "POST" && JSON.stringify(c.body).includes(TOKEN)))).toEqual([]);
    expect(localStorage.getItem("wele.setup.token")).toBeNull();
    expect(JSON.stringify({ ...localStorage, ...sessionStorage })).not.toContain(TOKEN);
  });

  it("walks to the test video and the done step", async () => {
    routes = {
      "GET /setup/status": status({ complete: true }),
      "GET /videos": { items: [{ video_id: "11111111-1111-4111-8111-111111111111", title: "Short test", status: "ready" }], next_cursor: null },
      "GET /health": { offline_guard: { enabled: true, last_self_test_at: "2026-11-09T10:00:00.000Z", blocked_last_24h: 0 } },
    };
    wrap(<SetupWizard />);
    await userEvent.click(await screen.findByRole("button", { name: "Continue" }));
    await userEvent.click(screen.getByRole("button", { name: "Continue" }));
    await userEvent.click(screen.getByRole("button", { name: "Add a test video" }));
    expect(setAddOpen).toHaveBeenCalledWith(true);
    expect(await screen.findByRole("link", { name: /What is explained here/ })).toHaveAttribute("href", "/videos/11111111-1111-4111-8111-111111111111?t=30");
    await userEvent.click(screen.getByRole("button", { name: "Continue" }));
    expect(await screen.findByText("On")).toBeInTheDocument();
    sessionStorage.clear();
    await userEvent.click(screen.getByRole("button", { name: "Go to the library" }));
    expect(setupDismissed()).toBe(true);
  });

  it("shows four numbered steps with only the current one open, the step count and one h1", async () => {
    routes = { "GET /setup/status": status({ missing: true }) };
    wrap(<SetupWizard />);
    await screen.findByRole("button", { name: "Continue" });
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    expect(screen.getByRole("heading", { level: 1 }).querySelector("em")).toHaveTextContent("then you can learn.");
    expect(screen.getByTestId("page-header")).toHaveTextContent("Set up · Step 1 of 4");
    const triggers = ["Check this PC", "Download the models", "Try a test video", "Done"].map((n) => screen.getByRole("button", { name: n }));
    expect(triggers.map((t) => t.getAttribute("aria-expanded"))).toEqual(["true", "false", "false", "false"]);
    await userEvent.click(screen.getByRole("button", { name: "Continue" }));
    await screen.findByRole("list", { name: "Models" });
    expect(screen.getByTestId("page-header")).toHaveTextContent("Step 2 of 4");
    expect(triggers.map((t) => t.getAttribute("aria-expanded"))).toEqual(["false", "true", "false", "false"]);
    // the finished step shows a done dot (its word is for screen readers)
    expect(within(triggers[0].closest("li")!).getByText("Done")).toBeInTheDocument();
  });

  it("each check has a status in words, and a failed one says what to do; Continue says why it is off", async () => {
    routes = { "GET /setup/status": status({ fail: true }) };
    wrap(<SetupWizard />);
    const checks = await screen.findByRole("list", { name: "Checks" });
    expect(within(checks).getAllByText("OK")).toHaveLength(1);
    expect(within(checks).getByText("Failed")).toBeInTheDocument();
    expect(screen.getByText(/1 check failed. Fix it, then check again./)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Continue" })).toBeDisabled();
    expect(screen.getByText("Continue is available when every check passes.")).toBeInTheDocument();
  });

  it("Do this later leaves setup for the library", async () => {
    routes = { "GET /setup/status": status() };
    sessionStorage.clear();
    wrap(<SetupWizard />);
    await userEvent.click(await screen.findByRole("button", { name: "Do this later" }));
    expect(setupDismissed()).toBe(true);
    sessionStorage.clear();
  });

  it("says it is running the checks, and when the status did not load, Try again", async () => {
    routes = { "GET /setup/status": () => json({ error: { code: "E_INTERNAL", message: "boom", details: {} } }, 500) };
    wrap(<SetupWizard />);
    expect(screen.getByRole("status")).toHaveTextContent("Running the checks…");
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not load the setup status.");
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
  });

  it("remembers a dismissal for this browser session only", () => {
    sessionStorage.clear();
    expect(setupDismissed()).toBe(false);
    dismissSetup();
    expect(setupDismissed()).toBe(true);
    sessionStorage.clear();
  });
});
