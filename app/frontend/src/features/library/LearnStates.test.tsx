import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { VideoSummary } from "@/contracts/_generated";
import { saveResume } from "@/lib/store/resume";

vi.mock("sonner", () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }) }));
const setAddOpen = vi.fn();
vi.mock("@/features/uploads", () => ({ useAddLectures: () => ({ setAddOpen }) }));

import { AskBox } from "./AskBox";
import { ContinueSection } from "./ContinueSection";
import { Library } from "./LibraryPage";

function summary(id: string, title: string, over: Partial<VideoSummary> = {}): VideoSummary {
  return {
    video_id: id, title, status: "ready", progress: 1, duration_s: 600, primary_language: "en", languages: ["en"], source_type: "upload",
    poster_url: null, created_at: "2026-11-01T00:00:00Z", ready_at: null, chapters_ready: false, needs_input: null, active_job: null, last_error: null, ...over,
  } as VideoSummary;
}
const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });

let items: VideoSummary[] = [];
let listFails = false;
beforeEach(() => {
  localStorage.clear();
  setAddOpen.mockClear();
  listFails = false;
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const path = new URL(String(input), "http://localhost").pathname.replace("/api/v1", "");
    if (path === "/videos") return listFails ? json({ error: { code: "E_INTERNAL", message: "boom", details: {} } }, 500) : json({ items, next_cursor: null });
    if (path === "/quiz/cards") return json({ items: [] });
    if (path === "/storage") return json({ level: "warning", used_bytes: 90, budget_bytes: 100, breakdown: {} });
    return json({ error: { code: "E_NOT_FOUND", message: path, details: {} } }, 404);
  }));
});
afterEach(() => vi.unstubAllGlobals());

function wrap(node: React.ReactNode) {
  return render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter>{node}</MemoryRouter></QueryClientProvider>);
}

describe("Learn: its states (AUDIT_AND_UI_BLUEPRINT 6.1)", () => {
  it("has one h1 with the green phrase, and the hero field is disabled with its visible line when no lecture is ready", async () => {
    items = [summary("a", "Thermodynamics", { status: "transcribing", progress: 0.2 })];
    wrap(<Library />);
    const h1 = screen.getByRole("heading", { level: 1 });
    expect(h1).toHaveTextContent("What do you want to understand today?");
    expect(h1.querySelector("em")).toHaveTextContent("understand today?");
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    await screen.findByTestId("video-card");
    expect(screen.getByRole("combobox")).toBeDisabled();
    expect(screen.getByText("Add a lecture first, then ask it anything")).toBeVisible();
    expect(screen.queryByLabelText("Questions to try")).toBeNull();
  });

  it("shows skeleton rows and a counts placeholder while it loads", () => {
    items = [];
    wrap(<Library />);
    expect(screen.getAllByTestId("lecture-row-skeleton")).toHaveLength(4);
  });

  it("an empty library shows the first-run steps and opens Add lectures", async () => {
    items = [];
    wrap(<Library />);
    expect(await screen.findByText("Your first lecture is three steps away")).toBeInTheDocument();
    expect(screen.getAllByRole("heading", { level: 3 }).map((h) => h.textContent)).toEqual(["Add a lecture", "WeLe listens and reads", "Ask anything"]);
    await userEvent.click(screen.getByRole("button", { name: "Add lectures" }));
    expect(setAddOpen).toHaveBeenCalledWith(true);
  });

  it("filters by group, shows a count of 0 without disabling the tab, and 'No lectures match' offers to show all", async () => {
    items = [summary("a", "Thermodynamics"), summary("b", "Optics", { status: "failed", last_error: { code: "E_INTERNAL", message: "x" } as VideoSummary["last_error"] })];
    wrap(<Library />);
    await screen.findAllByTestId("video-card");
    await userEvent.click(screen.getByRole("tab", { name: /^Needs attention ?1$/ }));
    expect(screen.getAllByTestId("video-card").map((c) => c.dataset.videoId)).toEqual(["b"]);
    const processing = screen.getByRole("tab", { name: /^Getting ready ?0$/ });
    expect(processing).toBeEnabled();
    await userEvent.click(processing);
    const empty = await screen.findByTestId("empty-state");
    expect(within(empty).getByRole("heading", { name: "No lectures match" })).toBeInTheDocument();
    await userEvent.click(within(empty).getByRole("button", { name: "Show all lectures" }));
    expect(screen.getAllByTestId("video-card")).toHaveLength(2);
  });

  it("a list that failed to load says so in a danger notice", async () => {
    listFails = true;
    wrap(<Library />);
    expect(await screen.findByText(/Something went wrong inside WeLe/)).toBeInTheDocument();
  });

  it("the storage notice appears at the warning level with a link to Storage", async () => {
    items = [summary("a", "Thermodynamics")];
    wrap(<Library />);
    const link = await screen.findByRole("link", { name: "Free up space" });
    expect(link).toHaveAttribute("href", "/storage");
    expect(link.closest("[role=status]")).toHaveAttribute("data-tone", "warning");
  });

  it("Filters opens the language and sort selects in place", async () => {
    items = [summary("a", "Thermodynamics")];
    wrap(<Library />);
    await screen.findByTestId("video-card");
    const filters = screen.getByRole("button", { name: "Filters" });
    expect(filters).toHaveAttribute("aria-expanded", "false");
    await userEvent.click(filters);
    expect(filters).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByLabelText("Language")).toBeVisible();
    expect(screen.getByLabelText("Sort")).toBeVisible();
  });
});

describe("Continue (M16)", () => {
  it("lists a started lecture and leaves out one whose chapters are all done", () => {
    const a = summary("a", "Neural networks 2");
    const b = summary("b", "Optics");
    saveResume("a", 300, 600);
    saveResume("b", 300, 600);
    localStorage.setItem("wele.progress.b", JSON.stringify({ v: 1, ranges: [[0, 600]], marked: [], at: Date.now() }));
    const { container } = wrap(<ContinueSection videos={[a, b]} resumes={{ a: { t: 300, d: 600, at: 2 }, b: { t: 300, d: 600, at: 1 } }} />);
    // no chapters are loaded, so a lecture is "finished" by the whole-lecture pseudo-chapter once 90% is covered
    const cards = container.querySelectorAll("[data-testid=continue-card]");
    expect(cards.length).toBe(1);
    expect(cards[0]).toHaveTextContent("Neural networks 2");
    expect(cards[0]).toHaveTextContent("From 05:00");
  });
});

describe("AskBox: the hero field", () => {
  it("sends the question and clears the field", async () => {
    const onAsk = vi.fn();
    wrap(<AskBox videos={[summary("a", "Thermodynamics")]} anyReady onAsk={onAsk} onHistory={vi.fn()} />);
    await userEvent.type(screen.getByRole("combobox"), "What is entropy?");
    await userEvent.click(screen.getByRole("button", { name: "Ask" }));
    expect(onAsk).toHaveBeenCalledWith("What is entropy?");
    expect(screen.getByRole("combobox")).toHaveValue("");
  });
});
