import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("sonner", () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }) }));

import { QuestionPanel } from "./QuestionPanel";
import { createAskRequests } from "./requests";

const posts: Record<string, unknown>[] = [];
/** Turns the history answers with (GET /qa/turns), and by id. */
let history: Record<string, unknown>[] = [];

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
}

beforeEach(() => {
  posts.length = 0;
  history = [];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (init?.method === "POST" && url.endsWith("/qa/turns")) {
      const body = JSON.parse(String(init.body)) as Record<string, unknown>;
      posts.push(body);
      return json({ turn_id: `t${posts.length}`, scope: body.scope, video_id: body.video_id, status: "queued", question_text: body.question_text, question_mode: "typed",
        question_language: null, question_script: null, question_normalized: null, intent: null, deep_mode: false, answer: null, error: null, model_ref: null,
        latency_ms: null, lease_wait_ms: null, created_at: "2026-11-12T00:00:00Z" }, 202);
    }
    if (url.includes("/qa/turns?")) return json({ items: history, next_cursor: null });
    const one = url.match(/\/qa\/turns\/([^/?]+)$/);
    if (one) return json(history.find((t) => t.turn_id === one[1]) ?? {});
    return json({});
  }));
});
afterEach(() => vi.unstubAllGlobals());

function panel(requests: ReturnType<typeof createAskRequests>, client = new QueryClient({ defaultOptions: { queries: { retry: false } } })) {
  return <QueryClientProvider client={client}><QuestionPanel videoId="v1" handlers={{ onCitation: vi.fn() }} requests={requests} /></QueryClientProvider>;
}

describe("H2: a question handed to the panel is asked once", () => {
  it("is not asked again when the panel is closed and opened", async () => {
    const requests = createAskRequests();
    requests.push({ kind: "text", text: "What is backpropagation?" });
    const first = render(panel(requests));
    await waitFor(() => expect(posts).toHaveLength(1));
    first.unmount();
    render(panel(requests));
    await new Promise((r) => setTimeout(r, 100));
    expect(posts).toHaveLength(1);
    expect(posts[0]).toMatchObject({ question_text: "What is backpropagation?" });
  });

  it("asks a request pushed while the panel is open, and a Look closer with its slide", async () => {
    const requests = createAskRequests();
    render(panel(requests));
    requests.push({ kind: "look", frameId: "kf_00002", atS: 30 });
    await waitFor(() => expect(posts).toHaveLength(1));
    expect(posts[0]).toMatchObject({ look_closer_frame_id: "kf_00002", playback_time_s: 30 });
  });
});

describe("H3: Enter and Ask again", () => {
  it("two Enter presses in one tick send one question", async () => {
    render(panel(createAskRequests()));
    const box = screen.getByRole("textbox", { name: "Your question" });
    await userEvent.type(box, "What is a gradient?");
    fireEvent.keyDown(box, { key: "Enter" });
    fireEvent.keyDown(box, { key: "Enter" });
    await new Promise((r) => setTimeout(r, 100));
    expect(posts).toHaveLength(1);
  });

  it("asks a whole-library question again about the whole library", async () => {
    history = [{ turn_id: "old", scope: "library", video_id: null, status: "failed", question_text: "Where else is dropout covered?", question_mode: "typed",
      question_language: "en", question_script: null, question_normalized: null, intent: null, deep_mode: false, answer: null,
      error: { code: "E_INTERNAL", message: "boom", details: {} }, model_ref: null, latency_ms: null, lease_wait_ms: null, created_at: "2026-11-12T00:00:00Z" }];
    render(panel(createAskRequests()));
    await userEvent.click(await screen.findByRole("button", { name: /Ask again/ }));
    await waitFor(() => expect(posts).toHaveLength(1));
    expect(posts[0]).toMatchObject({ scope: "library", video_id: null, question_text: "Where else is dropout covered?" });
  });
});
