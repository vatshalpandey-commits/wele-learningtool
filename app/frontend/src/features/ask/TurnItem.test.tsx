import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { keys } from "@/api/keys";
import type { QaTurn } from "@/contracts/_generated";
import { TurnItem, errorText, statusLine } from "./TurnItem";

describe("one sentence per error code (P-6)", () => {
  it("question errors say what to do, and a stopped answer says so plainly", () => {
    const turn = (code: string, message = "x", details?: object) => ({ error: { code, message, details } }) as unknown as QaTurn;
    expect(errorText(turn("E_CANCELLED"))).toBe("You stopped this answer.");
    expect(errorText(turn("E_LEASE_TIMEOUT", "x", { holder_title: "Lecture 4" }))).toBe("The graphics card is busy with Lecture 4. Ask again in a few minutes.");
    expect(errorText(turn("E_VALIDATION", "The video is only 12 minutes long."))).toBe("The video is only 12 minutes long.");
    expect(errorText(turn("E_OLLAMA_UNAVAILABLE"))).not.toContain("E_");
    expect(statusLine("waiting_gpu", "processing Lecture 4")).toBe("Waiting for the graphics card, which is busy with Lecture 4");
    expect(statusLine("retrieving", "")).toBe("Finding the moments that answer it");
  });
});

describe("M11: Answer ready", () => {
  const base = { turn_id: "t1", scope: "video", video_id: "v1", question_text: "What is backpropagation?", question_mode: "typed", question_language: "en",
    question_script: null, question_normalized: null, intent: null, deep_mode: false, error: null, model_ref: null, latency_ms: 1200, lease_wait_ms: null,
    created_at: "2026-11-12T00:00:00Z" };
  const answer = { language: "en", script: "Latn", translated: false, insufficient_evidence: false, low_confidence: false, suggestions: [],
    sentences: [{ text: "It is the chain rule.", text_en: null, citations: [] }] };

  it("is announced once when an answer finishes, and not for answers already in the history", async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false, enabled: false } } });
    const working = { ...base, status: "answering", answer: null } as unknown as QaTurn;
    client.setQueryData(keys.turn("t1"), working);
    render(<QueryClientProvider client={client}><ul><TurnItem turnId="t1" initial={working} handlers={{ onCitation: vi.fn() }} library={false} onRetry={vi.fn()} /></ul></QueryClientProvider>);
    expect(screen.queryByText("Answer ready")).toBeNull();
    await act(async () => { client.setQueryData(keys.turn("t1"), { ...base, status: "completed", answer }); await new Promise((r) => setTimeout(r, 10)); });
    expect(screen.getByRole("status", { name: "" })).toHaveTextContent("Answer ready");
    expect(screen.getAllByText("Answer ready")).toHaveLength(1);

    const past = new QueryClient({ defaultOptions: { queries: { retry: false, enabled: false } } });
    const done = { ...base, turn_id: "t2", status: "completed", answer } as unknown as QaTurn;
    past.setQueryData(keys.turn("t2"), done);
    render(<QueryClientProvider client={past}><ul><TurnItem turnId="t2" initial={done} handlers={{ onCitation: vi.fn() }} library={false} onRetry={vi.fn()} /></ul></QueryClientProvider>);
    expect(screen.getAllByText("Answer ready")).toHaveLength(1);
  });
});
