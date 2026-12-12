import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

const toast = vi.hoisted(() => Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }));
vi.mock("sonner", () => ({ toast }));
import type { QuizCard } from "@/contracts/_generated";
import { CardDeck } from "./CardDeck";

describe("quiz cards (ADR-0019)", () => {
  const card = (n: number): QuizCard => ({
    card_id: `c${n}`, quiz_id: "q", video_id: "v1", video_title: "Gradient descent", language: "en", question: `Question ${n}?`, answer: `Answer ${n}.`,
    citation: { key: "E1", kind: "record", video_id: "v1", video_title: null, record_id: "r", chapter_id: null, content_type: "audio_transcript", start: 40, end: 45,
      start_hms: "00:00:40", end_hms: "00:00:45", frame_id: null, thumb_url: null, segment_refs: [] },
    created_at: "", due_at: "", step: 0, last_result: null,
  });

  it("shows one card at a time, the answer on request, and a summary at the end", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(card(1)), { status: 200, headers: { "content-type": "application/json" } })));
    const onPlay = vi.fn();
    render(<QueryClientProvider client={new QueryClient()}><CardDeck cards={[card(1), card(2)]} onPlay={onPlay} /></QueryClientProvider>);
    expect(screen.getByText("Question 1?")).toBeInTheDocument();
    expect(screen.queryByText("Answer 1.")).toBeNull();
    await userEvent.click(screen.getByRole("button", { name: /Play the moment at 00:40/ }));
    expect(onPlay).toHaveBeenCalled();
    await userEvent.click(screen.getByRole("button", { name: "Show the answer" }));
    expect(screen.getByText("Answer 1.")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Got it" }));
    await userEvent.click(screen.getByRole("button", { name: "Show the answer" }));
    await userEvent.click(screen.getByRole("button", { name: "Not yet" }));
    expect(screen.getByText("You knew 1 of 2")).toBeInTheDocument();
    vi.unstubAllGlobals();
  });

  it("M10: says when a card's result was not saved, and moves on", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ error: { code: "E_INTERNAL", message: "x", details: {} } }), { status: 500, headers: { "content-type": "application/json" } })));
    render(<QueryClientProvider client={new QueryClient({ defaultOptions: { mutations: { retry: false } } })}><CardDeck cards={[card(1), card(2)]} onPlay={vi.fn()} /></QueryClientProvider>);
    await userEvent.click(screen.getByRole("button", { name: "Show the answer" }));
    await userEvent.click(screen.getByRole("button", { name: "Got it" }));
    expect(screen.getByText("Question 2?")).toBeInTheDocument(); // the next card is not held back
    await waitFor(() => expect(toast.error).toHaveBeenCalledWith("That card's result was not saved. It will come back in today's review."));
    vi.unstubAllGlobals();
  });
});
