import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Chapter, TranscriptSegment } from "@/contracts/_generated";
import { MiniPlayer } from "./MiniPlayer";
import { createStore, createTimeStore } from "./player/timeStore";
import type { PlayerApi, PlayerState } from "./player/usePlayer";
import { ReadingMode } from "./ReadingMode";
import { PARAGRAPH_GAP_S, buildBlocks, paragraphsOf } from "./readingBlocks";

const seg = (n: number, start: number, end: number, over: Partial<TranscriptSegment> = {}): TranscriptSegment => ({
  segment_id: `seg_${n}`, start, end, start_hms: "", language: "en", script: "latin", text: `Sentence ${n}.`, source_text: null, corrected: false, confidence: 0.9, ...over,
}) as TranscriptSegment;
const chapter = (n: number, start: number, end: number, title: string) => ({ chapter_id: `ch_00${n}`, start, end, start_hms: "", title, summary: "s", frame_ids: [] }) as Chapter;

describe("paragraphsOf: the paragraph rule", () => {
  it("joins consecutive segments", () => {
    const out = paragraphsOf([seg(1, 0, 2), seg(2, 2.2, 4), seg(3, 4.5, 6)]);
    expect(out).toHaveLength(1);
    expect(out[0].segments).toHaveLength(3);
    expect(out[0].start).toBe(0);
  });
  it(`breaks at a gap of ${PARAGRAPH_GAP_S} s or more, but not below it`, () => {
    expect(paragraphsOf([seg(1, 0, 2), seg(2, 3.4, 5)])).toHaveLength(1); // 1.4 s
    expect(paragraphsOf([seg(1, 0, 2), seg(2, 3.5, 5)])).toHaveLength(2); // 1.5 s
  });
  it("breaks after 5 segments", () => {
    const six = [0, 1, 2, 3, 4, 5].map((i) => seg(i, i * 2, i * 2 + 2));
    expect(paragraphsOf(six).map((p) => p.segments.length)).toEqual([5, 1]);
  });
  it("breaks when the language changes", () => {
    const out = paragraphsOf([seg(1, 0, 2), seg(2, 2, 4, { language: "hi" }), seg(3, 4, 6, { language: "hi" })]);
    expect(out.map((p) => p.segments.length)).toEqual([1, 2]);
  });
});

describe("buildBlocks", () => {
  it("one block per chapter, in order, each with its title; a chapter without speech has none", () => {
    const blocks = buildBlocks([seg(1, 0, 2), seg(2, 100, 102), seg(3, 700, 702)], [chapter(1, 0, 90, "Intro"), chapter(2, 90, 300, "Middle"), chapter(3, 300, 600, "Silent"), chapter(4, 600, 900, "End")]);
    expect(blocks.map((b) => b.title)).toEqual(["Intro", "Middle", "End"]);
    expect(blocks.map((b) => b.start)).toEqual([0, 100, 700]);
  });
  it("a segment before the first chapter belongs to it", () => {
    expect(buildBlocks([seg(1, 1, 2)], [chapter(1, 5, 90, "Intro")]).map((b) => b.title)).toEqual(["Intro"]);
  });
  it("without chapters: a block every five minutes with no title", () => {
    const blocks = buildBlocks([seg(1, 0, 2), seg(2, 299, 301), seg(3, 300, 302), seg(4, 950, 952)], []);
    expect(blocks.map((b) => b.title)).toEqual([null, null, null]);
    expect(blocks.map((b) => b.paragraphs.flatMap((p) => p.segments.map((s) => s.segment_id)))).toEqual([["seg_1", "seg_2"], ["seg_3"], ["seg_4"]]);
  });
});

const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });

function fakePlayer(over: Partial<PlayerState> = {}) {
  const store = createTimeStore(0);
  const state = createStore<PlayerState>({ duration: 600, playing: false, volume: 1, muted: false, rate: 1, ...over });
  const player = { videoRef: { current: null }, store, state, seek: vi.fn((t: number) => store.set(t)), toggle: vi.fn(), setRate: vi.fn(), setVolume: vi.fn(), toggleMute: vi.fn(), fullscreen: vi.fn(), skip: vi.fn(), getTime: () => store.get() } as unknown as PlayerApi;
  return player;
}

let transcript: Response | (() => Response);
const SEGMENTS = [seg(1, 0, 3), seg(2, 3.2, 6), seg(3, 9, 12), seg(4, 700, 703, { language: "hi", text: "हिन्दी वाक्य।" })];
beforeEach(() => {
  // jsdom has no layout: a selection has no box
  Range.prototype.getBoundingClientRect = () => ({ left: 100, top: 100, width: 50, height: 20, right: 150, bottom: 120, x: 100, y: 100, toJSON: () => ({}) }) as DOMRect;
  transcript = json({ video_id: "v1", view: "orig", status: "ready", job_id: null, segments: SEGMENTS });
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const path = new URL(String(input), "http://localhost").pathname.replace("/api/v1", "");
    if (path === "/videos/v1/transcript") return typeof transcript === "function" ? transcript() : transcript.clone();
    return json({ error: { code: "E_NOT_FOUND", message: path, details: {} } }, 404);
  }));
});
afterEach(() => { vi.unstubAllGlobals(); window.getSelection()?.removeAllRanges(); });

function renderReading(props: Partial<React.ComponentProps<typeof ReadingMode>> = {}, player = fakePlayer()) {
  const handlers = { onView: vi.fn(), onSeek: vi.fn(), onExplain: vi.fn(), onQuote: vi.fn(), onShowVideo: vi.fn(), onAsk: vi.fn() };
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={client}>
      <ReadingMode videoId="v1" title="Neural networks 2" player={player} chapters={[chapter(1, 0, 600, "Introduction"), chapter(2, 600, 900, "Hindi part")]} view="orig" {...handlers} {...props} />
    </QueryClientProvider>,
  );
  return { player, ...handlers };
}

describe("F4: Read mode", () => {
  it("shows paragraphs under chapter headings, each sentence a span", async () => {
    renderReading();
    const blocks = await screen.findAllByTestId("reading-block");
    expect(blocks).toHaveLength(2);
    expect(within(blocks[0]).getByRole("heading", { level: 2, name: "Introduction" })).toBeInTheDocument();
    expect(within(blocks[1]).getByRole("heading", { level: 2, name: "Hindi part" })).toBeInTheDocument();
    // 0 to 6 s joins into one paragraph; the 3 s gap before the next starts another
    const paragraphs = blocks[0].querySelectorAll("p");
    expect(paragraphs).toHaveLength(2);
    expect(paragraphs[0].querySelectorAll("[data-segment-id]")).toHaveLength(2);
    expect(blocks[1].querySelector("[data-segment-id]")).toHaveAttribute("lang", "hi");
    expect(blocks[0]).toHaveStyle({ contentVisibility: "auto" });
    expect(screen.getByRole("article", { name: "Transcript of Neural networks 2" })).toBeInTheDocument();
  });

  it("clicking a sentence seeks there; selecting text does not", async () => {
    const { onSeek } = renderReading();
    await userEvent.click(await screen.findByText("Sentence 2."));
    expect(onSeek).toHaveBeenCalledWith(3.2);
    onSeek.mockClear();
    const range = document.createRange();
    range.selectNodeContents(screen.getByText("Sentence 1."));
    window.getSelection()!.removeAllRanges();
    window.getSelection()!.addRange(range);
    fireEvent.click(screen.getByText("Sentence 3.")); // a click that ends a selection (a plain click would clear it first)
    expect(onSeek).not.toHaveBeenCalled();
  });

  it("the sentence playing now has the surface background and follows playback", async () => {
    const { player } = renderReading();
    await screen.findByText("Sentence 1.");
    act(() => player.store.set(4));
    const active = document.querySelector('[data-active="true"]') as HTMLElement;
    expect(active).toHaveTextContent("Sentence 2.");
    expect(active).toHaveClass("bg-surface");
    act(() => player.store.set(10));
    expect(document.querySelectorAll("[data-active]")).toHaveLength(1);
    expect(document.querySelector("[data-active]")).toHaveTextContent("Sentence 3.");
  });

  it("a scroll by hand stops the following for a while and shows Back to now", async () => {
    const scrolls = vi.spyOn(HTMLElement.prototype, "scrollIntoView");
    const { player } = renderReading();
    await screen.findByText("Sentence 1.");
    act(() => player.store.set(4));
    await waitFor(() => expect(scrolls).toHaveBeenCalled());
    scrolls.mockClear();
    act(() => { fireEvent.wheel(window); });
    const back = await screen.findByRole("button", { name: "Back to now" });
    act(() => player.store.set(10));
    expect(scrolls).not.toHaveBeenCalled();
    await userEvent.click(back);
    expect(scrolls).toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Back to now" })).toBeNull();
    scrolls.mockRestore();
  });

  it("the view row switches the transcript view, with the current one pressed", async () => {
    const { onView } = renderReading();
    await screen.findByText("Sentence 1.");
    const group = screen.getByRole("group", { name: "Transcript view" });
    expect(within(group).getAllByRole("button").map((b) => b.textContent)).toEqual(["Original", "English", "हिन्दी", "தமிழ்", "മലയാളം"]);
    expect(within(group).getByRole("button", { name: "Original" })).toHaveAttribute("aria-pressed", "true");
    await userEvent.click(within(group).getByRole("button", { name: "English" }));
    expect(onView).toHaveBeenCalledWith("en");
  });

  it("selecting text offers Explain this and Add to notes with the moment it starts at", async () => {
    const { onExplain, onQuote } = renderReading();
    await screen.findByText("Sentence 3.");
    const range = document.createRange();
    range.selectNodeContents(screen.getByText("Sentence 3."));
    window.getSelection()!.removeAllRanges();
    window.getSelection()!.addRange(range);
    fireEvent.mouseUp(screen.getByRole("article"));
    const toolbar = await screen.findByTestId("selection-popover");
    await userEvent.click(within(toolbar).getByRole("button", { name: "Explain this" }));
    expect(onExplain).toHaveBeenCalledWith("Sentence 3.", 9);
    window.getSelection()!.addRange(range);
    fireEvent.mouseUp(screen.getByRole("article"));
    await userEvent.click(within(await screen.findByTestId("selection-popover")).getByRole("button", { name: "Add to notes" }));
    expect(onQuote).toHaveBeenCalledWith("Sentence 3.", 9);
  });

  it("without chapters it shows five-minute blocks with only a time", async () => {
    const { } = renderReading({ chapters: [] });
    const blocks = await screen.findAllByTestId("reading-block");
    expect(blocks).toHaveLength(2);
    expect(screen.queryAllByRole("heading", { level: 2 })).toHaveLength(0);
    expect(within(blocks[1]).getByRole("button", { name: "11:40" })).toBeInTheDocument();
  });

  it("each paragraph's time is a button, and the paragraphs are one tab stop", async () => {
    const { onSeek } = renderReading();
    await screen.findByText("Sentence 1.");
    const stops = document.querySelectorAll('[data-para-time][tabindex="0"]');
    expect(stops).toHaveLength(1);
    await userEvent.click(screen.getAllByRole("button", { name: /^Play from 00:09$/ })[0]);
    expect(onSeek).toHaveBeenCalledWith(9);
  });

  it("shows the shape of the text while it loads", () => {
    transcript = () => new Promise<Response>(() => undefined) as unknown as Response;
    renderReading();
    expect(screen.getByTestId("reading-skeleton")).toBeInTheDocument();
  });

  it("a lecture with no speech says so and offers Watch", async () => {
    transcript = json({ video_id: "v1", view: "orig", status: "ready", job_id: null, segments: [] });
    const { onShowVideo } = renderReading();
    expect(await screen.findByText("This lecture has no speech to read.")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Watch" }));
    expect(onShowVideo).toHaveBeenCalled();
  });

  it("a translation still being made shows the notice and the original", async () => {
    transcript = json({ video_id: "v1", view: "hi", status: "translating", job_id: "j", segments: SEGMENTS });
    renderReading({ view: "hi" });
    expect(await screen.findByText("Translating the transcript. The original is shown until it is ready.")).toBeInTheDocument();
    expect(screen.getByText("Sentence 1.")).toBeInTheDocument();
  });

  it("a transcript that did not load says so in a sentence", async () => {
    transcript = json({ error: { code: "E_INTERNAL", message: "boom", details: {} } }, 500);
    renderReading();
    expect(await screen.findByRole("alert")).toHaveTextContent("Something went wrong inside WeLe");
  });

  it("has no h1 of its own (the lecture header has it)", async () => {
    renderReading();
    await screen.findByText("Sentence 1.");
    expect(screen.queryAllByRole("heading", { level: 1 })).toHaveLength(0);
  });
});

describe("MiniPlayer", () => {
  function renderMini(over: Partial<PlayerState> = {}) {
    const player = fakePlayer(over);
    const onAsk = vi.fn();
    const onShowVideo = vi.fn();
    render(<MiniPlayer player={player} onAsk={onAsk} onShowVideo={onShowVideo} />);
    return { player, onAsk, onShowVideo };
  }

  it("has play, the clock, a seek bar, speed, Ask and Show video", async () => {
    const { player, onAsk, onShowVideo } = renderMini();
    const region = screen.getByRole("region", { name: "Player" });
    await userEvent.click(within(region).getByRole("button", { name: "Play" }));
    expect(player.toggle).toHaveBeenCalled();
    act(() => player.store.set(760));
    expect(region).toHaveTextContent("12:40 / 10:00");
    expect(within(region).getByRole("slider", { name: "Seek" })).toBeInTheDocument();
    await userEvent.selectOptions(within(region).getByRole("combobox", { name: "Playback speed" }), "1.5");
    expect(player.setRate).toHaveBeenCalledWith(1.5);
    await userEvent.click(within(region).getByRole("button", { name: "Ask" }));
    expect(onAsk).toHaveBeenCalled();
    await userEvent.click(within(region).getByRole("button", { name: "Show video" }));
    expect(onShowVideo).toHaveBeenCalled();
  });

  it("says Pause while playing", () => {
    renderMini({ playing: true });
    expect(screen.getByRole("button", { name: "Pause" })).toBeInTheDocument();
  });

  it("the seek bar seeks with the arrow keys", async () => {
    const { player } = renderMini();
    act(() => player.store.set(100));
    screen.getByRole("slider", { name: "Seek" }).focus();
    await userEvent.keyboard("{ArrowRight}");
    expect(player.seek).toHaveBeenCalledWith(101);
  });

  it("is 56 px tall, with a 1.5 px rule above it, and keeps only play, the clock and Ask under 640 px", () => {
    renderMini();
    const region = screen.getByRole("region", { name: "Player" });
    expect(region).toHaveClass("sticky", "bottom-0", "border-t-[1.5px]", "border-rule-strong", "bg-canvas");
    expect(region.firstElementChild).toHaveClass("h-14");
    expect(screen.getByRole("button", { name: "Show video" })).toHaveClass("hidden", "sm:inline-flex");
    expect(screen.getByRole("slider", { name: "Seek" }).closest(".hidden")).not.toBeNull();
  });
});
