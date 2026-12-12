import { render as renderPlain, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useEffect, useRef, useState, type ReactElement } from "react";
import { TooltipProvider } from "@/design";
import { describe, expect, it, vi } from "vitest";
import { AnswerView } from "@/features/ask";
import type { Answer, Citation, FrameSummary } from "@/contracts/_generated";
import { createStore, createTimeStore } from "./player/timeStore";
import { usePlayer, type PlayerApi } from "./player/usePlayer";
import { VideoStage } from "./VideoStage";
import { Seekbar } from "./Seekbar";

/** Answers hold citation chips, whose tooltips need the app's one provider (M15). */
const render = (ui: ReactElement) => renderPlain(ui, { wrapper: TooltipProvider });

const citation = (key: string, start: number, extra: Partial<Citation> = {}): Citation => ({
  key, kind: "record", video_id: "v1", video_title: null, record_id: "r1", chapter_id: null, content_type: "audio_transcript", start, end: start + 3,
  start_hms: "00:00:00", end_hms: "00:00:00", frame_id: null, thumb_url: null, segment_refs: ["s_00007", "s_00008"], ...extra,
});

const answer = (sentences: Answer["sentences"]): Answer => ({
  language: "ta", script: "Taml", translated: true, sentences, insufficient_evidence: false, low_confidence: false, suggestions: [],
});

describe("citation chips", () => {
  it("clicking a transcript chip hands its start and segment refs to the player", async () => {
    const onCitation = vi.fn();
    const c = citation("E1", 754);
    render(<AnswerView answer={answer([{ text: "இப்போது கிரேடியன்ட் டிசென்ட்", text_en: "Now gradient descent", citations: [c] }])} handlers={{ onCitation }} />);
    const chip = screen.getByRole("button", { name: "Play from 12:34" });
    await userEvent.click(chip);
    expect(onCitation).toHaveBeenCalledWith(c);
    expect(onCitation.mock.calls[0][0].segment_refs).toEqual(["s_00007", "s_00008"]);
  });

  it("a frame chip shows the slide thumbnail and offers Look closer", async () => {
    const onCitation = vi.fn();
    const onLookCloser = vi.fn();
    const frame = citation("E2", 30, { frame_id: "kf_00002", thumb_url: "/media/frames/v1/kf_00002/thumb", content_type: "visual_description", segment_refs: [] });
    const { container } = render(<AnswerView answer={answer([{ text: "slide", text_en: null, citations: [frame] }])} handlers={{ onCitation, onLookCloser }} />);
    expect(container.querySelector("img")?.getAttribute("src")).toBe("/media/frames/v1/kf_00002/thumb");
    await userEvent.click(screen.getByRole("button", { name: "Open the slide at 00:30" }));
    expect(onCitation).toHaveBeenCalledWith(frame);
    await userEvent.click(screen.getByRole("button", { name: "Look closer at the slide at 00:30" }));
    expect(onLookCloser).toHaveBeenCalledWith(frame);
  });

  it("marks streamed sentences as a draft, and the final answer carries no draft marker", () => {
    const sentence = { text: "Draft sentence.", text_en: null, citations: [citation("E1", 5)] };
    const { rerender } = render(<AnswerView draftSentences={[sentence, undefined]} handlers={{ onCitation: vi.fn() }} language="en" />);
    expect(screen.getByText("Still writing")).toBeInTheDocument();
    expect(screen.getByTestId("answer-draft").querySelectorAll("[data-draft]")).toHaveLength(1);
    rerender(<AnswerView answer={{ ...answer([{ text: "Final sentence.", text_en: null, citations: [citation("E9", 5)] }]), language: "en", script: "Latn", translated: false }} handlers={{ onCitation: vi.fn() }} />);
    expect(screen.queryByText("Still writing")).not.toBeInTheDocument();
    expect(screen.getByText("Final sentence.")).toBeInTheDocument();
    expect(screen.queryByText("Draft sentence.")).not.toBeInTheDocument(); // the final answer replaces the draft
  });

  it("sets the language of each answer sentence and can show the English", async () => {
    render(<AnswerView answer={answer([{ text: "தமிழ் பதில்", text_en: "Tamil answer", citations: [citation("E1", 5)] }])} handlers={{ onCitation: vi.fn() }} />);
    expect(screen.getByText("தமிழ் பதில்")).toHaveAttribute("lang", "ta");
    await userEvent.click(screen.getByRole("button", { name: /Show the English/ }));
    expect(screen.getByText("Tamil answer")).toHaveAttribute("lang", "en");
  });

  it("says so when there is not enough evidence and offers the closest moments", async () => {
    const onCitation = vi.fn();
    render(<AnswerView answer={{ ...answer([]), insufficient_evidence: true, suggestions: [citation("E4", 90)] }} handlers={{ onCitation }} />);
    expect(screen.getByText("இந்த விரிவுரை இதைப் பற்றிப் பேசவில்லை.")).toHaveAttribute("lang", "ta"); // in the student's language
    await userEvent.click(screen.getByRole("button", { name: "Play from 01:30" }));
    expect(onCitation).toHaveBeenCalled();
  });
});

/** A <video> element whose time we can read back: the citation click must land the player within 1 s of the chip. */
function Harness({ onApi }: { onApi: (api: PlayerApi) => void }) {
  const player = usePlayer(100, null);
  const [clicked, setClicked] = useState<number | null>(null);
  useEffect(() => { onApi(player); });
  return (
    <>
      <video ref={player.videoRef} data-testid="v" />
      <AnswerView answer={answer([{ text: "x", text_en: null, citations: [citation("E1", 54.4)] }])} handlers={{ onCitation: (c) => { player.seek(c.start); setClicked(c.start); } }} />
      <output>{clicked}</output>
    </>
  );
}

describe("seeking", () => {
  it("clicking a citation moves the video to the cited start (within 1 s)", async () => {
    let api!: PlayerApi;
    render(<Harness onApi={(a) => { api = a; }} />);
    const video = screen.getByTestId("v") as HTMLVideoElement;
    let time = 0;
    Object.defineProperty(video, "currentTime", { get: () => time, set: (v: number) => { time = v; }, configurable: true });
    Object.defineProperty(video, "paused", { value: false, configurable: true });
    await userEvent.click(screen.getByRole("button", { name: "Play from 00:54" }));
    expect(Math.abs(time - 54.4)).toBeLessThan(1);
    expect(api.store.get()).toBeCloseTo(54.4);
  });

  it("clamps a seek into the video", () => {
    let api!: PlayerApi;
    render(<Harness onApi={(a) => { api = a; }} />);
    const video = screen.getByTestId("v") as HTMLVideoElement;
    let time = 0;
    Object.defineProperty(video, "currentTime", { get: () => time, set: (v: number) => { time = v; }, configurable: true });
    api.seek(5000);
    expect(time).toBe(100);
    api.seek(-3);
    expect(time).toBe(0);
  });
});

describe("captions (I20)", () => {
  function Switcher() {
    const ref = useRef<HTMLVideoElement | null>(null);
    const [view, setView] = useState<"orig" | "hi" | "ta" | null>(null);
    return (
      <>
        <VideoStage videoId="v1" title="Lecture" captions={view} videoRef={ref} />
        {(["hi", "ta"] as const).map((v) => <button key={v} onClick={() => setView(v)}>{v}</button>)}
        <button onClick={() => setView(null)}>off</button>
      </>
    );
  }

  it("has a track for every view, loaded from the captions endpoint of that view", () => {
    render(<Switcher />);
    const tracks = [...screen.getByTestId("video").querySelectorAll("track")];
    expect(tracks.map((t) => t.getAttribute("data-view"))).toEqual(["orig", "en", "hi", "ta", "ml"]);
    expect(tracks.find((t) => t.getAttribute("data-view") === "ml")?.getAttribute("src")).toBe("/api/v1/videos/v1/captions.vtt?view=ml");
    expect(tracks.every((t) => t.getAttribute("kind") === "subtitles")).toBe(true);
  });

  it("switches language without reloading the video", async () => {
    render(<Switcher />);
    const video = screen.getByTestId("video") as HTMLVideoElement;
    const load = vi.spyOn(video, "load").mockImplementation(() => undefined);
    const src = video.getAttribute("src");
    // jsdom has no text tracks: give the element some, as a browser does, and watch their modes
    const modes: Record<string, string> = {};
    const list = [...video.querySelectorAll("track")].map((t) => ({ label: t.getAttribute("label")!, set mode(v: string) { modes[this.label] = v; }, get mode() { return modes[this.label]; } }));
    Object.defineProperty(video, "textTracks", { value: Object.assign(list, { length: list.length }), configurable: true });
    await userEvent.click(screen.getByRole("button", { name: "hi" }));
    expect(modes.hi).toBe("showing");
    expect(modes.ta).toBe("disabled");
    await userEvent.click(screen.getByRole("button", { name: "ta" }));
    expect(modes.hi).toBe("disabled");
    expect(modes.ta).toBe("showing");
    expect(screen.getByTestId("video")).toBe(video); // the same element: never re-mounted
    expect(video.getAttribute("src")).toBe(src);
    expect(load).not.toHaveBeenCalled();
    expect(video.querySelector('track[data-active="true"]')?.getAttribute("data-view")).toBe("ta");
    await userEvent.click(screen.getByRole("button", { name: "off" }));
    expect(Object.values(modes).every((m) => m === "disabled")).toBe(true);
  });
});

describe("the seekbar", () => {
  const frames: FrameSummary[] = [
    { frame_id: "kf_00001", span_start: 0, span_end: 25, start_hms: "00:00:00", end_hms: "00:00:25", visual_kind: "slide", thumb_url: "/t/1", image_url: "/i/1", has_ocr: true },
    { frame_id: "kf_00002", span_start: 25, span_end: 60, start_hms: "00:00:25", end_hms: "00:01:00", visual_kind: "code", thumb_url: "/t/2", image_url: "/i/2", has_ocr: true },
  ];
  const player = { store: createTimeStore(30), state: createStore({ duration: 75, playing: false, volume: 1, muted: false, rate: 1 }) };

  it("draws a band per frame span, coloured by kind, and a marker per chapter", () => {
    const chapters = [0, 25, 60].map((start, i) => ({ chapter_id: `ch_00${i + 1}`, start, end: start + 25, start_hms: "00:00:00", title: `Ch ${i}`, summary: "s", frame_ids: [] }));
    render(<Seekbar player={player} chapters={chapters} frames={frames} onSeek={vi.fn()} />);
    const bands = [...document.querySelectorAll<HTMLElement>("[data-frame]")];
    expect(bands.map((b) => [b.dataset.frame, b.dataset.kind, Number(b.dataset.start), Number(b.dataset.end)])).toEqual([
      ["kf_00001", "slide", 0, 25], ["kf_00002", "code", 25, 60],
    ]);
    expect(parseFloat(bands[1].style.left)).toBeCloseTo((25 / 75) * 100, 2);
    expect(parseFloat(bands[1].style.width)).toBeCloseTo((35 / 75) * 100, 2);
    expect(bands.every((b) => b.className.includes("bg-control"))).toBe(true); // one colour, decoration (5.6.11)
    expect(screen.getAllByTestId("chapter-marker")).toHaveLength(3);
  });

  it("is a slider with the time as its value", () => {
    render(<Seekbar player={player} chapters={[]} frames={[]} onSeek={vi.fn()} />);
    const slider = screen.getByRole("slider", { name: "Seek" });
    expect(slider).toHaveAttribute("aria-valuenow", "30");
    expect(slider).toHaveAttribute("aria-valuetext", "00:30 of 01:15");
  });
});

describe("captions that are still being translated (control table: Player · captions)", () => {
  it("says the captions are being prepared instead of showing nothing", () => {
    const ref = { current: null };
    render(<VideoStage videoId="v1" title="Lecture" captions="hi" captionsPending videoRef={ref} />);
    expect(screen.getByRole("status")).toHaveTextContent("Preparing captions in हिन्दी");
  });

  it("loads the track again once the translation is ready, so the captions appear without a reload", () => {
    const ref = { current: null };
    const { rerender } = render(<VideoStage videoId="v1" title="Lecture" captions="hi" captionsPending captionsVersion={1} videoRef={ref} />);
    const before = screen.getByTestId("video").querySelector('track[data-view="hi"]');
    rerender(<VideoStage videoId="v1" title="Lecture" captions="hi" captionsVersion={2} videoRef={ref} />);
    const after = screen.getByTestId("video").querySelector('track[data-view="hi"]');
    expect(after).not.toBe(before);
    expect(screen.queryByRole("status")).toBeNull();
  });
});

describe("answers that read like a tutor (ADR-0018, ADR-0020)", () => {
  it("shows steps as a numbered list and items as a bulleted list", () => {
    const c = citation("E1", 5);
    render(<AnswerView answer={{ ...answer([
      { text: "Three steps.", text_en: null, citations: [c] },
      { text: "Find the slope.", text_en: null, citations: [c], form: "step" },
      { text: "Step against it.", text_en: null, citations: [c], form: "step" },
      { text: "A note.", text_en: null, citations: [c], form: "item" },
    ]), language: "en", script: "Latn", translated: false }} handlers={{ onCitation: vi.fn() }} />);
    const steps = screen.getByTestId("answer-final").querySelector('ol[data-form="step"]');
    expect(steps?.querySelectorAll("li")).toHaveLength(2);
    expect(screen.getByTestId("answer-final").querySelector('ul[data-form="item"] li')).toHaveTextContent("A note.");
  });

  it("says how many moments the answer rests on, and opens them", async () => {
    render(<AnswerView answer={{ ...answer([
      { text: "One.", text_en: null, citations: [citation("E1", 5), citation("E2", 40)] },
      { text: "Two.", text_en: null, citations: [citation("E1", 5)] },
    ]), language: "en", script: "Latn", translated: false, low_confidence: true }} handlers={{ onCitation: vi.fn() }} />);
    const toggle = screen.getByRole("button", { name: "Based on 2 moments" });
    expect(screen.getByTestId("evidence")).toHaveTextContent("the match is loose");
    await userEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "true");
  });

  it("offers follow-ups, Quiz me on this and Add to my notes", async () => {
    const onFollowUp = vi.fn();
    const onAddToNotes = vi.fn();
    const onQuizMe = vi.fn();
    render(<AnswerView answer={{ ...answer([{ text: "One.", text_en: null, citations: [citation("E1", 5)] }]), language: "en", script: "Latn", translated: false }}
      handlers={{ onCitation: vi.fn() }} actions={{ onFollowUp, onAddToNotes, onQuizMe }} />);
    await userEvent.click(screen.getByRole("button", { name: "Explain more simply" }));
    expect(onFollowUp.mock.calls[0][0]).toBe("simpler");
    await userEvent.click(screen.getByRole("button", { name: "Quiz me on this" }));
    expect(onQuizMe).toHaveBeenCalled();
    await userEvent.click(screen.getByRole("button", { name: "Add to my notes" }));
    expect(onAddToNotes).toHaveBeenCalled();
  });
});
