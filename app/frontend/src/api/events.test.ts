import { QueryClient } from "@tanstack/react-query";
import { describe, expect, it, vi } from "vitest";
import type { QaTurn, SseEvent, VideoPage, VideoSummary } from "@/contracts/_generated";
import { EVENT_TYPES, EventHub, eventsUrl, type ChannelLike, type EventSourceLike, type LocksLike } from "./events";
import { keys } from "./keys";
import { applyEvent, type Draft } from "./sseCache";

class FakeSource implements EventSourceLike {
  static all: FakeSource[] = [];
  listeners = new Map<string, ((e: MessageEvent<string>) => void)[]>();
  closed = false;
  onerror: ((e: Event) => void) | null = null;
  onopen: ((e: Event) => void) | null = null;
  constructor(readonly url: string) { FakeSource.all.push(this); }
  addEventListener(type: string, listener: (e: MessageEvent<string>) => void) { this.listeners.set(type, [...(this.listeners.get(type) ?? []), listener]); }
  close() { this.closed = true; }
  emit(event: SseEvent) { for (const l of this.listeners.get(event.type) ?? []) l({ data: JSON.stringify(event) } as MessageEvent<string>); }
}

const event = (id: number, type: SseEvent["type"], data: Record<string, unknown>, extra: Partial<SseEvent> = {}): SseEvent => ({
  id, type, created_at: "2026-11-07T10:00:00.000Z", video_id: null, job_id: null, intake_id: null, turn_id: null, data, ...extra,
});

const VIDEO = "11111111-1111-4111-8111-111111111111";
const JOB = "22222222-2222-4222-8222-222222222222";
const TURN = "33333333-3333-4333-8333-333333333333";

function summary(patch: Partial<VideoSummary> = {}): VideoSummary {
  return {
    video_id: VIDEO, title: "Lecture 4", status: "analyzing_frames", progress: 0.4, duration_s: 100, primary_language: "ta", languages: ["ta"],
    source_type: "upload", poster_url: null, created_at: "2026-11-07T09:00:00.000Z", ready_at: null, chapters_ready: false, needs_input: null,
    active_job: { job_id: JOB, job_type: "ingest", status: "running", current_stage: "ocr", progress: 0.4, eta_s: 300, waiting_for_gpu: false },
    last_error: null, ...patch,
  };
}

function seeded() {
  const qc = new QueryClient();
  qc.setQueryData(keys.videoList({}), { pages: [{ items: [summary()], next_cursor: null } as VideoPage], pageParams: [undefined] });
  return qc;
}
const first = (qc: QueryClient): VideoSummary =>
  (qc.getQueryData(keys.videoList({})) as { pages: VideoPage[] }).pages[0].items[0];

describe("the event hub", () => {
  it("opens one stream with the page's filters and resumes from the last id", () => {
    FakeSource.all = [];
    const hub = new EventHub((url) => new FakeSource(url));
    hub.connect({ video_id: VIDEO });
    expect(FakeSource.all).toHaveLength(1);
    expect(FakeSource.all[0].url).toBe(`/api/v1/events?video_id=${VIDEO}`);
    expect(eventsUrl({}, 0)).toBe("/api/v1/events");
    expect(eventsUrl({ turn_id: TURN }, 7)).toBe(`/api/v1/events?turn_id=${TURN}&last_event_id=7`);
    const seen: number[] = [];
    hub.subscribe((e) => seen.push(e.id));
    FakeSource.all[0].emit(event(5, "stage_progress", {}));
    hub.connect({}); // a page change re-opens the stream from the last id it saw
    expect(FakeSource.all[0].closed).toBe(true);
    expect(FakeSource.all[1].url).toBe("/api/v1/events?last_event_id=5");
    expect(seen).toEqual([5]);
  });

  it("listens for every event type of the contract", () => {
    FakeSource.all = [];
    new EventHub((url) => new FakeSource(url)).connect();
    expect([...FakeSource.all[0].listeners.keys()].sort()).toEqual([...EVENT_TYPES].sort());
  });

  it("ignores ids it has already seen and malformed data", () => {
    FakeSource.all = [];
    const hub = new EventHub((url) => new FakeSource(url));
    hub.connect();
    const got = vi.fn();
    hub.subscribe(got);
    const e = event(1, "error", {});
    FakeSource.all[0].emit(e);
    FakeSource.all[0].emit(e);
    FakeSource.all[0].listeners.get("error")![0]({ data: "not json" } as MessageEvent<string>);
    expect(got).toHaveBeenCalledTimes(1);
  });

  it("tells the page to refetch once after a reconnect", () => {
    FakeSource.all = [];
    const hub = new EventHub((url) => new FakeSource(url));
    const onReconnect = vi.fn();
    hub.onReconnect(onReconnect);
    hub.connect();
    const source = FakeSource.all[0];
    source.onopen?.(new Event("open"));
    expect(onReconnect).not.toHaveBeenCalled(); // the first connection is not a reconnect
    source.onerror?.(new Event("error"));
    source.onopen?.(new Event("open"));
    source.onopen?.(new Event("open"));
    expect(onReconnect).toHaveBeenCalledTimes(1);
  });

});

describe("SSE events update the query cache", () => {
  it("stage_progress moves the card's stage and time left", () => {
    const qc = seeded();
    applyEvent(qc, event(1, "stage_progress", { stage: "visual_description", items_done: 3, items_total: 10, eta_s: 120 }, { video_id: VIDEO, job_id: JOB }));
    expect(first(qc).active_job).toMatchObject({ current_stage: "visual_description", eta_s: 120 });
    expect(qc.getQueryData(["jobs", "stage", JOB, "visual_description"])).toEqual({ items_done: 3, items_total: 10 });
  });

  it("a video's status_changed updates status and progress in place", () => {
    const qc = seeded();
    applyEvent(qc, event(2, "status_changed", { scope: "video", old: "analyzing_frames", new: "indexing", progress: 0.85 }, { video_id: VIDEO }));
    expect(first(qc)).toMatchObject({ status: "indexing", progress: 0.85 });
  });

  it("a video becoming ready refetches the lists", () => {
    const qc = seeded();
    const spy = vi.spyOn(qc, "invalidateQueries");
    applyEvent(qc, event(3, "status_changed", { scope: "video", old: "indexing", new: "ready", progress: 1 }, { video_id: VIDEO }));
    expect(first(qc).status).toBe("ready");
    expect(spy).toHaveBeenCalledWith({ queryKey: keys.videos });
  });

  it("a finished translation job refetches that video's transcripts", () => {
    const qc = seeded();
    const spy = vi.spyOn(qc, "invalidateQueries");
    applyEvent(qc, event(4, "status_changed", { scope: "job", old: "running", new: "succeeded", job_type: "translate_transcript" }, { video_id: VIDEO, job_id: JOB }));
    expect(spy).toHaveBeenCalledWith({ queryKey: ["transcript", VIDEO] });
  });

  it("lease_waiting is kept per job so the tracker can say the GPU is busy", () => {
    const qc = seeded();
    applyEvent(qc, event(5, "lease_waiting", { purpose: "asr", holder_title: "Lab 2" }, { job_id: JOB }));
    expect(qc.getQueryData(keys.lease(JOB))).toEqual({ purpose: "asr", holderTitle: "Lab 2", waiting: true });
    applyEvent(qc, event(6, "lease_acquired", { purpose: "asr", waited_ms: 900 }, { job_id: JOB }));
    expect(qc.getQueryData(keys.lease(JOB))).toMatchObject({ waiting: false });
  });
});

describe("streaming answers (I19)", () => {
  const sentence = (text: string, key: string) => ({
    text, text_en: null,
    citations: [{ key, kind: "record" as const, video_id: VIDEO, video_title: null, record_id: null, chapter_id: null, content_type: "audio_transcript" as const,
      start: 22, end: 25, start_hms: "00:00:22", end_hms: "00:00:25", frame_id: null, thumb_url: null, segment_refs: ["s_00005"] }],
  });

  it("collects sentences as they arrive and the final answer replaces the draft", () => {
    const qc = new QueryClient();
    const turn = { turn_id: TURN, status: "queued", answer: null } as unknown as QaTurn;
    qc.setQueryData(keys.turn(TURN), turn);
    applyEvent(qc, event(1, "qa_progress", { status: "answering", detail: "" }, { turn_id: TURN }));
    applyEvent(qc, event(2, "qa_partial", { index: 1, sentence: sentence("Second.", "E2") }, { turn_id: TURN }));
    applyEvent(qc, event(3, "qa_partial", { index: 0, sentence: sentence("First draft.", "E1") }, { turn_id: TURN }));
    const draft = qc.getQueryData<Draft>(keys.draft(TURN))!;
    expect(draft.status).toBe("answering");
    expect(draft.sentences.map((s) => s?.text)).toEqual(["First draft.", "Second."]); // by index, whatever the arrival order
    expect((qc.getQueryData<QaTurn>(keys.turn(TURN)))?.status).toBe("answering");

    const final = { ...turn, status: "completed", answer: { sentences: [sentence("The final, regenerated answer.", "E3")] } } as unknown as QaTurn;
    applyEvent(qc, event(4, "qa_completed", { turn: final }, { turn_id: TURN }));
    expect(qc.getQueryData(keys.draft(TURN))).toBeUndefined(); // no draft is left behind
    const done = qc.getQueryData<QaTurn>(keys.turn(TURN))!;
    expect(done.status).toBe("completed");
    expect(done.answer?.sentences.map((s) => s.text)).toEqual(["The final, regenerated answer."]);
  });

  it("a failed answer drops its draft and refetches the turn for its error", () => {
    const qc = new QueryClient();
    applyEvent(qc, event(1, "qa_partial", { index: 0, sentence: sentence("Draft.", "E1") }, { turn_id: TURN }));
    const spy = vi.spyOn(qc, "invalidateQueries");
    applyEvent(qc, event(2, "qa_failed", { code: "E_LEASE_TIMEOUT", message: "busy" }, { turn_id: TURN }));
    expect(qc.getQueryData(keys.draft(TURN))).toBeUndefined();
    expect(spy).toHaveBeenCalledWith({ queryKey: keys.turn(TURN) });
  });
});

// One EventSource per browser (ADR-0024, ARCH-02) ------------------------------------------------------------------

class FakeBus {
  members = new Set<FakeChannel>();
}
class FakeChannel implements ChannelLike {
  onmessage: ((event: MessageEvent) => void) | null = null;
  constructor(private readonly bus: FakeBus) { bus.members.add(this); }
  postMessage(message: unknown) {
    for (const other of this.bus.members) if (other !== this) other.onmessage?.({ data: structuredClone(message) } as MessageEvent);
  }
  close() { this.bus.members.delete(this); }
}
class FakeLocks implements LocksLike {
  private queue: (() => Promise<void>)[] = [];
  private held = false;
  request(_name: string, callback: () => Promise<void>) {
    this.queue.push(callback);
    this.next();
    return Promise.resolve();
  }
  private next() {
    if (this.held) return;
    const callback = this.queue.shift();
    if (!callback) return;
    this.held = true;
    void callback().then(() => { this.held = false; this.next(); });
  }
}

describe("one stream per browser", () => {
  it("the leader tab holds the only stream and passes events to the other tabs; another tab takes over when it closes", async () => {
    FakeSource.all = [];
    const bus = new FakeBus();
    const env = { locks: new FakeLocks(), channel: () => new FakeChannel(bus) };
    const tabA = new EventHub((url) => new FakeSource(url), env);
    const tabB = new EventHub((url) => new FakeSource(url), env);
    const seenA: number[] = [];
    const seenB: number[] = [];
    tabA.subscribe((e) => seenA.push(e.id));
    tabB.subscribe((e) => seenB.push(e.id));
    tabA.connect({});
    tabB.connect({});
    await Promise.resolve();
    expect(FakeSource.all).toHaveLength(1);
    expect(tabA.leader).toBe(true);
    expect(tabB.leader).toBe(false);
    FakeSource.all[0].emit(event(8, "stage_progress", {}));
    FakeSource.all[0].emit(event(8, "stage_progress", {})); // a replayed duplicate goes nowhere
    expect(seenA).toEqual([8]);
    expect(seenB).toEqual([8]);
    tabA.close();
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(FakeSource.all[0].closed).toBe(true);
    expect(tabB.leader).toBe(true);
    expect(FakeSource.all).toHaveLength(2);
    expect(FakeSource.all[1].url).toBe("/api/v1/events?last_event_id=8"); // resumes where the old leader left off
  });

  it("falls back to one stream per tab without Web Locks or BroadcastChannel, and for filtered streams", async () => {
    FakeSource.all = [];
    const tab = new EventHub((url) => new FakeSource(url), { locks: null, channel: null });
    tab.connect({});
    expect(FakeSource.all).toHaveLength(1);
    const shared = new EventHub((url) => new FakeSource(url), { locks: new FakeLocks(), channel: () => new FakeChannel(new FakeBus()) });
    shared.connect({ turn_id: TURN });
    expect(FakeSource.all).toHaveLength(2);
    expect(shared.leader).toBe(false);
  });
});
