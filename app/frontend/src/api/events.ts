/**
 * The SSE hub (SSE_EVENTS "Client guidance"): one EventSource for the whole app, opened unfiltered by the shell when it
 * mounts (H4), so every screen gets every event, library answers included. The browser resends `Last-Event-ID` after a
 * drop, so no event is lost; on a reconnect the visible lists are refetched once.
 */
import type { SseEvent, SseEventType } from "@/contracts/_generated";

export interface EventFilters {
  video_id?: string;
  job_id?: string;
  intake_id?: string;
  turn_id?: string;
}

export type EventSourceLike = {
  addEventListener(type: string, listener: (event: MessageEvent<string>) => void): void;
  close(): void;
  onerror: ((event: Event) => void) | null;
  onopen: ((event: Event) => void) | null;
};
export type EventSourceFactory = (url: string) => EventSourceLike;

export const EVENT_TYPES: SseEventType[] = [
  "status_changed", "stage_started", "stage_progress", "stage_finished", "retry_scheduled", "lease_waiting", "lease_acquired",
  "duplicate_detected", "near_duplicate_detected", "awaiting_input", "input_received", "error", "qa_progress", "qa_completed",
  "qa_failed", "qa_partial", "storage_warning",
];

export function eventsUrl(filters: EventFilters, lastEventId: number): string {
  const params = new URLSearchParams();
  for (const key of ["video_id", "job_id", "intake_id", "turn_id"] as const) {
    const value = filters[key];
    if (value) params.set(key, value);
  }
  if (lastEventId > 0) params.set("last_event_id", String(lastEventId));
  const query = params.toString();
  return `/api/v1/events${query ? `?${query}` : ""}`;
}

/** What the hub needs from `BroadcastChannel` and the Web Locks API, so the tests can pass fakes (ADR-0024, ARCH-02). */
export type ChannelLike = {
  postMessage(message: unknown): void;
  onmessage: ((event: MessageEvent) => void) | null;
  close(): void;
};
export type LocksLike = { request(name: string, callback: () => Promise<void>): Promise<unknown> };
export interface SharingEnv {
  locks: LocksLike | null;
  channel: ((name: string) => ChannelLike) | null;
}

function browserEnv(): SharingEnv {
  const locks = typeof navigator !== "undefined" && "locks" in navigator ? (navigator.locks as unknown as LocksLike) : null;
  const channel = typeof BroadcastChannel !== "undefined" ? (name: string) => new BroadcastChannel(name) as unknown as ChannelLike : null;
  return { locks, channel };
}

const CHANNEL = "wele-events";
const LEADER_LOCK = "wele-events-leader";

type Shared = { kind: "event"; event: SseEvent } | { kind: "reconnect" };

/**
 * One EventSource per browser (ADR-0024, audit ARCH-02). Browsers allow six connections per site, so one stream per
 * tab stalled the app at three or four tabs. The tab holding the Web Lock `wele-events-leader` opens the only stream
 * and passes every event to the other tabs over a BroadcastChannel; each tab keeps its own handlers and de-duplication.
 * When the leader closes, the lock goes to a waiting tab, which opens the stream from the last id it saw. Where either
 * API is missing, or the stream is filtered, each tab opens its own stream as before.
 */
export class EventHub {
  private source: EventSourceLike | null = null;
  private lastId = 0;
  private seen = new Set<number>();
  private failed = false;
  private handlers = new Set<(event: SseEvent) => void>();
  private reconnectHandlers = new Set<() => void>();
  private channel: ChannelLike | null = null;
  private releaseLock: (() => void) | null = null;
  private session = 0;
  leader = false;
  filters: EventFilters = {};

  constructor(
    private readonly factory: EventSourceFactory = (url) => new EventSource(url) as unknown as EventSourceLike,
    private readonly env: SharingEnv = browserEnv(),
  ) {}

  /** Handlers get every event once; ids already seen are ignored. */
  subscribe(handler: (event: SseEvent) => void): () => void {
    this.handlers.add(handler);
    return () => this.handlers.delete(handler);
  }

  onReconnect(handler: () => void): () => void {
    this.reconnectHandlers.add(handler);
    return () => this.reconnectHandlers.delete(handler);
  }

  /** Open (or re-open) the stream with these filters. The app opens it once, with none (H4). */
  connect(filters: EventFilters = {}): void {
    this.close();
    this.filters = filters;
    const filtered = Object.values(filters).some(Boolean);
    const { locks, channel } = this.env;
    if (filtered || !locks || !channel) {
      this.source = this.open(filters, true);
      return;
    }
    const session = this.session;
    this.channel = channel(CHANNEL);
    this.channel.onmessage = (message: MessageEvent) => {
      const shared = message.data as Shared | null;
      if (shared?.kind === "event") this.deliver(shared.event);
      else if (shared?.kind === "reconnect") this.fireReconnect();
    };
    void locks.request(LEADER_LOCK, () => new Promise<void>((release) => {
      if (session !== this.session) {
        release(); // closed while waiting for the lock
        return;
      }
      this.leader = true;
      this.releaseLock = release;
      this.source = this.open(filters, true); // resumes after the last event this tab saw, from the old leader or itself
    }));
  }

  private fireReconnect(): void {
    for (const handler of this.reconnectHandlers) handler();
  }

  private open(filters: EventFilters, main: boolean): EventSourceLike {
    const source = this.factory(eventsUrl(filters, main ? this.lastId : 0));
    const listener = (message: MessageEvent<string>) => this.receive(message);
    for (const type of EVENT_TYPES) source.addEventListener(type, listener);
    source.onopen = () => {
      if (main && this.failed) {
        this.failed = false;
        this.fireReconnect();
        if (this.leader) this.channel?.postMessage({ kind: "reconnect" } satisfies Shared);
      }
    };
    source.onerror = () => {
      if (main) this.failed = true; // EventSource retries by itself (retry: 3000) and resends Last-Event-ID
    };
    return source;
  }

  private receive(message: MessageEvent<string>): void {
    let event: SseEvent;
    try {
      event = JSON.parse(message.data) as SseEvent;
    } catch {
      return;
    }
    if (this.deliver(event) && this.leader) this.channel?.postMessage({ kind: "event", event } satisfies Shared);
  }

  /** Hand an event to this tab's handlers once. False when it was already seen. */
  private deliver(event: SseEvent): boolean {
    if (this.seen.has(event.id)) return false;
    this.seen.add(event.id);
    if (this.seen.size > 5000) this.seen = new Set([...this.seen].slice(-2500));
    this.lastId = Math.max(this.lastId, event.id);
    for (const handler of [...this.handlers]) handler(event);
    return true;
  }

  close(): void {
    this.session += 1;
    this.source?.close();
    this.source = null;
    this.channel?.close();
    this.channel = null;
    this.leader = false;
    this.releaseLock?.(); // the next waiting tab becomes the leader
    this.releaseLock = null;
  }
}

export const hub = new EventHub();
