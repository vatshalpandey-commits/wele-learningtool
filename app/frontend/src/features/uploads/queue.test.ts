import { beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError, type RequestOptions } from "@/api/client";
import { UploadQueue, CHUNK_BYTES, checkFile } from "./queue";

const MIB = 1024 * 1024;

function file(name: string, size: number): File {
  const f = new File([new Uint8Array(1)], name);
  Object.defineProperty(f, "size", { value: size });
  Object.defineProperty(f, "slice", { value: (start: number, end: number) => new Blob([new Uint8Array(end - start > 4 ? 4 : end - start)]) });
  return f;
}

interface Call { method: string; path: string; options: RequestOptions }

/** A fake server: records every call, answers intakes, and lets a test hold chunk uploads open. */
function fakeServer(options: { chunk?: number; hold?: boolean } = {}) {
  const calls: Call[] = [];
  const pending: (() => void)[] = [];
  let inFlight = 0;
  let maxInFlight = 0;
  const received = new Map<string, number>();
  const sizes = new Map<string, number>();
  let n = 0;
  const send = vi.fn(async (method: string, path: string, opts: RequestOptions = {}): Promise<{ status: number; headers: Headers; data: unknown }> => {
    calls.push({ method, path, options: opts });
    if (method === "POST" && path === "/intakes") {
      const id = `intake-${++n}`;
      received.set(id, 0);
      sizes.set(id, (opts.body as { size_bytes: number }).size_bytes);
      return { status: 201, headers: new Headers(), data: { intake_id: id, chunk_size_bytes: options.chunk ?? CHUNK_BYTES, bytes_received: 0 } };
    }
    if (method === "GET" && path.startsWith("/intakes/")) {
      const id = path.split("/")[2];
      return { status: 200, headers: new Headers(), data: { intake_id: id, chunk_size_bytes: options.chunk ?? CHUNK_BYTES, bytes_received: received.get(id) ?? 0 } };
    }
    if (method === "PUT") {
      const id = path.split("/")[2];
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      if (options.hold) await new Promise<void>((resolve) => pending.push(resolve));
      inFlight -= 1;
      const offset = Number(opts.query?.offset);
      if (offset !== (received.get(id) ?? 0)) throw new ApiError(409, { code: "E_OFFSET_MISMATCH", message: "offset", details: { expected_offset: received.get(id) } });
      const end = Math.min(offset + (options.chunk ?? CHUNK_BYTES), sizes.get(id) ?? offset);
      received.set(id, end);
      return { status: 200, headers: new Headers(), data: { bytes_received: end } };
    }
    if (method === "POST" && path.endsWith("/complete")) {
      return { status: 200, headers: new Headers(), data: { intake_id: path.split("/")[2], state: "registered", video_id: `video-${path.split("/")[2]}`, job_id: "j", duplicate_of: null } };
    }
    return { status: 204, headers: new Headers(), data: undefined };
  });
  return { send, calls, pending, received, maxInFlight: () => maxInFlight, release: () => { while (pending.length) pending.shift()!(); } };
}

async function settle(): Promise<void> {
  for (let i = 0; i < 30; i++) await Promise.resolve();
  await new Promise((r) => setTimeout(r, 0));
}

beforeEach(() => window.localStorage.clear());

describe("file checks", () => {
  it("accepts videos and bundles and rejects the rest with a reason", () => {
    expect(checkFile({ name: "Lecture 4.MKV", size: 5 })).toBeNull();
    expect(checkFile({ name: "pack.welepack", size: 5 })).toBeNull();
    expect(checkFile({ name: "notes.pdf", size: 5 })).toMatch(/not supported/);
    expect(checkFile({ name: "empty.mp4", size: 0 })).toMatch(/empty/);
    expect(checkFile({ name: "big.mp4", size: 10 }, 5)).toMatch(/free disk space/);
  });
});

describe("chunking", () => {
  it("sends every chunk in order with its offset, then completes", async () => {
    const server = fakeServer();
    const queue = new UploadQueue(server.send as never);
    queue.add([file("a.mp4", 40 * MIB)]);
    await settle();
    const puts = server.calls.filter((c) => c.method === "PUT");
    expect(puts.map((c) => c.options.query?.offset)).toEqual([0, 16 * MIB, 32 * MIB]);
    expect(puts.every((c) => (c.options.headers ?? {})["Content-Type"] === "application/octet-stream")).toBe(true);
    expect(server.calls.at(-1)?.path).toMatch(/\/complete$/);
    expect(queue.items[0]).toMatchObject({ state: "done", bytesSent: 40 * MIB, videoId: "video-intake-1" });
  });
});

describe("parallel uploads", () => {
  it("runs at most 3 uploads at a time and starts the next as one finishes", async () => {
    const server = fakeServer({ hold: true });
    const queue = new UploadQueue(server.send as never);
    queue.add(["a", "b", "c", "d", "e"].map((n) => file(`${n}.mp4`, 10)));
    await settle();
    expect(queue.items.filter((i) => i.state === "uploading")).toHaveLength(3);
    expect(queue.items.filter((i) => i.state === "waiting")).toHaveLength(2);
    expect(server.maxInFlight()).toBe(3);
    server.release();
    await settle();
    server.release();
    await settle();
    expect(queue.items.every((i) => i.state === "done")).toBe(true);
    expect(server.maxInFlight()).toBeLessThanOrEqual(3);
  });
});

describe("resume", () => {
  it("remembers the intake of an unfinished upload and continues from bytes_received", async () => {
    const server = fakeServer({ chunk: 4 });
    const queue = new UploadQueue(server.send as never);
    const [item] = queue.add([file("big.mp4", 12)]);
    await settle();
    expect(item.state).not.toBe("failed");
    // a second session: the server has 8 of 12 bytes and the browser kept only the intake ID
    const crash = fakeServer({ chunk: 4 });
    crash.received.set("intake-9", 8);
    window.localStorage.setItem("wele.unfinished_uploads", JSON.stringify([{ intakeId: "intake-9", filename: "big.mp4", size: 12 }]));
    const again = new UploadQueue(crash.send as never);
    again.resume("intake-9", file("big.mp4", 12));
    await settle();
    const puts = crash.calls.filter((c) => c.method === "PUT");
    expect(puts.map((c) => c.options.query?.offset)).toEqual([8]); // only the missing chunk
    expect(crash.calls[0]).toMatchObject({ method: "GET", path: "/intakes/intake-9" });
    expect(crash.calls.some((c) => c.method === "POST" && c.path === "/intakes")).toBe(false); // no new intake
    expect(JSON.parse(window.localStorage.getItem("wele.unfinished_uploads") ?? "[]")).toEqual([]); // forgotten once registered
  });

  it("keeps the intake ID in localStorage while the upload is unfinished", async () => {
    const server = fakeServer({ hold: true });
    const queue = new UploadQueue(server.send as never);
    queue.add([file("a.mp4", 10)]);
    await settle();
    expect(JSON.parse(window.localStorage.getItem("wele.unfinished_uploads") ?? "[]")).toEqual([{ intakeId: "intake-1", filename: "a.mp4", size: 10 }]);
    expect(window.localStorage.getItem("wele.unfinished_uploads")).not.toMatch(/\.mp4.*data/); // IDs and names only: no content
  });

  it("goes on from where the server is when a chunk's answer was lost (E_OFFSET_MISMATCH)", async () => {
    const server = fakeServer({ chunk: 4 });
    const queue = new UploadQueue(server.send as never);
    server.received.set("intake-1", 0);
    // the server already took the first chunk; the client does not know
    const original = server.send.getMockImplementation()!;
    let first = true;
    server.send.mockImplementation(async (method: string, path: string, opts?: RequestOptions) => {
      const result = await original(method, path, opts);
      if (method === "POST" && path === "/intakes" && first) { first = false; server.received.set("intake-1", 4); }
      return result;
    });
    queue.add([file("x.mp4", 12)]);
    await settle();
    const offsets = server.calls.filter((c) => c.method === "PUT").map((c) => c.options.query?.offset);
    expect(offsets).toEqual([0, 4, 8]);
    expect(queue.items[0].state).toBe("done");
  });
});

describe("pause, cancel and duplicates", () => {
  it("pauses an upload and continues it", async () => {
    const server = fakeServer({ hold: true, chunk: 4 });
    const queue = new UploadQueue(server.send as never);
    const [item] = queue.add([file("p.mp4", 12)]);
    await settle();
    queue.pause(item.id);
    expect(queue.items[0].state).toBe("paused");
    server.release();
    await settle();
    expect(queue.items[0].state).toBe("paused");
    queue.continue(item.id);
    await settle();
    server.release();
    await settle();
    server.release();
    await settle();
    server.release();
    await settle();
    expect(queue.items[0].state).toBe("done");
  });

  it("cancelling deletes the intake and forgets it", async () => {
    const server = fakeServer({ hold: true });
    const queue = new UploadQueue(server.send as never);
    const [item] = queue.add([file("c.mp4", 10)]);
    await settle();
    await queue.cancel(item.id);
    expect(queue.items[0].state).toBe("cancelled");
    expect(server.calls.some((c) => c.method === "DELETE" && c.path === "/intakes/intake-1")).toBe(true);
    expect(JSON.parse(window.localStorage.getItem("wele.unfinished_uploads") ?? "[]")).toEqual([]);
  });

  it("shows a duplicate as already in the library, with its video", async () => {
    const server = fakeServer();
    const base = server.send.getMockImplementation()!;
    server.send.mockImplementation(async (method: string, path: string, opts?: RequestOptions) => {
      if (method === "POST" && path.endsWith("/complete")) {
        return { status: 200, headers: new Headers(), data: { intake_id: "intake-1", state: "duplicate", video_id: null, job_id: null, duplicate_of: { video_id: "v-old", title: "Lecture 3" } } };
      }
      return base(method, path, opts);
    });
    const queue = new UploadQueue(server.send as never);
    queue.add([file("dup.mp4", 10)]);
    await settle();
    expect(queue.items[0]).toMatchObject({ state: "duplicate", videoId: "v-old", duplicateOf: { video_id: "v-old", title: "Lecture 3" } });
  });

  it("rejects an unsupported file without sending anything", async () => {
    const server = fakeServer();
    const queue = new UploadQueue(server.send as never);
    queue.add([file("notes.txt", 10)]);
    await settle();
    expect(queue.items[0].state).toBe("rejected");
    expect(server.calls).toHaveLength(0);
  });
});
