import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { notesKey, readNotes } from "./notes";
import { pushResume, syncNotes } from "./notesSync";

const VIDEO = "11111111-1111-4111-8111-111111111111";
const GONE = "22222222-2222-4222-8222-222222222222";

type Call = { method: string; url: string; body: unknown; keepalive?: boolean };

function server(notes: Record<string, unknown>[] = [], missing: string[] = []) {
  const calls: Call[] = [];
  const stored = [...notes];
  vi.stubGlobal("fetch", vi.fn(async (url: string, init: RequestInit = {}) => {
    const method = init.method ?? "GET";
    const body = init.body ? JSON.parse(String(init.body)) : undefined;
    calls.push({ method, url, body, keepalive: init.keepalive });
    const json = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
    if (missing.some((id) => url.includes(id))) return json({ error: { code: "E_NOT_FOUND", message: "No video" } }, 404);
    if (method === "POST" && url.includes("/notes")) {
      const videoId = url.split("/videos/")[1].split("/")[0];
      const note = { ...body, video_id: videoId, quote: body.quote ?? null, thumb: body.thumb ?? null, created_at: "2026-11-13T10:00:00.000Z", updated_at: "2026-11-13T10:00:00.000Z" };
      if (!stored.some((n) => n.note_id === body.note_id)) stored.push(note);
      return json(note, 201);
    }
    if (method === "GET" && url.endsWith("/api/v1/notes")) return json({ items: stored });
    if (method === "GET" && url.includes("/api/v1/videos")) return json({ items: [], next_cursor: null });
    if (method === "DELETE") return new Response(null, { status: 204 });
    return new Response(null, { status: 204 });
  }));
  return { calls, stored };
}

beforeEach(() => window.localStorage.clear());
afterEach(() => vi.unstubAllGlobals());

describe("notes saved with the library (ADR-0025)", () => {
  it("uploads this browser's notes once, says so once, then keeps the server's copy", async () => {
    window.localStorage.setItem(`wele.${notesKey(VIDEO)}`, JSON.stringify([{ id: "abc-1", t: 12, text: "old note", at: 1 }]));
    const { calls } = server();
    const moved = vi.fn();
    expect(await syncNotes(moved)).toBe(1);
    expect(moved).toHaveBeenCalledWith(1);
    expect(calls.find((c) => c.method === "POST")?.body).toMatchObject({ note_id: "abc-1", t_seconds: 12, text: "old note" });
    expect(readNotes(VIDEO)).toMatchObject([{ id: "abc-1", text: "old note", synced: true }]);
    expect(await syncNotes(moved)).toBe(0); // nothing left to send, and no second toast
    expect(moved).toHaveBeenCalledTimes(1);
  });

  it("drops a note whose lecture is gone, and retries a deletion until the server has it", async () => {
    window.localStorage.setItem(`wele.${notesKey(GONE)}`, JSON.stringify([{ id: "x-1", t: 1, text: "orphan", at: 1 }]));
    window.localStorage.setItem("wele.notes.deleted", JSON.stringify([{ videoId: VIDEO, id: "del-1" }]));
    const { calls } = server([], [GONE]);
    await syncNotes();
    expect(readNotes(GONE)).toEqual([]);
    expect(calls.some((c) => c.method === "DELETE" && c.url.endsWith(`/videos/${VIDEO}/notes/del-1`))).toBe(true);
    expect(JSON.parse(window.localStorage.getItem("wele.notes.deleted") ?? "[]")).toEqual([]);
  });

  it("sends the resume position at most every 30 s, and at once when the page closes", () => {
    const { calls } = server();
    pushResume(VIDEO, 100, false, 1_000_000);
    pushResume(VIDEO, 105, false, 1_010_000);
    pushResume(VIDEO, 110, true, 1_015_000);
    const puts = calls.filter((c) => c.method === "PUT");
    expect(puts.map((c) => (c.body as { resume_s: number }).resume_s)).toEqual([100, 110]);
    expect(puts[1].keepalive).toBe(true);
  });
});
