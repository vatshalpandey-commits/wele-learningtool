import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Job } from "@/contracts/_generated";
import { fixedLater, KEEP, readHidden, useHiddenJobs } from "./hidden";

function job(id: string, status: Job["status"], created: string, video: string | null = "v1", type = "ingest"): Job {
  return { job_id: id, job_type: type, video_id: video, status, created_at: created } as unknown as Job;
}

afterEach(() => {
  window.localStorage.clear();
  vi.restoreAllMocks();
});

describe("ADR-0030: failures a later run fixed", () => {
  it("hides a failure or a stop once a later run of the same lecture finished", () => {
    const jobs = [
      job("old-fail", "failed", "2026-11-10T15:43:56.134Z"),
      job("old-stop", "cancelled", "2026-11-10T15:50:00.000Z"),
      job("later-ok", "succeeded", "2026-11-17T15:10:25.672Z", "v1", "rerun_stage"),
    ];
    expect([...fixedLater(jobs)].sort()).toEqual(["old-fail", "old-stop"]);
  });

  it("keeps a failure that nothing fixed, or that came after the last success", () => {
    const jobs = [
      job("ok", "succeeded", "2026-11-10T10:00:00.000Z"),
      job("fail-after", "failed", "2026-11-11T10:00:00.000Z"),
      job("other-lecture", "failed", "2026-11-09T10:00:00.000Z", "v2"),
      job("no-lecture", "failed", "2026-11-09T10:00:00.000Z", null, "backup"),
    ];
    expect([...fixedLater(jobs)]).toEqual([]);
  });

  it("does not count another kind of work as the fix", () => {
    const jobs = [job("fail", "failed", "2026-11-10T10:00:00.000Z", "v1", "translate_transcript"), job("ok", "succeeded", "2026-11-11T10:00:00.000Z")];
    expect([...fixedLater(jobs)]).toEqual([]);
  });
});

describe("ADR-0030: rows removed in this browser", () => {
  it("remembers removed rows, newest last, at most KEEP of them", () => {
    const { result } = renderHook(() => useHiddenJobs());
    act(() => result.current.remove(["a", "b"]));
    act(() => result.current.remove(["a"]));
    expect(readHidden()).toEqual(["b", "a"]);
    act(() => result.current.remove(Array.from({ length: KEEP + 10 }, (_, i) => `x${i}`)));
    expect(readHidden()).toHaveLength(KEEP);
    expect(result.current.removed.has(`x${KEEP + 9}`)).toBe(true);
  });

  it("ignores a stored value that is not a list of IDs", () => {
    window.localStorage.setItem("wele.hidden_jobs", JSON.stringify({ not: "a list" }));
    expect(readHidden()).toEqual([]);
  });

  it("still hides the row for now when storage is blocked", () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new Error("blocked"); });
    const { result } = renderHook(() => useHiddenJobs());
    act(() => result.current.remove(["a"]));
    expect(result.current.removed.has("a")).toBe(true);
  });
});
