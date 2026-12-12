import { describe, expect, it } from "vitest";
import type { JobType } from "@/contracts/_generated";
import { JOB_WORDS } from "./words";

// Every kind of work in the contract (the type checker fails this table when JobType gains or loses one).
const EVERY_JOB_TYPE: Record<JobType, true> = {
  youtube_fetch: true, ingest: true, rerun_stage: true, reindex: true, translate_transcript: true, bundle_export: true,
  bundle_import: true, storage_reclaim: true, model_setup: true, backup: true,
};

describe("the words for kinds of work (ADR-0030)", () => {
  it("names every job type of the contract in plain words, never by its raw type", () => {
    for (const type of Object.keys(EVERY_JOB_TYPE)) expect(JOB_WORDS[type], type).toBeTruthy();
    expect(JOB_WORDS.storage_reclaim).toBe("Freeing up space");
  });
});
