/**
 * Rows the learner took off Activity, and failures a later run fixed (ADR-0030). Only this browser remembers them: the
 * job IDs are a UI preference (`wele.hidden_jobs`), like the theme. Nothing is deleted on the server.
 */
import { useCallback, useState } from "react";
import type { Job } from "@/contracts/_generated";
import { readPref, writePref } from "@/lib/prefs";

const KEY = "hidden_jobs";
/** The newest IDs kept; the API lists the newest 100 jobs, so older IDs no longer matter. */
export const KEEP = 500;

const FINISHED: Job["status"][] = ["succeeded", "failed", "cancelled"];

export function isFinished(job: Job): boolean {
  return FINISHED.includes(job.status);
}

/** Getting ready and getting ready again are one kind of work; every other kind stands alone. */
function kindOf(job: Job): string {
  return job.job_type === "rerun_stage" ? "ingest" : job.job_type;
}

/** Failed or stopped jobs that a later job of the same kind, for the same lecture, finished (ADR-0030). */
export function fixedLater(jobs: Job[]): Set<string> {
  const lastDone = new Map<string, string>(); // lecture + kind -> created_at of the newest job that succeeded
  for (const job of jobs) {
    if (job.status !== "succeeded" || !job.video_id) continue;
    const key = `${job.video_id}|${kindOf(job)}`;
    const seen = lastDone.get(key);
    if (!seen || job.created_at > seen) lastDone.set(key, job.created_at);
  }
  const fixed = new Set<string>();
  for (const job of jobs) {
    if ((job.status !== "failed" && job.status !== "cancelled") || !job.video_id) continue;
    const done = lastDone.get(`${job.video_id}|${kindOf(job)}`);
    if (done && done > job.created_at) fixed.add(job.job_id);
  }
  return fixed;
}

export function readHidden(): string[] {
  const stored = readPref<unknown>(KEY, []);
  return Array.isArray(stored) ? stored.filter((id): id is string => typeof id === "string") : [];
}

/** The IDs the learner removed, and a way to remove more. Blocked storage: they are hidden until the page reloads. */
export function useHiddenJobs(): { removed: Set<string>; remove: (ids: string[]) => void } {
  const [removed, setRemoved] = useState<string[]>(readHidden);
  const remove = useCallback((ids: string[]) => {
    setRemoved((current) => {
      const next = [...current.filter((id) => !ids.includes(id)), ...ids].slice(-KEEP);
      writePref(KEY, next);
      return next;
    });
  }, []);
  return { removed: new Set(removed), remove };
}
