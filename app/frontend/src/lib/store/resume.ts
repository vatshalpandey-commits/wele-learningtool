/**
 * Where a learner stopped in each lecture (ADR-0016). This browser keeps a copy through `prefs`; the position is also
 * saved with the library (ADR-0025, `notesSync.pushResume`). Positions only, never content.
 */
import { readPref, removePref, writePref } from "../prefs";
import { notesKey } from "./notes";
import { forgetProgress } from "./progress";

export interface Resume {
  /** Seconds into the video. */
  t: number;
  /** The video's duration when it was saved (for the progress bar). */
  d: number;
  /** When it was saved (ms since the epoch), for "most recent first". */
  at: number;
}

const RESUME = "resume";
const MAX_RESUMES = 200;
/** Positions this close to the start or the end are not worth resuming: the video starts from the beginning. */
export const RESUME_MIN_S = 10;
export const RESUME_END_MARGIN_S = 15;

export function readResumes(): Record<string, Resume> {
  const value = readPref<Record<string, Resume>>(RESUME, {});
  return value && typeof value === "object" ? value : {};
}

export function readResume(videoId: string): Resume | null {
  return readResumes()[videoId] ?? null;
}

/** The position to continue from, or null when the video should simply start (never watched, barely started, or finished). */
export function resumePoint(resume: Resume | null): number | null {
  if (!resume || !(resume.d > 0)) return null;
  return resume.t >= RESUME_MIN_S && resume.t <= resume.d - RESUME_END_MARGIN_S ? resume.t : null;
}

export function saveResume(videoId: string, t: number, d: number, now = Date.now()): void {
  if (!videoId || !(d > 0) || !Number.isFinite(t)) return;
  const all = readResumes();
  all[videoId] = { t: Math.max(0, Math.round(t)), d: Math.round(d), at: now };
  const ids = Object.keys(all);
  if (ids.length > MAX_RESUMES) {
    for (const id of ids.sort((a, b) => all[a].at - all[b].at).slice(0, ids.length - MAX_RESUMES)) delete all[id];
  }
  writePref(RESUME, all);
  void import("./notesSync").then((sync) => sync.pushResume(videoId, t)).catch(() => undefined); // ADR-0025, every 30 s at most
}

export function forgetVideo(videoId: string): void {
  const all = readResumes();
  delete all[videoId];
  writePref(RESUME, all);
  removePref(notesKey(videoId));
  forgetProgress(videoId); // F2: the chapters watched go with the lecture
}


