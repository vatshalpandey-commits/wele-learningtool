/**
 * What a learner has watched of a lecture, per chapter (AUDIT_AND_UI_BLUEPRINT F2). Kept in this browser, through `prefs`,
 * under `wele.progress.<videoId>`: `{ v: 1, ranges: [[startS, endS], …], marked: [chapterStartS, …], at }`. `ranges` are
 * watched intervals in whole seconds of media time, sorted and merged, at most 200. `marked` holds the rounded start second
 * of the chapters marked done by hand (chapter ids change when chapters are made again; their start does not).
 * No streaks and no counters: this only answers "which chapters have I covered?".
 */
import { readPref, removePref, writePref } from "../prefs";

export interface Progress {
  v: 1;
  ranges: [number, number][];
  marked: number[];
  at: number;
}

export interface ChapterSpan {
  start: number;
  end: number;
}

/** Fired on `window` (detail: `{ videoId }`) whenever a lecture's progress is written, so the outline and Learn agree. */
export const PROGRESS_EVENT = "wele-progress";

export const MAX_RANGES = 200;
/** Two watched stretches this close (seconds) join into one. */
export const JOIN_GAP_S = 2;
/** A chapter is done when this much of it was watched. */
export const DONE_COVERAGE = 0.9;

const key = (videoId: string) => `progress.${videoId}`;

export function emptyProgress(): Progress {
  return { v: 1, ranges: [], marked: [], at: 0 };
}

/** The stored progress, with ranges clipped to `durationS` when given (a lecture made again may be shorter). */
export function readProgress(videoId: string, durationS?: number | null): Progress {
  const value = readPref<Progress | null>(key(videoId), null);
  if (!value || value.v !== 1 || !Array.isArray(value.ranges)) return emptyProgress();
  const marked = Array.isArray(value.marked) ? value.marked.filter((m) => Number.isFinite(m)) : [];
  let ranges = value.ranges.filter((r) => Array.isArray(r) && r.length === 2 && Number.isFinite(r[0]) && Number.isFinite(r[1]) && r[1] > r[0]) as [number, number][];
  if (durationS != null && durationS > 0) {
    ranges = ranges.filter(([s]) => s < durationS).map(([s, e]) => [s, Math.min(e, Math.ceil(durationS))] as [number, number]);
  }
  return { v: 1, ranges, marked, at: Number(value.at) || 0 };
}

/** Sorted, with neighbours closer than JOIN_GAP_S joined, and no more than MAX_RANGES (the two closest join first). */
function normalise(ranges: [number, number][]): [number, number][] {
  const sorted = [...ranges].sort((a, b) => a[0] - b[0]);
  const out: [number, number][] = [];
  for (const [s, e] of sorted) {
    const last = out[out.length - 1];
    if (last && s - last[1] <= JOIN_GAP_S) last[1] = Math.max(last[1], e);
    else out.push([s, e]);
  }
  while (out.length > MAX_RANGES) {
    let best = 0;
    for (let i = 1; i < out.length - 1; i++) if (out[i + 1][0] - out[i][1] < out[best + 1][0] - out[best][1]) best = i;
    out.splice(best, 2, [out[best][0], Math.max(out[best][1], out[best + 1][1])]);
  }
  return out;
}

/** The progress with the stretch `fromS` to `toS` watched. Pure: the store is not touched. */
export function extend(progress: Progress, fromS: number, toS: number, now = Date.now()): Progress {
  const s = Math.max(0, Math.floor(Math.min(fromS, toS)));
  const e = Math.ceil(Math.max(fromS, toS));
  if (!(e > s)) return progress;
  return { ...progress, ranges: normalise([...progress.ranges.map((r) => [r[0], r[1]] as [number, number]), [s, e]]), at: now };
}

/** How much of `startS` to `endS` was watched, 0 to 1. */
export function coverage(progress: Progress, startS: number, endS: number): number {
  if (!(endS > startS)) return 0;
  let seen = 0;
  for (const [s, e] of progress.ranges) seen += Math.max(0, Math.min(e, endS) - Math.max(s, startS));
  return Math.min(1, seen / (endS - startS));
}

export function isDone(progress: Progress, chapter: ChapterSpan): boolean {
  return progress.marked.includes(Math.round(chapter.start)) || coverage(progress, chapter.start, chapter.end) >= DONE_COVERAGE;
}

/** Done chapters out of all; a lecture without chapters counts as one chapter, the whole of it. */
export function lectureFraction(progress: Progress, chapters: ChapterSpan[], durationS?: number | null): { done: number; total: number } {
  const spans = chapters.length > 0 ? chapters : durationS && durationS > 0 ? [{ start: 0, end: durationS }] : [];
  return { done: spans.filter((c) => isDone(progress, c)).length, total: spans.length };
}

export function hasProgress(progress: Progress): boolean {
  return progress.ranges.length > 0 || progress.marked.length > 0;
}

function changed(videoId: string): void {
  try {
    window.dispatchEvent(new CustomEvent(PROGRESS_EVENT, { detail: { videoId } }));
  } catch {
    /* no window */
  }
}

/** True when stored. A failed write is not shown: it is not the learner's writing (F2); progress stays in memory. */
export function saveProgress(videoId: string, progress: Progress): boolean {
  const ok = writePref(key(videoId), progress);
  if (ok) changed(videoId);
  return ok;
}

/** Marks a chapter done by hand, or takes the mark away. Returns the new progress. */
export function toggleMarked(videoId: string, chapterStartS: number, now = Date.now()): Progress {
  const progress = readProgress(videoId);
  const start = Math.round(chapterStartS);
  const marked = progress.marked.includes(start) ? progress.marked.filter((m) => m !== start) : [...progress.marked, start];
  const next = { ...progress, marked, at: now };
  saveProgress(videoId, next);
  return next;
}

/** Called when a lecture is deleted (with its resume point and notes). */
export function forgetProgress(videoId: string): void {
  removePref(key(videoId));
  changed(videoId);
}
