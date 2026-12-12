/**
 * Chapter checks (AUDIT_AND_UI_BLUEPRINT F3): the learner's setting, and the rule that only one check is written at a time.
 */
import { useSyncExternalStore } from "react";
import { readPref } from "@/lib/prefs";

/** Settings → Study: "Offer a check when I finish a chapter" (pref `chapter_checks`, on by default). */
export function chapterChecksOn(): boolean {
  return readPref<boolean>("chapter_checks", true) !== false;
}

/** The questions of a check, and the shortest chapter that gets an offer. */
export const CHECK_SIZE = 2;
export const CHECK_MIN_CHAPTER_S = 45;

let writing: string | null = null; // the chapter whose check is being written ("<videoId>:<start>")
const listeners = new Set<() => void>();

export function checkWriting(): string | null {
  return writing;
}

export function setCheckWriting(id: string | null): void {
  if (writing === id) return;
  writing = id;
  for (const listener of [...listeners]) listener();
}

/** Which chapter's check is being written, if any: other "Check yourself" buttons are disabled meanwhile (F3). */
export function useCheckWriting(): string | null {
  return useSyncExternalStore((l) => { listeners.add(l); return () => listeners.delete(l); }, checkWriting);
}
