import { useEffect, useRef } from "react";
import type { Chapter } from "@/contracts/_generated";
import { extend, isDone, readProgress, saveProgress, type Progress } from "@/lib/store/progress";
import { pushResume } from "@/lib/store/notesSync";
import { saveResume } from "@/lib/store/resume";
import type { PlayerApi } from "./player/usePlayer";

const SAVE_EVERY_S = 5; // how often the place and the progress are written while the lecture plays
/** A tick further than this from the last one is a jump: it starts a new watched stretch (F2). */
const TICK_MAX_S = 2;

/**
 * Remember the place, and what was watched (F2): every few seconds of playback, on every jump, and when the page is left
 * or the lecture closed. Watched stretches are in media time, so the playback speed does not matter. It listens to the
 * player's stores directly, so the lecture page never renders for it (H1). A failed write is not shown (F2): progress
 * stays in memory for the visit.
 */
export function useResume(videoId: string, player: PlayerApi, ready: boolean, chapters: Chapter[] = [], onChapterDone?: (chapter: Chapter) => void): void {
  // F3: a chapter that becomes done through watching (not through "Mark as done") is handed to onChapterDone.
  const chaptersRef = useRef(chapters);
  chaptersRef.current = chapters;
  const doneRef = useRef(onChapterDone);
  doneRef.current = onChapterDone;
  const lastSaved = useRef(-SAVE_EVERY_S);
  const lastTick = useRef<number | null>(null);
  const progress = useRef<Progress | null>(null);
  const unsaved = useRef(0); // seconds watched since progress was last written

  useEffect(() => {
    if (!ready) return;
    progress.current = readProgress(videoId, player.state.get().duration || null);
    const writeProgress = () => {
      if (progress.current && unsaved.current > 0) { saveProgress(videoId, progress.current); unsaved.current = 0; }
    };
    const onTick = () => {
      const { duration, playing } = player.state.get();
      if (!(duration > 0)) return;
      const t = player.store.get();
      const last = lastTick.current;
      if (playing && last !== null && t > last && t - last <= TICK_MAX_S) {
        const before = progress.current ?? readProgress(videoId, duration);
        progress.current = extend(before, last, t);
        const finished = chaptersRef.current.filter((c) => !isDone(before, c) && isDone(progress.current!, c));
        for (const c of finished) doneRef.current?.(c);
        unsaved.current += t - last;
        if (unsaved.current >= SAVE_EVERY_S) writeProgress();
      }
      lastTick.current = playing ? t : null;
      if (Math.abs(t - lastSaved.current) >= SAVE_EVERY_S) {
        lastSaved.current = t;
        saveResume(videoId, t, duration);
      }
    };
    const stopTime = player.store.subscribe(onTick);
    const stopState = player.state.subscribe(onTick);
    window.addEventListener("pagehide", writeProgress);
    return () => { stopTime(); stopState(); window.removeEventListener("pagehide", writeProgress); writeProgress(); };
  }, [player, ready, videoId]);

  useEffect(() => {
    if (!ready) return;
    const save = () => {
      const t = player.getTime();
      const { duration } = player.state.get();
      if (duration > 0 && t > 0) {
        saveResume(videoId, t, duration);
        pushResume(videoId, t, true); // the page is closing: send it now (ADR-0025)
      }
    };
    window.addEventListener("pagehide", save);
    return () => { window.removeEventListener("pagehide", save); save(); };
  }, [player, ready, videoId]);
}
