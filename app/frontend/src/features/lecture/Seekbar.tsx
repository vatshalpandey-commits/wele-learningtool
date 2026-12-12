import { useRef, useState } from "react";
import type { Chapter, FrameSummary } from "@/contracts/_generated";
import { formatTime } from "@/lib/format";
import { isDone, lectureFraction } from "@/lib/store/progress";
import { useProgress } from "@/lib/useProgress";
import { cn } from "@/lib/utils";
import { activeChapterIndex, activeFrame, bandsFromFrames } from "./player/sync";
import { usePlayerState, usePlayerTime, usePlayerTimeSelector, type PlayerApi } from "./player/usePlayer";
import { tx } from "@/i18n";

/** A note shown as a marker on the seek bar (ADR-0018). */
export interface NoteMarker { id: string; t: number; text: string }

/**
 * The seek bar (AUDIT_AND_UI_BLUEPRINT 5.6.11): a 24 px hit area around a 4 px track. The chapters are segments in `rule`
 * with 2 px gaps, the current one 6 px tall; the position fill and the 12 px thumb are ink (16 px while dragging). Under
 * the track a 2 px strip in `control` shows where slides are (decoration, H5); above it a 6 px ink square marks each note.
 * Hovering previews the slide, the chapter and the time. Arrows move 5 s, Page keys a minute, Home and End to the ends.
 */
export function Seekbar({ player, chapters, frames, onSeek, notes = [], videoId = "" }: {
  player: Pick<PlayerApi, "store" | "state">; chapters: Chapter[]; frames: FrameSummary[]; onSeek: (t: number) => void; notes?: NoteMarker[];
  /** Whose chapter progress to show (F2): finished chapters are tinted. */
  videoId?: string;
}) {
  const bar = useRef<HTMLDivElement>(null);
  const time = usePlayerTime(player); // the seek bar is one of the two things that re-render on every tick (H1)
  const { duration } = usePlayerState(player);
  const progress = useProgress(videoId, duration || null);
  const bands = bandsFromFrames(frames, duration);
  const [peek, setPeek] = useState<{ x: number; t: number } | null>(null);
  const [dragging, setDragging] = useState(false);
  const pct = duration > 0 ? (time / duration) * 100 : 0;
  const current = activeChapterIndex(chapters, time);
  const timeAt = (clientX: number) => {
    const rect = bar.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || !(duration > 0)) return null;
    const x = Math.min(rect.width, Math.max(0, clientX - rect.left));
    return { x, t: (x / rect.width) * duration };
  };
  const seekFromPointer = (clientX: number) => { const at = timeAt(clientX); if (at) onSeek(at.t); };
  // The whole key set of a slider (WAI-ARIA). The lecture's own arrow keys stand back while the slider has focus.
  const step = (delta: number) => onSeek(Math.min(duration, Math.max(0, time + delta)));
  const keys: Record<string, () => void> = {
    ArrowLeft: () => step(-5), ArrowDown: () => step(-5), ArrowRight: () => step(5), ArrowUp: () => step(5),
    PageDown: () => step(-60), PageUp: () => step(60), Home: () => onSeek(0), End: () => onSeek(duration),
  };
  const peekChapter = peek ? chapters[activeChapterIndex(chapters, peek.t)] : undefined;
  const peekFrame = peek ? activeFrame(frames, peek.t) : null;
  const segments = duration > 0 && chapters.length > 0 ? chapters : null;
  return (
    <div className="relative mt-3" data-testid="seekbar">
      <div
        ref={bar} role="slider" tabIndex={0} aria-label={tx("Seek")} aria-orientation="horizontal" aria-valuemin={0} aria-valuemax={Math.floor(duration)} aria-valuenow={Math.floor(time)}
        aria-valuetext={`${formatTime(time)} of ${formatTime(duration)}${current >= 0 ? `, chapter: ${chapters[current].title}` : ""}`}
        className="relative h-6 cursor-pointer touch-none"
        onPointerDown={(e) => { (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId); setDragging(true); seekFromPointer(e.clientX); }}
        onPointerMove={(e) => { setPeek(timeAt(e.clientX)); if (e.buttons === 1) seekFromPointer(e.clientX); }}
        onPointerUp={() => setDragging(false)} onPointerCancel={() => setDragging(false)}
        onPointerLeave={() => setPeek(null)}
        onKeyDown={(e) => { const run = keys[e.key]; if (run) { e.preventDefault(); run(); } }}
      >
        <div className="pointer-events-none absolute inset-x-0 top-1/2 h-1.5 -translate-y-1/2">
          {segments ? segments.map((c, i) => (
            <span key={c.chapter_id} data-testid="chapter-marker" data-current={i === current || undefined} data-done={(videoId && isDone(progress, c)) || undefined}
              className={cn("absolute top-1/2 -translate-y-1/2", videoId && isDone(progress, c) ? "bg-accent/35" : "bg-rule", i === current ? "h-1.5" : "h-1")}
              style={{ left: `calc(${(c.start / duration) * 100}% + ${i === 0 ? 0 : 1}px)`, width: `calc(${((c.end - c.start) / duration) * 100}% - ${i === 0 ? 1 : 2}px)` }} />
          )) : <span className="absolute inset-x-0 top-1/2 h-1 -translate-y-1/2 bg-rule" />}
          <span className="absolute top-1/2 left-0 h-1 -translate-y-1/2 bg-ink" style={{ width: `${pct}%` }} />
          {duration > 0 ? notes.map((n) => (
            <span key={n.id} data-testid="note-marker" title={tx("Note at {v1}", { v1: formatTime(n.t) })}
              className="absolute -top-2 size-1.5 -translate-x-1/2 bg-ink" style={{ left: `${(n.t / duration) * 100}%` }} />
          )) : null}
          <span className={cn("absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-ink", dragging ? "size-4" : "size-3")} style={{ left: `${pct}%` }} />
        </div>
      </div>
      {bands.length > 0 ? (
        // H5: decoration only. The same slides are reached from the slide strip and the Slides tab, which are one tab stop.
        <div className="pointer-events-none relative h-0.5" aria-hidden>
          {bands.map((b) => (
            <span key={b.frameId} data-frame={b.frameId} data-kind={b.kind} data-start={b.start} data-end={b.end}
              className="absolute inset-y-0 bg-control" style={{ left: `${b.left * 100}%`, width: `${b.width * 100}%` }} />
          ))}
        </div>
      ) : null}
      {peek ? (
        <div className="t-small pointer-events-none absolute bottom-8 z-20 w-44 -translate-x-1/2 rounded-sm border border-ink bg-canvas px-2.5 py-1.5 text-ink" style={{ left: peek.x }} data-testid="seek-preview">
          {peekFrame ? <img src={peekFrame.thumb_url} alt="" className="mb-1 aspect-video w-full rounded-sm object-cover" /> : null}
          {peekChapter ? <p className="line-clamp-2 font-semibold">{peekChapter.title}</p> : null}
          <p className="tabular">{formatTime(peek.t)}</p>
        </div>
      ) : null}
    </div>
  );
}

/** "Chapter 3 of 7 · Backpropagation" under the seek bar (5.6.11), said once when it changes; re-renders only then (H1). */
export function ChapterLine({ player, chapters }: { player: Pick<PlayerApi, "store">; chapters: Chapter[] }) {
  const index = usePlayerTimeSelector(player, (t) => activeChapterIndex(chapters, t));
  if (index < 0) return null;
  return <p className="t-small mt-2" aria-live="polite">{tx("Chapter {n} of {total}", { n: index + 1, total: chapters.length })} · <span className="text-ink">{chapters[index].title}</span></p>;
}

/** "3/7" after the Outline tab's name (6.2): chapters done out of all (F2). Re-renders only when progress is written. */
export function OutlineCount({ videoId, chapters, durationS }: { videoId: string; chapters: Chapter[]; durationS: number | null }) {
  const progress = useProgress(videoId, durationS);
  const { done, total } = lectureFraction(progress, chapters);
  return total > 0 ? <span className="tabular font-normal text-body"> {done}/{total}</span> : null;
}
