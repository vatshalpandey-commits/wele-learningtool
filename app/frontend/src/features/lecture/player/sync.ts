/** Playback drives the panels (PLAYER_WORKSPACE "Sync rules"): pure helpers over the current time `t`. */
import type { Chapter, FrameSummary, TranscriptSegment, VisualKind } from "@/contracts/_generated";

/**
 * The active transcript segment: the one whose start <= t < the next segment's start (rule 1). Before the first
 * segment there is none (-1). Segments are in time order.
 */
export function activeSegmentIndex(segments: Pick<TranscriptSegment, "start">[], t: number): number {
  let low = 0;
  let high = segments.length - 1;
  let found = -1;
  while (low <= high) {
    const mid = (low + high) >> 1;
    if (segments[mid].start <= t) {
      found = mid;
      low = mid + 1;
    } else {
      high = mid - 1;
    }
  }
  return found;
}

/** The frame whose span contains t (start <= t < end), or null. */
export function activeFrame<T extends Pick<FrameSummary, "span_start" | "span_end">>(frames: T[], t: number): T | null {
  return frames.find((f) => f.span_start <= t && t < f.span_end) ?? null;
}

export function activeChapterIndex(chapters: Pick<Chapter, "start" | "end">[], t: number): number {
  let found = -1;
  chapters.forEach((c, i) => {
    if (c.start <= t) found = i;
  });
  return found;
}

export interface Band {
  frameId: string;
  kind: VisualKind;
  /** Position and width on the seekbar, as fractions of the duration. */
  left: number;
  width: number;
  start: number;
  end: number;
  thumbUrl: string;
}

/** I17: the coloured bands under the seekbar, one per kept frame, built from the frame spans. */
export function bandsFromFrames(frames: FrameSummary[], duration: number): Band[] {
  if (!(duration > 0)) return [];
  return frames.map((f) => {
    const start = Math.min(Math.max(f.span_start, 0), duration);
    const end = Math.min(Math.max(f.span_end, start), duration);
    return {
      frameId: f.frame_id, kind: f.visual_kind, left: start / duration, width: (end - start) / duration, start, end, thumbUrl: f.thumb_url,
    };
  });
}

/** Auto-scroll pauses for 5 s after a manual scroll (rule 2). */
export const AUTOSCROLL_PAUSE_MS = 5000;

/** Seek target for a deep link or a click: clamp into the video. */
export function clampTime(t: number, duration: number | null): number {
  const upper = duration && duration > 0 ? duration : Number.POSITIVE_INFINITY;
  return Math.min(Math.max(0, t), upper);
}
