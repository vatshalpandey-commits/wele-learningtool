import type { Chapter, TranscriptSegment } from "@/contracts/_generated";

/** A paragraph ends when the gap to the next segment is this long (F4). */
export const PARAGRAPH_GAP_S = 1.5;
/** ... or when it already has this many segments. */
export const PARAGRAPH_MAX_SEGMENTS = 5;
/** Without chapters, a new block starts every five minutes (F4). */
export const BLOCK_S = 300;

export interface Paragraph { start: number; segments: TranscriptSegment[] }
export interface Block {
  key: string;
  /** Where the block starts, in seconds (the first segment in it). */
  start: number;
  /** The chapter's title; null for the five-minute blocks of a lecture without chapters. */
  title: string | null;
  paragraphs: Paragraph[];
}

/**
 * Consecutive segments join into one paragraph until the gap to the next segment is 1.5 s or more, or the paragraph has
 * 5 segments, or the language changes (AUDIT_AND_UI_BLUEPRINT F4, "Paragraph rule").
 */
export function paragraphsOf(segments: TranscriptSegment[]): Paragraph[] {
  const out: Paragraph[] = [];
  let current: TranscriptSegment[] = [];
  const flush = () => { if (current.length) out.push({ start: current[0].start, segments: current }); current = []; };
  for (const segment of segments) {
    const last = current[current.length - 1];
    if (last && (segment.start - last.end >= PARAGRAPH_GAP_S || current.length >= PARAGRAPH_MAX_SEGMENTS || segment.language !== last.language)) flush();
    current.push(segment);
  }
  flush();
  return out;
}

/**
 * The blocks of Read mode: one per chapter, under its heading, or one per five minutes when there are no chapters. A segment
 * belongs to the last chapter that starts at or before it (the first chapter, for one before it). A chapter with no speech
 * has no block.
 */
export function buildBlocks(segments: TranscriptSegment[], chapters: Pick<Chapter, "chapter_id" | "start" | "title">[]): Block[] {
  const sorted = [...chapters].sort((a, b) => a.start - b.start);
  const groups = new Map<string, { key: string; title: string | null; segments: TranscriptSegment[] }>();
  for (const segment of segments) {
    let key: string;
    let title: string | null = null;
    if (sorted.length) {
      let index = 0;
      for (let i = 0; i < sorted.length; i++) if (sorted[i].start <= segment.start) index = i;
      key = sorted[index].chapter_id;
      title = sorted[index].title;
    } else {
      key = `t${Math.floor(segment.start / BLOCK_S)}`;
    }
    const group = groups.get(key) ?? { key, title, segments: [] };
    group.segments.push(segment);
    groups.set(key, group);
  }
  return [...groups.values()].map((g) => ({ key: g.key, start: g.segments[0].start, title: g.title, paragraphs: paragraphsOf(g.segments) }));
}
