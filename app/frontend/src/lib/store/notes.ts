/**
 * The notes a learner writes in a lecture (ADR-0016), each pinned to its moment. Saved with the library (ADR-0025): this
 * browser keeps a copy (localStorage, through `prefs`) and writes each change through to the server (`notesSync`).
 * Downloaded as Markdown to keep a copy.
 */
import { readPref, writePref } from "../prefs";
import { formatTime } from "../format";

export interface Note {
  id: string;
  /** The moment of the video the note belongs to, in seconds. */
  t: number;
  text: string;
  at: number;
  /** Transcript text the student selected and quoted (ADR-0018). */
  quote?: string;
  /** The slide on screen when the note was written: its thumbnail is shown with the note. */
  thumb?: string;
  /** True once the server has it (ADR-0025). Notes from before the upgrade have no flag and are uploaded once. */
  synced?: boolean;
}

/** Fired on `window` whenever a lecture's notes change, so the Notes tab, the seek-bar markers and the home strip agree. */
export const NOTES_EVENT = "wele-notes";

export function notesKey(videoId: string): string {
  return `notes.${videoId}`;
}

export function readNotes(videoId: string): Note[] {
  const value = readPref<Note[]>(notesKey(videoId), []);
  return Array.isArray(value) ? [...value].sort((a, b) => a.t - b.t || a.at - b.at) : [];
}

function changed(videoId: string): void {
  try {
    window.dispatchEvent(new CustomEvent(NOTES_EVENT, { detail: { videoId } }));
  } catch {
    /* no window (tests without a DOM) */
  }
}

/** What a change to the notes did: `ok` is false when the browser would not store it (C2), and `notes` is what is stored now. */
export interface NotesResult {
  ok: boolean;
  notes: Note[];
}

export function addNote(videoId: string, t: number, text: string, now = Date.now(), extra: { quote?: string; thumb?: string } = {}): NotesResult {
  const clean = text.trim();
  const quote = extra.quote?.trim();
  if (!clean && !quote) return { ok: true, notes: readNotes(videoId) };
  const note: Note = { id: `${now.toString(36)}-${Math.random().toString(36).slice(2, 8)}`, t: Math.max(0, Math.floor(t)), text: clean, at: now };
  if (quote) note.quote = quote.slice(0, 2000);
  if (extra.thumb) note.thumb = extra.thumb;
  note.synced = false;
  const ok = writePref(notesKey(videoId), [...readNotes(videoId), note]);
  if (ok) changed(videoId);
  void import("./notesSync").then((sync) => sync.pushNote(videoId, note)).catch(() => undefined); // ADR-0025
  return { ok, notes: readNotes(videoId) };
}

export function deleteNote(videoId: string, noteId: string): NotesResult {
  const ok = writePref(notesKey(videoId), readNotes(videoId).filter((n) => n.id !== noteId));
  if (ok) changed(videoId);
  void import("./notesSync").then((sync) => sync.pushDelete(videoId, noteId)).catch(() => undefined); // ADR-0025
  return { ok, notes: readNotes(videoId) };
}

/** The sentence shown when a note could not be stored (C2). */
export const NOTE_NOT_SAVED = "This note was not saved: the browser's storage is full. Download your notes, then delete some.";


/** The notes as a Markdown document, one bullet per note with its timestamp. */
export function notesMarkdown(title: string, notes: Note[]): string {
  const flat = (s: string) => s.replace(/\s*\n\s*/g, " ");
  const lines = notes.map((n) => `- **${formatTime(n.t)}** ${n.quote ? `"${flat(n.quote)}" ` : ""}${flat(n.text)}`.trimEnd());
  return `# Notes: ${title}\n\n${lines.join("\n")}\n`;
}
