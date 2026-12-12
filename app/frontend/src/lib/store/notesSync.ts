/**
 * Notes and resume positions live with the library (ADR-0025). The browser keeps a copy in `localStorage` (through
 * `prefs`) so every screen reads them at once, and writes through to the server:
 *
 * - a new note is stored here first, then sent with its own id (a repeated send changes nothing on the server);
 * - a deleted note is remembered until the server has deleted it too;
 * - at startup (and after a reconnect) unsent notes and deletions go first, then the server's notes replace the copy.
 *
 * The first sync after the upgrade therefore uploads every note this browser already had, once, and says so.
 */
import { api, request } from "@/api/client";
import type { VideoNote, VideoNotePage, VideoPage } from "@/contracts/_generated";
import { readPref, writePref } from "../prefs";
import { NOTES_EVENT, notesKey, readNotes, type Note } from "./notes";
import { readResumes } from "./resume";

const DELETED = "notes.deleted";
const MOVED = "notes.moved";
const RESUME_PUT_EVERY_MS = 30_000;

interface Deleted {
  videoId: string;
  id: string;
}

function announce(videoId: string): void {
  try {
    window.dispatchEvent(new CustomEvent(NOTES_EVENT, { detail: { videoId } }));
  } catch {
    /* no window */
  }
}

function fromServer(note: VideoNote): Note {
  const local: Note = { id: note.note_id, t: note.t_seconds, text: note.text, at: Date.parse(note.created_at) || Date.now(), synced: true };
  if (note.quote) local.quote = note.quote;
  if (note.thumb) local.thumb = note.thumb;
  return local;
}

/** Send one note. True when the server has it. */
export async function pushNote(videoId: string, note: Note): Promise<boolean> {
  try {
    await api.post(`/videos/${videoId}/notes`, { note_id: note.id, t_seconds: note.t, text: note.text, quote: note.quote ?? null, thumb: note.thumb ?? null });
  } catch (error) {
    if ((error as { status?: number }).status === 404) { // the lecture is gone: so is its note
      writePref(notesKey(videoId), readNotes(videoId).filter((n) => n.id !== note.id));
    }
    return false;
  }
  const notes = readNotes(videoId).map((n) => (n.id === note.id ? { ...n, synced: true } : n));
  writePref(notesKey(videoId), notes);
  return true;
}

/** Delete one note on the server; remembered until it worked. */
export async function pushDelete(videoId: string, id: string): Promise<void> {
  const pending = readPref<Deleted[]>(DELETED, []).filter((d) => !(d.videoId === videoId && d.id === id));
  writePref(DELETED, [...pending, { videoId, id }]);
  try {
    await api.delete(`/videos/${videoId}/notes/${id}`);
  } catch (error) {
    if ((error as { status?: number }).status !== 404) return; // try again at the next sync
  }
  writePref(DELETED, readPref<Deleted[]>(DELETED, []).filter((d) => !(d.videoId === videoId && d.id === id)));
}

function localVideoIds(): string[] {
  const ids: string[] = [];
  try {
    for (let i = 0; i < window.localStorage.length; i += 1) {
      const key = window.localStorage.key(i) ?? "";
      const match = /(?:^|\.)notes\.([0-9a-f-]{36})$/.exec(key);
      if (match) ids.push(match[1]);
    }
  } catch {
    /* storage blocked */
  }
  return [...new Set(ids)];
}

/** Bring this browser's copy and the server together. Returns how many notes were uploaded. */
export async function syncNotes(onMoved?: (count: number) => void): Promise<number> {
  for (const d of readPref<Deleted[]>(DELETED, [])) await pushDelete(d.videoId, d.id);
  let uploaded = 0;
  for (const videoId of localVideoIds()) {
    for (const note of readNotes(videoId).filter((n) => !n.synced)) {
      if (await pushNote(videoId, note)) uploaded += 1;
    }
  }
  if (uploaded && !readPref<boolean>(MOVED, false)) {
    writePref(MOVED, true);
    onMoved?.(uploaded);
  }
  let page: VideoNotePage;
  try {
    page = await api.get<VideoNotePage>("/notes");
  } catch {
    return uploaded; // offline or signed out: the copy stays as it is
  }
  const byVideo = new Map<string, Note[]>();
  for (const note of page.items) byVideo.set(note.video_id, [...(byVideo.get(note.video_id) ?? []), fromServer(note)]);
  for (const videoId of new Set([...byVideo.keys(), ...localVideoIds()])) {
    const unsent = readNotes(videoId).filter((n) => !n.synced); // written while this sync ran
    const next = [...(byVideo.get(videoId) ?? []), ...unsent.filter((n) => !byVideo.get(videoId)?.some((s) => s.id === n.id))];
    writePref(notesKey(videoId), next);
    announce(videoId);
  }
  await syncResumes();
  return uploaded;
}

/** Positions saved on the server that are newer than this browser's (another browser, or a restored library). */
async function syncResumes(): Promise<void> {
  let page: VideoPage;
  try {
    page = await api.get<VideoPage>("/videos", { limit: 200 });
  } catch {
    return;
  }
  const all = readResumes();
  let changed = false;
  for (const video of page.items) {
    const at = video.resume_at ? Date.parse(video.resume_at) : 0;
    if (video.resume_s == null || !video.duration_s || !(at > (all[video.video_id]?.at ?? 0))) continue;
    all[video.video_id] = { t: Math.round(video.resume_s), d: Math.round(video.duration_s), at };
    changed = true;
  }
  if (changed) writePref("resume", all);
}

const lastPut = new Map<string, number>();

/** Send the position at most every 30 s per lecture, and always when `force` (the page is closing). */
export function pushResume(videoId: string, t: number, force = false, now = Date.now()): void {
  if (!force && now - (lastPut.get(videoId) ?? 0) < RESUME_PUT_EVERY_MS) return;
  lastPut.set(videoId, now);
  void request("PUT", `/videos/${videoId}/resume`, { body: { resume_s: Math.max(0, t) }, keepalive: force }).catch(() => undefined);
}
