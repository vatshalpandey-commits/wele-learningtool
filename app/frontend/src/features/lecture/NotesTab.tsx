import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { toast } from "sonner";
import { formatTime } from "@/lib/format";
import { usePlayerTimeSelector, type PlayerApi } from "./player/usePlayer";
import { Button, EmptyState, IconButton, Notice, Textarea } from "@/design";
import { NOTES_EVENT, NOTE_NOT_SAVED, addNote, deleteNote, notesMarkdown, readNotes, type Note } from "@/lib/store/notes";
import { tx } from "@/i18n";

export interface NotesTabHandle {
  focus: () => void;
}

/** A safe file name from a video title: letters, digits, spaces and dashes of any script; nothing a file system refuses. */
export function notesFilename(title: string): string {
  const clean = title.replace(/[\\/:*?"<>|\u0000-\u001f]/g, " ").replace(/\s+/g, " ").trim().slice(0, 80);
  return `${clean || "lecture"} - notes.md`;
}

/**
 * The Notes tab (ADR-0016): the learner's own notes, each pinned to the moment of the lecture it was written at. Clicking
 * a note's time goes back to that moment. Notes are saved with the library (ADR-0025) and can be downloaded as a Markdown file.
 */
export const NotesTab = forwardRef<NotesTabHandle, {
  videoId: string; title: string; player: Pick<PlayerApi, "store" | "getTime">; onSeek: (t: number) => void; onCount?: (n: number) => void;
  /** The slide on screen now: a new note shows its thumbnail (ADR-0018). */
  currentThumb?: () => string | undefined;
}>(
  function NotesTab({ videoId, title, player, onSeek, onCount, currentThumb }, ref) {
    const getTime = player.getTime;
    const second = usePlayerTimeSelector(player, Math.floor); // "Note at 12:40" moves once a second, not on every tick (H1)
    const [notes, setNotes] = useState<Note[]>(() => readNotes(videoId));
    const [draft, setDraft] = useState("");
    const [at, setAt] = useState<number | null>(null); // the moment the learner started writing: the note belongs there
    const [unsaved, setUnsaved] = useState(false); // the browser would not store the last note (C2)
    const input = useRef<HTMLTextAreaElement>(null);

    useEffect(() => { setNotes(readNotes(videoId)); setDraft(""); setAt(null); }, [videoId]);
    useEffect(() => { onCount?.(notes.length); }, [notes.length, onCount]);
    // Notes added elsewhere (an answer, a transcript quote) show up here at once.
    useEffect(() => {
      const on = (e: Event) => { if ((e as CustomEvent<{ videoId: string }>).detail?.videoId === videoId) setNotes(readNotes(videoId)); };
      window.addEventListener(NOTES_EVENT, on);
      return () => window.removeEventListener(NOTES_EVENT, on);
    }, [videoId]);
    useImperativeHandle(ref, () => ({ focus: () => input.current?.focus() }), []);

    const save = () => {
      if (!draft.trim()) return;
      const result = addNote(videoId, at ?? getTime(), draft, Date.now(), { thumb: currentThumb?.() });
      setNotes(result.notes);
      setUnsaved(!result.ok);
      if (!result.ok) return; // the draft and its moment stay, so nothing the learner wrote is lost
      setDraft("");
      setAt(null);
    };

    const download = () => {
      const url = URL.createObjectURL(new Blob([notesMarkdown(title, notes)], { type: "text/markdown;charset=utf-8" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = notesFilename(title);
      link.click();
      URL.revokeObjectURL(url);
      toast.success(tx("Notes downloaded"));
    };

    return (
      <div className="flex flex-col gap-6" data-testid="notes">
        {unsaved ? (
          <Notice tone="danger" action={<Button variant="text" size="sm" onClick={download} disabled={notes.length === 0}>{tx("Download notes")}</Button>}>
            {NOTE_NOT_SAVED}
          </Notice>
        ) : null}
        <form className="flex flex-col gap-2" onSubmit={(e) => { e.preventDefault(); save(); }}>
          <label htmlFor="note" className="t-small font-medium text-ink">
            {tx("Note at")}{" "}<span className="tabular">{formatTime(at ?? second)}</span>
          </label>
          <Textarea
            id="note" ref={input} rows={2} value={draft} maxLength={2000} placeholder={tx("Write what you want to remember about this moment...")}
            onChange={(e) => { if (at === null) setAt(getTime()); setDraft(e.target.value); if (!e.target.value) setAt(null); }}
            onKeyDown={(e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); save(); } }}
          />
          <div className="mt-2 flex flex-wrap items-center gap-6">
            <Button type="submit" size="sm" disabled={!draft.trim()}>{tx("Save note")}</Button>
            <span className="t-small">{tx("Ctrl + Enter saves")}</span>
            <Button type="button" variant="text" size="sm" className="ms-auto" disabled={notes.length === 0} onClick={download}>{tx("Download notes")}</Button>
          </div>
        </form>
        {notes.length === 0 ? (
          <EmptyState title={tx("No notes yet")}
            text={tx("Write what you want to remember. Each note keeps its moment and is saved with your library.")} />
        ) : (
          <ol className="border-b border-rule" aria-label={tx("Your notes")}>
            {notes.map((n) => (
              // 5.6.11 Note: a hairline row; time, quote, text, a 64 x 36 thumbnail, and the X that deletes it
              <li key={n.id} className="flex items-start gap-4 border-t border-rule py-6 hover:bg-surface" data-testid="note">
                <button type="button" className="t-small tabular inline-target shrink-0 font-semibold text-ink underline-offset-4 hover:underline" onClick={() => onSeek(n.t)} aria-label={tx("Play from {v1}", { v1: formatTime(n.t) })}>{formatTime(n.t)}</button>
                <div className="flex min-w-0 flex-1 flex-col gap-2">
                  {n.quote ? <blockquote className="t-small border-s-2 border-rule-strong ps-3">{n.quote}</blockquote> : null}
                  {n.text ? <p className="t-body whitespace-pre-wrap text-ink">{n.text}</p> : null}
                </div>
                {n.thumb ? <img src={n.thumb} alt="" loading="lazy" className="h-9 w-16 shrink-0 rounded-sm object-cover" /> : null}
                <IconButton icon="x" size="sm" label={tx("Delete the note at {v1}", { v1: formatTime(n.t) })} onClick={() => setNotes(deleteNote(videoId, n.id).notes)} />
              </li>
            ))}
          </ol>
        )}
      </div>
    );
  },
);
