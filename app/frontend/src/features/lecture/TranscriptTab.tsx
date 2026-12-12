import { useVirtualizer } from "@tanstack/react-virtual";
import { useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { ApiError } from "@/api/client";
import { useCorrectSegment, useTranscript } from "@/api/hooks";
import type { TranscriptView } from "@/api/keys";
import { messageFor } from "@/lib/messages";
import { Button, Details, Notice, Select, Textarea, TranscriptSkeleton, buttonClass } from "@/design";
import { langAttr } from "@/lib/format";
import { AUTOSCROLL_PAUSE_MS, activeSegmentIndex } from "./player/sync";
import { usePlayerTimeSelector, type PlayerApi } from "./player/usePlayer";

import { SegmentRow } from "./SegmentRow";
import { SelectionToolbar, pick, type Picked } from "./SelectionToolbar";
import { TranslatePanel } from "./TranslatePanel";
import { tx } from "@/i18n";

const VIEWS: { view: TranscriptView; label: string }[] = [
  { view: "orig", get label() { return tx("Original"); } }, { view: "en", label: "English" }, { view: "hi", label: "हिन्दी" }, { view: "ta", label: "தமிழ்" }, { view: "ml", label: "മലയാളം" },
];


/** The virtualised transcript with the view selector (AC-11), edits (I10) and caption downloads (I20). Selecting text
 *  offers Explain this, Translate this and Add to notes (ADR-0018). */
export function TranscriptTab({ videoId, player, onSeek, view, onView, highlight, onExplain, onQuote }: {
  videoId: string; player: Pick<PlayerApi, "store">; onSeek: (t: number) => void; view: TranscriptView; onView: (v: TranscriptView) => void; highlight: string[];
  onExplain?: (text: string, t: number) => void; onQuote?: (text: string, t: number) => void;
}) {
  const [picked, setPicked] = useState<Picked | null>(null);
  const [translating, setTranslating] = useState<string[] | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const { data, isLoading, error } = useTranscript(videoId, view);
  const segments = useMemo(() => data?.segments ?? [], [data]);
  const scroller = useRef<HTMLDivElement>(null);
  const [manualAt, setManualAt] = useState<number | null>(null);
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const correct = useCorrectSegment(videoId);
  const active = usePlayerTimeSelector(player, (t) => activeSegmentIndex(segments, t)); // only when the line changes (H1)
  // Roving focus: the line that has (or last had) keyboard focus, else the one playing.
  const [focusRow, setFocusRow] = useState<number | null>(null);
  const tabRow = focusRow ?? Math.max(active, 0);
  const moveFocus = (to: number) => {
    const index = Math.min(segments.length - 1, Math.max(0, to));
    setFocusRow(index);
    virtualizer.scrollToIndex(index, { align: "auto" });
    window.requestAnimationFrame(() => scroller.current?.querySelector<HTMLElement>(`[data-index="${index}"] [data-row-start]`)?.focus());
  };
  const long = segments.length > 0 && segments[segments.length - 1].start >= 3600;
  const virtualizer = useVirtualizer({ count: segments.length, getScrollElement: () => scroller.current, estimateSize: () => 44, overscan: 8 });
  const paused = manualAt !== null && Date.now() - manualAt < AUTOSCROLL_PAUSE_MS;

  // Playback drives the list: scroll the active segment into view unless the user scrolled by hand in the last 5 s.
  useEffect(() => {
    if (active >= 0 && !paused && !editing) virtualizer.scrollToIndex(active, { align: "center" });
  }, [active, paused, editing, virtualizer]);
  useEffect(() => {
    if (manualAt === null) return;
    const id = window.setTimeout(() => setManualAt(null), AUTOSCROLL_PAUSE_MS);
    return () => window.clearTimeout(id);
  }, [manualAt]);

  // A citation chip highlights the cited lines: bring the first one into view
  useEffect(() => {
    const first = segments.findIndex((s) => highlight.includes(s.segment_id));
    if (first >= 0) virtualizer.scrollToIndex(first, { align: "center" });
  }, [highlight, segments, virtualizer]);

  const [saveError, setSaveError] = useState<{ code: string | null; message: string } | null>(null);
  const save = () => {
    if (!editing || !draft.trim()) return;
    setSaveError(null);
    correct.mutate({ segmentId: editing, text: draft.trim() }, {
      onSuccess: (r) => { toast.success(r.warnings.includes("script_mismatch") ? tx("Saved. The script does not match the language.") : tx("Saved. Search is being updated.")); setEditing(null); },
      onError: (e) => { // M9: a sentence for the learner; the raw message stays under Details by the edit box
        const code = e instanceof ApiError ? e.code : null;
        toast.error(messageFor(code, tx("Could not save the edit")));
        setSaveError({ code, message: e.message });
      },
    });
  };

  return (
    <div className="flex h-full min-h-0 flex-col gap-4">
      <div className="flex flex-wrap items-center gap-4">
        <label className="t-small flex items-center gap-2">{tx("View")}
          <Select size="sm" aria-label={tx("Transcript view")} value={view} onChange={(e) => onView(e.target.value as TranscriptView)}>
            {VIEWS.map((v) => <option key={v.view} value={v.view} lang={v.view === "orig" || v.view === "en" ? "en" : v.view}>{v.label}</option>)}
          </Select>
        </label>
        <span className="ml-auto flex gap-6">
          <a className={buttonClass("text", "sm")} href={`/api/v1/videos/${videoId}/captions.vtt?view=${view}`} download={`captions.${view}.vtt`} aria-label={tx("Download the captions (.vtt)")}>{tx(".vtt")}</a>
          <a className={buttonClass("text", "sm")} href={`/api/v1/videos/${videoId}/captions.srt?view=${view}`} download aria-label={tx("Download the captions (.srt)")}>{tx(".srt")}</a>
        </span>
      </div>
      {data?.status === "translating" ? (
        <Notice>{tx("Translating the transcript. The original is shown until it is ready.")}</Notice>
      ) : null}
      {error ? <Notice tone="danger">{messageFor(error instanceof ApiError ? error.code : null, tx("The transcript did not load. Reload the page."))}</Notice> : null}
      {translating ? <TranslatePanel videoId={videoId} ids={translating} onClose={() => setTranslating(null)} /> : null}
      {isLoading ? <TranscriptSkeleton /> : null}
      {data && segments.length === 0 ? <p className="t-body">{tx("This lecture has no speech to transcribe.")}</p> : null}
      <div className="relative min-h-0 flex-1" ref={box}
        onMouseUp={() => window.setTimeout(() => setPicked(pick(box.current)), 0)}
        onKeyUp={(e) => { if (e.shiftKey) setPicked(pick(box.current)); if (e.key === "Escape") setPicked(null); }}>
        {picked ? (
          <SelectionToolbar
            picked={picked}
            onExplain={onExplain ? () => { onExplain(picked.text, picked.t); setPicked(null); } : undefined}
            onTranslate={() => { setTranslating(picked.ids); setPicked(null); }}
            onQuote={onQuote ? () => { onQuote(picked.text, picked.t); setPicked(null); window.getSelection()?.removeAllRanges(); } : undefined}
          />
        ) : null}
        {paused ? (
          <Button size="sm" className="absolute top-1 left-1/2 z-10 -translate-x-1/2" onClick={() => { setManualAt(null); virtualizer.scrollToIndex(Math.max(active, 0), { align: "center" }); }}>{tx("Back to now")}</Button>
        ) : null}
        <div ref={scroller} className="h-full overflow-y-auto" onWheel={() => setManualAt(Date.now())} onTouchMove={() => setManualAt(Date.now())} role="list"
          aria-label={tx("Transcript. Use the up and down arrows to move between lines")}
          onKeyDown={(e) => {
            const tag = (e.target as HTMLElement).tagName;
            if (tag === "TEXTAREA" || tag === "INPUT") return;
            const keys: Record<string, number> = { ArrowDown: tabRow + 1, ArrowUp: tabRow - 1, PageDown: tabRow + 10, PageUp: tabRow - 10, Home: 0, End: segments.length - 1 };
            if (e.key in keys) { e.preventDefault(); e.stopPropagation(); setManualAt(Date.now()); moveFocus(keys[e.key]); }
          }}>
          <div style={{ height: virtualizer.getTotalSize(), position: "relative" }}>
            {virtualizer.getVirtualItems().map((row) => {
              const segment = segments[row.index];
              return (
                <div key={segment.segment_id} data-index={row.index} ref={virtualizer.measureElement} role="listitem" aria-setsize={segments.length} aria-posinset={row.index + 1} aria-current={row.index === active ? "true" : undefined} className="absolute left-0 w-full" style={{ transform: `translateY(${row.start}px)` }}>
                  {editing === segment.segment_id ? (
                    <div className="flex flex-col gap-3 bg-surface p-2">
                      <Textarea value={draft} rows={3} lang={langAttr(segment.language)} aria-label={tx("Corrected text")} maxLength={2000} onChange={(e) => setDraft(e.target.value)} autoFocus />
                      <div className="flex justify-end gap-4"><Button size="sm" variant="secondary" onClick={() => { setEditing(null); setSaveError(null); }}>{tx("Cancel")}</Button><Button size="sm" onClick={save} busy={correct.isPending} disabled={!draft.trim()}>{tx("Save")}</Button></div>
                      {saveError ? <Details code={saveError.code}>{saveError.message}</Details> : null}
                    </div>
                  ) : (
                    <SegmentRow
                      segment={segment} active={row.index === active} highlighted={highlight.includes(segment.segment_id)} view={view} long={long}
                      tabbable={row.index === tabRow}
                      onSeek={() => { setFocusRow(row.index); onSeek(segment.start); }} onEdit={() => { setEditing(segment.segment_id); setDraft(segment.text); }}
                    />
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
