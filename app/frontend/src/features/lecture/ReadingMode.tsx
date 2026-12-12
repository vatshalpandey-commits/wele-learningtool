import { memo, useEffect, useMemo, useRef, useState } from "react";
import { ApiError } from "@/api/client";
import { useTranscript } from "@/api/hooks";
import type { TranscriptView } from "@/api/keys";
import type { Chapter, TranscriptSegment } from "@/contracts/_generated";
import { Button, Notice, Skeleton, useRovingFocus } from "@/design";
import { formatTime, langAttr } from "@/lib/format";
import { messageFor } from "@/lib/messages";
import { cn } from "@/lib/utils";
import { MiniPlayer } from "./MiniPlayer";
import { AUTOSCROLL_PAUSE_MS, activeSegmentIndex } from "./player/sync";
import { usePlayerTimeSelector, type PlayerApi } from "./player/usePlayer";
import { buildBlocks, type Paragraph } from "./readingBlocks";
import { SelectionToolbar, pick, type Picked } from "./SelectionToolbar";
import { TranslatePanel } from "./TranslatePanel";
import { tx } from "@/i18n";

const VIEWS: { view: TranscriptView; label: string; lang: string }[] = [
  { view: "orig", get label() { return tx("Original"); }, lang: "en" }, { view: "en", label: "English", lang: "en" }, { view: "hi", label: "हिन्दी", lang: "hi" },
  { view: "ta", label: "தமிழ்", lang: "ta" }, { view: "ml", label: "മലയാളം", lang: "ml" },
];

const BAR_PX = 64; // the top bar (--bar-h)
const MINI_PX = 56; // the mini player

/** The part of the window or of the scrolling box that holds `el`, net of the top bar and the mini player. */
function visibleRegion(el: HTMLElement): { top: number; bottom: number } {
  for (let p = el.parentElement; p; p = p.parentElement) {
    const overflow = getComputedStyle(p).overflowY;
    if ((overflow === "auto" || overflow === "scroll") && p.scrollHeight > p.clientHeight) {
      const r = p.getBoundingClientRect();
      return { top: r.top, bottom: r.bottom - MINI_PX };
    }
  }
  return { top: BAR_PX, bottom: window.innerHeight - MINI_PX };
}

/** One paragraph: its sentences are spans, so the one playing can be marked and a click seeks to the sentence. */
const ParagraphView = memo(function ParagraphView({ paragraph, activeId, long, onSeek }: {
  paragraph: Paragraph; activeId: string | null; long: boolean; onSeek: (t: number) => void;
}) {
  return (
    <div className="mb-6">
      {/* Keyboard users reach a paragraph by its time (one tab stop for all of them: arrows move between them) */}
      <button
        type="button" data-para-time onClick={() => onSeek(paragraph.start)}
        className="t-small tabular inline-target sr-only focus-visible:not-sr-only focus-visible:mb-1 focus-visible:block"
      >{tx("Play from {time}", { time: formatTime(paragraph.start, long) })}</button>
      <p className="text-[17px] leading-[1.7] text-ink">
        {paragraph.segments.map((s: TranscriptSegment) => (
          <span
            key={s.segment_id} data-segment-id={s.segment_id} data-start={s.start} data-active={s.segment_id === activeId || undefined} lang={langAttr(s.language)}
            className={cn("cursor-pointer hover:bg-surface", s.segment_id === activeId && "bg-surface")}
            onClick={() => { if (!window.getSelection()?.toString().trim()) onSeek(s.start); } /* selecting text is not a click to seek */}
          >{s.text}{" "}</span>
        ))}
      </p>
    </div>
  );
});

/**
 * Read mode (AUDIT_AND_UI_BLUEPRINT F4, 6.3): the transcript as paragraphs under chapter headings in one centred 65-character
 * column, with a mini player at the bottom. The header (back link, Watch · Read, title) is the lecture screen's own.
 */
export function ReadingMode({ videoId, title, player, chapters, view, onView, onSeek, onExplain, onQuote, onShowVideo, onAsk }: {
  videoId: string; title: string;
  player: PlayerApi;
  /** `[]` when there are none: blocks of 5 minutes (F4). */
  chapters: Chapter[];
  view: TranscriptView; onView: (v: TranscriptView) => void;
  onSeek: (t: number) => void;
  /** The selection toolbar's actions. */
  onExplain: (text: string, t: number) => void;
  onQuote: (text: string, t: number) => void;
  /** Back to Watch. */
  onShowVideo: () => void;
  /** Opens the Ask sheet. */
  onAsk: () => void;
}) {
  const { data, isLoading, error } = useTranscript(videoId, view);
  const segments = useMemo(() => data?.segments ?? [], [data]);
  const blocks = useMemo(() => buildBlocks(segments, chapters), [segments, chapters]);
  const long = segments.length > 0 && segments[segments.length - 1].start >= 3600;
  // Only when the sentence changes (H1)
  const activeId = usePlayerTimeSelector(player, (t) => segments[activeSegmentIndex(segments, t)]?.segment_id ?? null);
  const box = useRef<HTMLDivElement>(null);
  const roving = useRovingFocus<HTMLDivElement>({ orientation: "vertical", selector: "[data-para-time]" });
  const [picked, setPicked] = useState<Picked | null>(null);
  const [translating, setTranslating] = useState<string[] | null>(null);
  const [manualAt, setManualAt] = useState<number | null>(null);

  // The learner scrolled by hand: stop following for 5 s (the rule the transcript tab uses), with "Back to now".
  useEffect(() => {
    const mark = () => setManualAt(Date.now());
    const key = (e: KeyboardEvent) => { if (["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End"].includes(e.key)) mark(); };
    window.addEventListener("wheel", mark, { passive: true });
    window.addEventListener("touchmove", mark, { passive: true });
    window.addEventListener("keydown", key);
    return () => { window.removeEventListener("wheel", mark); window.removeEventListener("touchmove", mark); window.removeEventListener("keydown", key); };
  }, []);
  useEffect(() => {
    if (manualAt === null) return;
    const id = window.setTimeout(() => setManualAt(null), AUTOSCROLL_PAUSE_MS);
    return () => window.clearTimeout(id);
  }, [manualAt]);
  const paused = manualAt !== null;

  // Keep the sentence playing now in the middle third of the window.
  const follow = (force = false) => {
    if (!activeId) return;
    const el = box.current?.querySelector<HTMLElement>(`[data-segment-id="${activeId}"]`);
    if (!el) return;
    const region = visibleRegion(el);
    const third = (region.bottom - region.top) / 3;
    const r = el.getBoundingClientRect();
    if (force || r.top < region.top + third || r.bottom > region.bottom - third) {
      el.scrollIntoView({ block: "center", behavior: window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    }
  };
  useEffect(() => { if (!paused) follow(); }, [activeId, paused]); // eslint-disable-line react-hooks/exhaustive-deps

  const noSpeech = !isLoading && !error && data && segments.length === 0;
  return (
    <div className="flex min-h-full flex-col" data-testid="reading-mode">
      <div className="page flex-1 pt-8 pb-16">
        <article aria-label={tx("Transcript of {title}", { title })} className="relative mx-auto w-full max-w-[65ch]" ref={box}
          onMouseUp={() => window.setTimeout(() => setPicked(pick(box.current)), 0)}
          onKeyUp={(e) => { if (e.shiftKey) setPicked(pick(box.current)); if (e.key === "Escape") setPicked(null); }}>
          {picked ? (
            <SelectionToolbar
              picked={picked}
              onExplain={() => { onExplain(picked.text, picked.t); setPicked(null); }}
              onTranslate={() => { setTranslating(picked.ids); setPicked(null); }}
              onQuote={() => { onQuote(picked.text, picked.t); setPicked(null); window.getSelection()?.removeAllRanges(); }}
            />
          ) : null}

          <div role="group" aria-label={tx("Transcript view")} className="mb-8 flex flex-wrap gap-x-6 gap-y-2">
            {VIEWS.map((v) => (
              <Button
                key={v.view} variant="text" size="sm" aria-pressed={view === v.view} onClick={() => onView(v.view)}
                className={cn(view === v.view && "font-semibold no-underline")}
              ><span lang={v.lang}>{v.label}</span></Button>
            ))}
          </div>

          {data?.status === "translating" ? <div className="mb-8"><Notice>{tx("Translating the transcript. The original is shown until it is ready.")}</Notice></div> : null}
          {error ? <div className="mb-8"><Notice tone="danger">{messageFor(error instanceof ApiError ? error.code : null, tx("The transcript did not load. Reload the page."))}</Notice></div> : null}
          {translating ? <div className="mb-8"><TranslatePanel videoId={videoId} ids={translating} onClose={() => setTranslating(null)} /></div> : null}

          {isLoading ? (
            <div aria-hidden data-testid="reading-skeleton" className="flex flex-col gap-3">
              <Skeleton className="h-6 w-1/2" />
              {Array.from({ length: 10 }, (_, i) => <Skeleton key={i} className="h-4" style={{ width: `${70 + ((i * 17) % 30)}%` }} />)}
            </div>
          ) : null}
          <p className="sr-only" role="status">{isLoading ? tx("Loading the transcript") : ""}</p>

          {noSpeech ? (
            <div className="border-t-[1.5px] border-rule-strong py-8">
              <p className="t-body">{tx("This lecture has no speech to read.")}</p>
              <div className="mt-6"><Button variant="secondary" onClick={onShowVideo}>{tx("Watch")}</Button></div>
            </div>
          ) : null}

          <div ref={roving.ref} onKeyDown={roving.onKeyDown} onFocus={roving.onFocus}>
            {blocks.map((block) => (
              <section
                key={block.key} data-testid="reading-block" aria-label={block.title ?? undefined} className="mb-12"
                style={{ contentVisibility: "auto", containIntrinsicSize: "auto 600px" }}
              >
                <div className="flex flex-col gap-3 border-b border-rule pb-4 mb-6">
                  <button type="button" className="t-eyebrow tabular inline-target self-start text-left hover:text-ink" onClick={() => onSeek(block.start)}>{formatTime(block.start, long)}</button>
                  {block.title ? <h2 className="t-title" lang={langAttr(block.paragraphs[0]?.segments[0]?.language)}>{block.title}</h2> : null}
                </div>
                {block.paragraphs.map((p) => <ParagraphView key={p.segments[0].segment_id} paragraph={p} activeId={activeId} long={long} onSeek={onSeek} />)}
              </section>
            ))}
          </div>
        </article>
        {paused && activeId ? (
          <Button size="sm" className="fixed bottom-20 left-1/2 z-30 -translate-x-1/2" onClick={() => { setManualAt(null); follow(true); }}>{tx("Back to now")}</Button>
        ) : null}
      </div>
      <MiniPlayer player={player} onAsk={onAsk} onShowVideo={onShowVideo} />
    </div>
  );
}
