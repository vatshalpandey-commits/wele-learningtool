import type { TranscriptView } from "@/api/keys";
import type { TranscriptSegment } from "@/contracts/_generated";
import { Button } from "@/design";
import { formatTime, langAttr } from "@/lib/format";
import { cn } from "@/lib/utils";
import { tx } from "@/i18n";

/**
 * One transcript line (AUDIT_AND_UI_BLUEPRINT 5.6.11): a time button (64 px) and the text. The line playing now has the
 * surface background and an accent dot before its time; a cited line has a 2 px accent rule on its left; a line the
 * recogniser was unsure of is underlined with dots and says "unsure"; an edited line says "edited".
 */
export function SegmentRow({ segment, active, highlighted, view, onSeek, onEdit, long, tabbable }: {
  segment: TranscriptSegment; active: boolean; highlighted: boolean; view: TranscriptView; onSeek: () => void; onEdit: () => void; long: boolean;
  /** Only one line is in the tab order; arrow keys move between lines (one tab stop for the whole transcript). */
  tabbable: boolean;
}) {
  const lang = langAttr(segment.language);
  const lowConfidence = segment.confidence !== null && segment.confidence < 0.5;
  return (
    <div
      className={cn("group flex items-start gap-4 border-s-2 border-transparent px-2 py-2", active && "bg-surface", highlighted && "border-accent")}
      data-testid="segment" data-segment-id={segment.segment_id} data-start={segment.start} data-active={active || undefined} data-highlighted={highlighted || undefined}
    >
      <button
        type="button" tabIndex={tabbable ? 0 : -1} data-row-start onClick={onSeek} aria-label={tx("Play from {v1}", { v1: formatTime(segment.start, long) })}
        className={cn("t-small tabular inline-target flex w-16 shrink-0 items-center gap-2 pt-0.5 text-left whitespace-nowrap hover:text-ink", active && "font-semibold text-ink")}
      >
        {active ? <span className="size-2 shrink-0 rounded-full bg-accent" aria-hidden /> : null}
        {formatTime(segment.start, long)}
      </button>
      <p lang={lang} className={cn("min-w-0 flex-1 cursor-pointer text-base text-ink", lowConfidence && "underline decoration-warning decoration-dotted underline-offset-4")}
        onClick={() => { if (!window.getSelection()?.toString().trim()) onSeek(); } /* selecting text is not a click to seek */}
        title={lowConfidence ? tx("Low recognition confidence") : undefined}>
        {lowConfidence ? <span className="sr-only">{tx("Low recognition confidence:")}{" "}</span> : null}
        {segment.text}
        {lowConfidence ? <span aria-hidden className="t-small ms-2 text-warning">{tx("unsure")}</span> : null}
        {segment.corrected ? <span className="t-small ms-2">{tx("edited")}</span> : null}
      </p>
      {view === "orig" ? (
        <Button variant="text" size="sm" className="focus-visible:opacity-100 group-hover:opacity-100 [@media(hover:hover)]:opacity-0"
          aria-label={tx("Edit the text at {v1}", { v1: formatTime(segment.start, long) })} tabIndex={tabbable ? 0 : -1} onClick={onEdit}>{tx("Edit")}</Button>
      ) : null}
    </div>
  );
}
