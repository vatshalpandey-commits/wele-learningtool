import type { FrameSummary } from "@/contracts/_generated";
import { Dialog, DialogContent } from "@/design";
import { formatTime } from "@/lib/format";
import { tx } from "@/i18n";

/**
 * "Slides only" (ADR-0018; AUDIT_AND_UI_BLUEPRINT 6.10): every slide of the lecture in a full-window grid, the time under
 * each. A click goes to that moment and closes the grid.
 */
export function SlidesOnly({ open, onOpenChange, title, frames, onSeek }: {
  open: boolean; onOpenChange: (open: boolean) => void; videoId?: string; title: string; frames: FrameSummary[]; onSeek: (t: number) => void;
}) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent full title={tx("Slides: {title}", { title })}>
        <ol className="grid grid-cols-[repeat(auto-fill,240px)] gap-6" data-testid="slides-only">
          {frames.map((f, i) => (
            <li key={f.frame_id}>
              <button type="button" className="flex w-60 flex-col gap-2 text-left" onClick={() => { onOpenChange(false); onSeek(f.span_start); }}
                aria-label={tx("Slide {v1}, play from {v2}", { v1: i + 1, v2: formatTime(f.span_start) })}>
                <img src={f.thumb_url} alt="" loading="lazy" className="aspect-video w-60 rounded-sm bg-surface object-cover hover:outline-1 hover:outline-ink" />
                <span className="t-small tabular">{formatTime(f.span_start)}</span>
              </button>
            </li>
          ))}
        </ol>
      </DialogContent>
    </Dialog>
  );
}
