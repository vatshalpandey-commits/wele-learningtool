import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { useFrame } from "@/api/hooks";
import type { FrameSummary } from "@/contracts/_generated";
import { Button } from "@/design";
import { formatTime, langAttr } from "@/lib/format";
import { activeFrame } from "./player/sync";
import { usePlayerTimeSelector, type PlayerApi } from "./player/usePlayer";
import { tx } from "@/i18n";

function CopyBlock({ label, text, lang, mono }: { label: string; text: string; lang?: string; mono?: boolean }) {
  return (
    <section className="flex flex-col gap-2">
      <div className="flex items-center justify-between gap-4">
        <h2 className="t-small font-semibold text-ink">{label}</h2>
        <Button variant="text" size="sm" aria-label={tx("Copy {label}", { label })} onClick={() => { void navigator.clipboard?.writeText(text).then(() => toast.success(tx("Copied")), () => toast.error(tx("Could not copy"))); }}>{tx("Copy")}</Button>
      </div>
      <pre lang={lang} className={`max-h-48 overflow-auto rounded-sm bg-surface p-2 whitespace-pre-wrap text-ink ${mono ? "t-mono" : "t-small"}`}>{text}</pre>
    </section>
  );
}

/**
 * The Slides tab (AUDIT_AND_UI_BLUEPRINT 6.2): the slide on screen (or the pinned one), its kind as an eyebrow and its
 * time range, then Previous, Next, Pin, Look closer and Slides only as text buttons. Clicking the slide zooms it to 200 %
 * in a scroll box (the wheel and a pinch zoom further). Under it, the description, the text on the slide, its code and
 * what was said. The arrow keys step through the slides while the panel has focus.
 */
export function SlideTab({ videoId, player, frames, pinnedId, onPin, onSelect, onLookCloser, onSlidesOnly }: {
  videoId: string; player: Pick<PlayerApi, "store">; frames: FrameSummary[];
  /** A pinned slide stays when the video moves on; otherwise the slide on screen is shown. */
  pinnedId: string | null; onPin: (frameId: string | null) => void; onSelect: (f: FrameSummary) => void;
  onLookCloser: (f: FrameSummary) => void; onSlidesOnly?: () => void;
}) {
  const playing = usePlayerTimeSelector(player, (t) => activeFrame(frames, t)); // only when the slide changes (H1)
  const frame = frames.find((f) => f.frame_id === pinnedId) ?? playing;
  const pinned = !!pinnedId && pinnedId === frame?.frame_id;
  const detail = useFrame(videoId, frame?.frame_id ?? null);
  const [zoom, setZoom] = useState(false);
  const [scale, setScale] = useState(1); // wheel and pinch zoom (ADR-0018)
  const zoomBox = useRef<HTMLButtonElement>(null);
  // The wheel zooms a zoomed slide. React's wheel listener is passive, so the page would scroll too: listen natively.
  useEffect(() => {
    const el = zoomBox.current;
    if (!el || !zoom) return;
    const onWheel = (e: WheelEvent) => { e.preventDefault(); setScale((s) => Math.min(4, Math.max(1, s * (e.deltaY < 0 ? 1.15 : 0.87)))); };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [zoom]);
  if (!frame) return <p className="t-body">{tx("No slide is on screen at this moment.")}</p>;
  const index = frames.findIndex((f) => f.frame_id === frame.frame_id);
  const d = detail.data;
  const go = (delta: number) => { const next = frames[index + delta]; if (next) { setScale(1); onSelect(next); } };
  return (
    // Arrow keys step through the slides while the slide panel has focus (the lecture's arrows seek everywhere else).
    <div className="flex flex-col gap-6" data-testid="slide-panel"
      onKeyDown={(e) => {
        const tag = (e.target as HTMLElement).tagName;
        if (tag === "INPUT" || tag === "TEXTAREA") return;
        if (e.key === "ArrowRight" || e.key === "ArrowLeft") { e.preventDefault(); e.stopPropagation(); go(e.key === "ArrowRight" ? 1 : -1); }
      }}>
      <div className="flex flex-col gap-2">
        <p className="t-eyebrow">{frame.visual_kind}</p>
        <p className="t-small tabular">{frame.start_hms.replace(/^00:/, "")} to {frame.end_hms.replace(/^00:/, "")}</p>
      </div>
      <div className="flex flex-wrap items-center gap-6">
        <Button variant="text" size="sm" disabled={index <= 0} onClick={() => onSelect(frames[index - 1])} aria-keyshortcuts=",">{tx("Previous")}</Button>
        <Button variant="text" size="sm" disabled={index < 0 || index >= frames.length - 1} onClick={() => onSelect(frames[index + 1])} aria-keyshortcuts=".">{tx("Next")}</Button>
        <Button variant="text" size="sm" aria-pressed={pinned} onClick={() => onPin(pinned ? null : frame.frame_id)}>{pinned ? tx("Unpin") : tx("Pin")}</Button>
        <Button variant="text" size="sm" onClick={() => onLookCloser(frame)}>{tx("Look closer")}</Button>
        {onSlidesOnly ? <Button variant="text" size="sm" onClick={onSlidesOnly}>{tx("Slides only")}</Button> : null}
      </div>
      {pinned ? <p className="t-small" role="status">{tx("Pinned. It no longer follows the video.")}</p> : null}
      <button
        type="button" ref={zoomBox} onClick={() => { setZoom(!zoom); setScale(1); }} aria-label={zoom ? tx("Zoom out") : tx("Zoom in")}
        className={`relative overflow-auto rounded-sm bg-surface ${zoom ? "max-h-[60dvh] cursor-zoom-out" : "cursor-zoom-in"}`}
        style={{ touchAction: zoom ? "pinch-zoom" : undefined }}
      >
        <img src={frame.image_url} alt={d?.description_en ?? `Slide at ${formatTime(frame.span_start)}`} className={zoom ? "max-w-none origin-top-left" : "mx-auto max-h-72 w-auto"}
          style={zoom ? { width: `${200 * scale}%` } : undefined} />
      </button>
      {d ? (
        <>
          <p lang="en" className="t-body text-ink">{d.description_en}</p>
          {d.ocr?.text ? <CopyBlock label={tx("Text on the slide")} text={d.ocr.text} lang={langAttr(d.ocr.language)} /> : null}
          {d.code_text ? <CopyBlock label={tx("Code")} text={d.code_text} mono /> : null}
          {d.spoken_context_en ? <section className="flex flex-col gap-2"><h2 className="t-small font-semibold text-ink">{tx("What was said")}</h2><p lang="en" className="t-body">{d.spoken_context_en}</p></section> : null}
        </>
      ) : detail.isLoading ? <p className="t-small" role="status">{tx("Loading the slide…")}</p> : null}
    </div>
  );
}
