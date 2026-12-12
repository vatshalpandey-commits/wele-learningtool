import type { KeyboardEvent } from "react";
import type { FrameSummary } from "@/contracts/_generated";
import { ROVING_ITEM, useRovingFocus } from "@/design";
import { formatTime } from "@/lib/format";
import { activeFrame } from "./player/sync";
import { usePlayerTimeSelector, type PlayerApi } from "./player/usePlayer";
import { tx } from "@/i18n";

/**
 * The slide thumbnails under the seek bar. The one on screen (or the pinned one) is selected; it re-renders only when the
 * slide changes (H1). It is one tab stop (H5): a listbox whose arrows, Home and End move between slides, and Enter or
 * Space opens one.
 */
export function SlideStrip({ player, frames, pinnedId, onOpen }: {
  player: Pick<PlayerApi, "store">; frames: FrameSummary[]; pinnedId: string | null; onOpen: (frame: FrameSummary) => void;
}) {
  const playing = usePlayerTimeSelector(player, (t) => activeFrame(frames, t)?.frame_id ?? null);
  const shown = frames.some((f) => f.frame_id === pinnedId) ? pinnedId : playing;
  const roving = useRovingFocus<HTMLUListElement>({ orientation: "horizontal" });
  const onKeyDown = (event: KeyboardEvent<HTMLUListElement>) => {
    roving.onKeyDown(event);
    if (event.defaultPrevented || (event.key !== "Enter" && event.key !== " ")) return;
    const frame = frames.find((f) => f.frame_id === (event.target as HTMLElement).dataset.frame);
    if (!frame) return;
    event.preventDefault();
    onOpen(frame);
  };
  return (
    <ul
      ref={roving.ref} onKeyDown={onKeyDown} onFocus={roving.onFocus}
      role="listbox" aria-label={tx("Slides")} aria-orientation="horizontal" data-testid="slide-strip" className="mt-4 flex gap-2 overflow-x-auto p-1"
    >
      {frames.map((f) => (
        <li
          key={f.frame_id} role="option" aria-selected={shown === f.frame_id} aria-label={tx("Slide at {v1}", { v1: formatTime(f.span_start) })}
          {...{ [ROVING_ITEM]: "" }} data-frame={f.frame_id} onClick={() => onOpen(f)}
          className={`block shrink-0 cursor-pointer rounded-sm outline-offset-2 ${shown === f.frame_id ? "outline-2 outline-ink" : "hover:outline-1 hover:outline-ink"}`}
        >
          <img src={f.thumb_url} alt="" loading="lazy" width={96} height={54} className="h-[54px] w-24 rounded-sm object-cover" />
        </li>
      ))}
    </ul>
  );
}
