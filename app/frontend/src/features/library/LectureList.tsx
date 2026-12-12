import { useWindowVirtualizer } from "@tanstack/react-virtual";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { VideoSummary } from "@/contracts/_generated";
import { AccordionList } from "@/design";
import type { Resume } from "@/lib/store/resume";
import { LectureRow } from "./LectureRow";
import { tx } from "@/i18n";

/** Beyond this many rows only the visible ones are rendered (LIBRARY_DASHBOARD "Size"). */
export const VIRTUALIZE_ABOVE = 60;
const ROW_ESTIMATE = 104; // 54 px thumbnail + duration + 24 px padding each side, before measuring

interface ListProps {
  videos: VideoSummary[]; resumes: Record<string, Resume>; selecting: boolean; selected: Set<string>; onSelect: (id: string, shift: boolean) => void;
  /** Called when the end of the list comes within 600 px of the viewport, to load the next page (M1). */
  onReachEnd?: () => void;
}

/** The lectures as hairline rows; above 60 of them a window virtualiser renders only the visible rows. */
export function LectureList(props: ListProps) {
  const { videos, onReachEnd } = props;
  return (
    <>
      {videos.length > VIRTUALIZE_ABOVE ? <VirtualRows {...props} /> : <PlainRows {...props} />}
      <ListEnd onReachEnd={onReachEnd} />
    </>
  );
}

function PlainRows({ videos, resumes, selecting, selected, onSelect }: ListProps) {
  return (
    <AccordionList roving={!selecting} className="border-t-0" aria-label={tx("Your lectures")}>
      {videos.map((v) => <LectureRow key={v.video_id} video={v} resume={resumes[v.video_id]} selecting={selecting} selected={selected.has(v.video_id)} onSelect={onSelect} />)}
    </AccordionList>
  );
}

function VirtualRows({ videos, resumes, selecting, selected, onSelect }: ListProps) {
  const ref = useRef<HTMLDivElement>(null);
  // M3: the list's distance from the top of the document is measured after layout and again when its parent resizes,
  // never read during render (the ref is still empty on the first one).
  const [margin, setMargin] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => setMargin(Math.round(el.getBoundingClientRect().top + window.scrollY));
    measure();
    if (typeof ResizeObserver === "undefined" || !el.parentElement) return;
    const observer = new ResizeObserver(measure);
    observer.observe(el.parentElement);
    return () => observer.disconnect();
  }, []);
  const virtualizer = useWindowVirtualizer({ count: videos.length, estimateSize: () => ROW_ESTIMATE, overscan: 6, scrollMargin: margin });
  return (
    <div ref={ref}>
      <AccordionList roving={!selecting} className="relative border-t-0" aria-label={tx("Your lectures")} data-testid="virtual-list" style={{ height: virtualizer.getTotalSize() }}>
        {virtualizer.getVirtualItems().map((item) => {
          const v = videos[item.index];
          return (
            <LectureRow
              key={v.video_id} video={v} resume={resumes[v.video_id]} selecting={selecting} selected={selected.has(v.video_id)} onSelect={onSelect}
              rowProps={{
                ref: virtualizer.measureElement, "data-index": item.index,
                style: { position: "absolute", top: 0, left: 0, width: "100%", transform: `translateY(${item.start - margin}px)` },
              }}
            />
          );
        })}
      </AccordionList>
    </div>
  );
}

/** The sentinel after the last row: when it comes near the viewport, the next page is loaded (M1). */
function ListEnd({ onReachEnd }: { onReachEnd?: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  const callback = useRef(onReachEnd);
  callback.current = onReachEnd;
  const active = !!onReachEnd;
  useEffect(() => {
    const el = ref.current;
    if (!el || !active) return;
    if (typeof IntersectionObserver === "undefined") { callback.current?.(); return; } // no observer: load as before
    const observer = new IntersectionObserver((entries) => { if (entries.some((e) => e.isIntersecting)) callback.current?.(); }, { rootMargin: "600px" });
    observer.observe(el);
    return () => observer.disconnect();
  }, [active]);
  return <div ref={ref} aria-hidden data-testid="list-end" />;
}
