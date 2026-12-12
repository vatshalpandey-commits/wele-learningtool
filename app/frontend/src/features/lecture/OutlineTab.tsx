import { useEffect, useMemo, useState, type ReactNode } from "react";
import { ApiError } from "@/api/client";
import { useChapters, useFrames } from "@/api/hooks";
import type { Chapter, FrameSummary, SingleLanguage } from "@/contracts/_generated";
import { AccordionList, AccordionRow, Button, Details, LectureRowSkeleton, Notice, StatusDot } from "@/design";
import type { AskRequests } from "@/features/ask";
import { useCheckWriting } from "@/features/quiz";
import { formatTime } from "@/lib/format";
import { messageFor } from "@/lib/messages";
import { isDone, lectureFraction, toggleMarked } from "@/lib/store/progress";
import { useProgress } from "@/lib/useProgress";
import { usePlayerTimeSelector, type PlayerApi } from "./player/usePlayer";
import { tx } from "@/i18n";

/** The first slide that appears inside a chapter: the first frame with `chapter.start <= span_start < chapter.end` (F1). */
export function firstFrameOf(chapter: Pick<Chapter, "start" | "end">, frames: FrameSummary[]): FrameSummary | undefined {
  return frames.find((f) => f.span_start >= chapter.start && f.span_start < chapter.end);
}

/**
 * The Outline tab (I15; AUDIT_AND_UI_BLUEPRINT 6.2, F1, F2, F3): the whole-lecture summary, a line with how many chapters are
 * done, then the chapters as hairline accordion rows, one open at a time. The title seeks to the chapter; the plus button
 * opens it. The list is one tab stop: Up and Down move between rows, Home and End jump, Enter seeks, Space or Right opens,
 * Left closes.
 *
 * Optional props the lecture screen wires: `requests` for "Ask about this chapter"; `onCheck` for "Check yourself". The row of
 * the chapter whose check `renderCheck` returns is opened by itself, so "Check" shows the check in its row (F3).
 */
export function ChaptersTab({ videoId, lang, player, onSeek, renderCheck, requests, onCheck }: {
  videoId: string; lang: SingleLanguage; player: Pick<PlayerApi, "store">; onSeek: (t: number) => void;
  /** F3: the check for a chapter, shown in its open row. */
  renderCheck?: (chapter: Chapter) => ReactNode;
  /** F1: where "Ask about this chapter" sends its question (H2). */
  requests?: Pick<AskRequests, "push">;
  /** F3: starts a check on a chapter. Without it the button is not shown. */
  onCheck?: (chapter: Chapter) => void;
}) {
  const { data, isLoading, error } = useChapters(videoId, lang);
  const frames = useFrames(videoId);
  const progress = useProgress(videoId);
  const writing = useCheckWriting();
  const chapters = useMemo(() => data?.chapters ?? [], [data]);
  const [openId, setOpenId] = useState<string | null>(null);
  // The chapter playing now; this tab re-renders only when it changes (H1).
  const currentIndex = usePlayerTimeSelector(player, (t) => chapters.findIndex((c, i) => t >= c.start && (t < c.end || i === chapters.length - 1)));
  const checking = renderCheck ? chapters.find((c) => renderCheck(c) != null)?.chapter_id : undefined;
  useEffect(() => { if (checking) setOpenId(checking); }, [checking]);

  if (isLoading) return <div role="status" aria-label={tx("Loading the outline")}>{Array.from({ length: 3 }, (_, i) => <LectureRowSkeleton key={i} />)}</div>;
  if (error instanceof ApiError && error.status === 409) {
    const status = (error.details as { chapters_status?: string }).chapters_status;
    return <p className="t-body" role="status">{status === "failed" ? tx("An outline could not be made for this lecture.") : tx("The outline is still being made. It appears here when it is ready.")}</p>;
  }
  if (error) { // M9: a sentence for the learner; the code and the raw message only under Details
    const code = error instanceof ApiError ? error.code : null;
    return (
      <Notice tone="danger">
        <p>{messageFor(code, tx("Could not load the outline"))}</p>
        <Details code={code}>{error.message}</Details>
      </Notice>
    );
  }
  if (!data) return null;
  if (chapters.length === 0) return <p className="t-body" role="status">{tx("An outline could not be made for this lecture.")}</p>;

  const { done, total } = lectureFraction(progress, chapters);
  const slides = frames.data?.frames ?? [];
  return (
    <div className="flex flex-col gap-6">
      <p lang={data.language} className="t-body px-4">{data.video_summary}</p>
      <p className="t-small tabular px-4" data-testid="outline-progress">{done === total ? <StatusDot tone="done">{tx("{done} of {total} chapters", { done, total })}</StatusDot> : tx("{done} of {total} chapters", { done, total })}</p>
      <AccordionList roving ordered className="border-t border-rule" aria-label={tx("Chapters")}>
        {chapters.map((c, i) => {
          const current = i === currentIndex;
          const finished = isDone(progress, c);
          const marked = progress.marked.includes(Math.round(c.start));
          const frame = firstFrameOf(c, slides);
          const play = tx("Play from {time}", { time: formatTime(c.start) });
          return (
            <AccordionRow
              key={c.chapter_id}
              label={tx("More about {title}", { title: c.title })}
              headingLevel={3}
              lead={<span className="t-small tabular block w-14 cursor-pointer" onClick={() => onSeek(c.start)}>{formatTime(c.start)}</span>}
              leadWidth={56}
              title={<span lang={data.language}>{c.title}<span className="sr-only">{`, ${tx("play from {time}", { time: formatTime(c.start) })}`}</span></span>}
              onTitle={() => onSeek(c.start)}
              meta={finished ? <StatusDot tone="done">{tx("Done")}</StatusDot> : current ? <StatusDot tone="current">{tx("Playing now")}</StatusDot> : undefined}
              open={openId === c.chapter_id}
              onOpenChange={(open) => setOpenId(open ? c.chapter_id : null)}
              lazy
              className="[&>div]:mx-0" // the column scrolls: the row's 16 px bleed would make it scroll sideways
              liProps={{ "data-chapter": c.chapter_id, "data-done": finished || undefined, "aria-current": current || undefined }}
              body={
                <div className="flex flex-col items-start gap-4 pt-1">
                  <p lang={data.language} className="t-body">{c.summary}</p>
                  {frame ? <img src={frame.thumb_url} alt="" width={160} height={90} loading="lazy" className="h-[90px] w-40 rounded-sm bg-surface object-cover" /> : null}
                  <div className="flex flex-wrap gap-x-6 gap-y-3">
                    <Button variant="text" size="sm" onClick={() => onSeek(c.start)}>{play}</Button>
                    {requests ? <Button variant="text" size="sm" onClick={() => requests.push({ kind: "text", text: `Explain the chapter "${c.title}" of this lecture.`, atS: c.start })}>{tx("Ask about this chapter")}</Button> : null}
                    {onCheck ? <Button variant="text" size="sm" disabled={writing !== null} title={writing !== null ? "A check is already being written" : undefined} onClick={() => onCheck(c)}>{tx("Check yourself")}</Button> : null}
                    {marked || !finished ? <Button variant="text" size="sm" onClick={() => toggleMarked(videoId, c.start)}>{marked ? tx("Mark as not done") : tx("Mark as done")}</Button> : null}
                  </div>
                  {renderCheck?.(c)}
                </div>
              }
            />
          );
        })}
      </AccordionList>
    </div>
  );
}
