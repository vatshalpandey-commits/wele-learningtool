import type { VideoSummary } from "@/contracts/_generated";
import { AccordionList, AccordionRow, IconCircle, Rule } from "@/design";
import { formatTime, langAttr } from "@/lib/format";
import { lectureFraction, readProgress } from "@/lib/store/progress";
import { resumePoint, type Resume } from "@/lib/store/resume";
import { useChaptersOf } from "./suggestions";
import { tx } from "@/i18n";

/**
 * Lectures that were started and not finished, most recent first, with the chapter they stopped in: up to three plain
 * rows (AUDIT_AND_UI_BLUEPRINT 6.1).
 */
export function ContinueSection({ videos, resumes }: { videos: VideoSummary[]; resumes: Record<string, Resume> }) {
  const started = videos
    .filter((v) => v.status === "ready" && resumePoint(resumes[v.video_id] ?? null) !== null)
    .sort((a, b) => resumes[b.video_id].at - resumes[a.video_id].at)
    .slice(0, 8);
  const chapters = useChaptersOf(started.filter((v) => v.chapters_ready).map((v) => v.video_id));
  // M16: a lecture whose chapters are all done is finished, wherever its last position was (F2)
  const finished = (v: VideoSummary) => {
    const list = chapters.find((q) => q.data?.video_id === v.video_id)?.data?.chapters ?? [];
    const { done, total } = lectureFraction(readProgress(v.video_id, v.duration_s), list, v.duration_s);
    return total > 0 && done === total;
  };
  const items = started.filter((v) => !finished(v)).slice(0, 3);
  if (items.length === 0) return null;
  const chapterAt = (v: VideoSummary, t: number) => {
    const found = chapters.find((q) => q.data?.video_id === v.video_id)?.data?.chapters ?? [];
    return found.find((c) => c.start <= t && t < c.end)?.title;
  };
  return (
    <section aria-labelledby="continue">
      <Rule strong />
      <h2 id="continue" className="t-eyebrow py-6">{tx("Continue")}</h2>
      <AccordionList className="border-t border-rule">
        {items.map((v) => {
          const resume = resumes[v.video_id];
          const chapter = chapterAt(v, resume.t);
          return (
            <AccordionRow
              key={v.video_id} label={v.title} headingLevel={3}
              lead={v.poster_url
                ? <img src={v.poster_url} alt="" loading="lazy" width={96} height={54} className="h-[54px] w-24 rounded-sm bg-surface object-cover" />
                : <div className="h-[54px] w-24 rounded-sm bg-surface" aria-hidden />}
              title={<span lang={langAttr(v.primary_language)}>{v.title}</span>} to={`/videos/${v.video_id}`}
              meta={
                <span className="tabular">
                  {chapter ? <><span data-testid="continue-chapter">{tx("In “{chapter}”", { chapter })}</span> · </> : <>{tx("From {time}", { time: formatTime(resume.t) })} · </>}
                  {formatTime(Math.max(0, resume.d - resume.t))} left
                </span>
              }
              trailing={<IconCircle icon="arrow-right" />}
              liProps={{ "data-testid": "continue-card" }}
            />
          );
        })}
      </AccordionList>
    </section>
  );
}
