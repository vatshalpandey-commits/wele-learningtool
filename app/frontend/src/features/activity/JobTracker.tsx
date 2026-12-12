import { type ReactNode, useState } from "react";
import { ApiError } from "@/api/client";
import { useJobs } from "@/api/hooks";
import type { Job, VideoSummary } from "@/contracts/_generated";
import { AccordionList, Button, Details, LectureRowSkeleton, Notice, Rule } from "@/design";
import { messageFor } from "@/lib/messages";
import { fixedLater, isFinished, useHiddenJobs } from "./hidden";
import { JobRow } from "./JobRow";
import { plural, tx } from "@/i18n";

/** The lecture's title when the loaded list has it; otherwise the row fetches it (M2). */
function titleFor(job: Job, videos: Map<string, VideoSummary>): string | undefined {
  return job.video_id ? videos.get(job.video_id)?.title : undefined;
}

const ACTIVE: Job["status"][] = ["running", "awaiting_input", "queued"];
const ORDER = { running: 0, awaiting_input: 1, queued: 2, failed: 3, succeeded: 4, cancelled: 5 } as const;

interface SectionProps {
  id: string;
  heading: string;
  jobs: Job[];
  videos: Map<string, VideoSummary>;
  action?: ReactNode;
  onRemove?: (jobId: string) => void;
}

function Section({ id, heading, jobs, videos, action, onRemove }: SectionProps) {
  if (jobs.length === 0) return null;
  return (
    <section aria-labelledby={id}>
      <Rule strong />
      <div className="flex items-center justify-between gap-4">
        <h2 id={id} tabIndex={-1} className="t-eyebrow py-6 outline-none">{heading}</h2>
        {action}
      </div>
      <AccordionList className="border-t border-rule">
        {jobs.map((job) => <JobRow key={job.job_id} job={job} title={titleFor(job, videos)} onRemove={onRemove ? () => onRemove(job.job_id) : undefined} />)}
      </AccordionList>
    </section>
  );
}

/**
 * Work in progress and finished work, as hairline rows (AUDIT_AND_UI_BLUEPRINT 6.4). Used by `/jobs` and by a lecture that
 * is still getting ready. `empty` is what to show when there is no work at all. `clearable` (Activity only, ADR-0030):
 * finished rows can be removed from the list, and failures a later run fixed are hidden; both can be shown again.
 */
export function JobTracker({ videos, empty, clearable = false }: { videos: Map<string, VideoSummary>; empty?: ReactNode; clearable?: boolean }) {
  const { data, isLoading, error, refetch } = useJobs();
  const { removed, remove } = useHiddenJobs();
  const [showHidden, setShowHidden] = useState(false);
  if (isLoading) return <div role="status" aria-label={tx("Loading the activity list")}>{Array.from({ length: 3 }, (_, i) => <LectureRowSkeleton key={i} />)}</div>;
  if (error) {
    const code = error instanceof ApiError ? error.code : null;
    return (
      <div className="flex flex-col gap-3">
        <Notice tone="danger" action={<Button variant="text" size="sm" onClick={() => void refetch()}>{tx("Try again")}</Button>}>
          {messageFor(code, tx("The activity list did not load."))}
        </Notice>
        <Details code={code}>{error.message}</Details>
      </div>
    );
  }
  const jobs = [...(data?.items ?? [])].sort((a, b) => ORDER[a.status] - ORDER[b.status] || b.created_at.localeCompare(a.created_at));
  const active = jobs.filter((j) => ACTIVE.includes(j.status));
  const finished = jobs.filter((j) => !ACTIVE.includes(j.status));
  const fixed = clearable ? fixedLater(jobs) : new Set<string>();
  const hidden = clearable ? finished.filter((j) => isFinished(j) && (removed.has(j.job_id) || fixed.has(j.job_id))) : [];
  const shown = showHidden ? finished : finished.filter((j) => !hidden.includes(j));
  if (jobs.length === 0 || (active.length === 0 && shown.length === 0 && hidden.length === 0)) return <>{empty ?? null}</>;
  // The button that was pressed goes with its row: focus moves to the list's heading, or to the hidden-entries line.
  const hideAndRefocus = (ids: string[]) => {
    remove(ids);
    requestAnimationFrame(() => (document.getElementById("finished") ?? document.querySelector<HTMLElement>("[data-testid=hidden-jobs] button"))?.focus());
  };
  const clear = clearable && shown.length > 0
    ? <Button variant="text" size="sm" onClick={() => { setShowHidden(false); hideAndRefocus(shown.map((j) => j.job_id)); }}>{tx("Clear finished")}</Button>
    : null;
  return (
    <div className="flex flex-col gap-16">
      {active.length === 0 && shown.length === 0 ? empty ?? null : null}
      <Section id="in-progress" heading={tx("In progress")} jobs={active} videos={videos} />
      <Section id="finished" heading={tx("Finished")} jobs={shown} videos={videos} action={clear} onRemove={clearable ? (id) => hideAndRefocus([id]) : undefined} />
      {hidden.length > 0 ? (
        <p className="t-small flex flex-wrap items-center gap-x-3" data-testid="hidden-jobs">
          <span role="status">{plural(hidden.length, "{count} older entry hidden", "{count} older entries hidden")}</span>
          <Button variant="text" size="sm" aria-expanded={showHidden} onClick={() => setShowHidden((v) => !v)}>
            {showHidden ? tx("Hide them again") : tx("Show them")}
          </Button>
        </p>
      ) : null}
    </div>
  );
}
