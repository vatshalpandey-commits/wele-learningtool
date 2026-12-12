import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { toast } from "sonner";
import { ApiError, api } from "@/api/client";
import { useCancelJob, useJobDetail, useVideo } from "@/api/hooks";
import { keys } from "@/api/keys";
import type { LeaseWait } from "@/api/sseCache";
import type { Job, JobStage, JobStatus } from "@/contracts/_generated";
import { AccordionRow, Button, ConfirmDialog, Details, Notice, Progress, StatusDot, type StatusTone } from "@/design";
import { formatEta } from "@/lib/format";
import { messageFor } from "@/lib/messages";
import { JOB_WORDS, STAGE_LABELS, USER_STAGES } from "./words";
import { N, translated, tx } from "@/i18n";

type TrackState = "done" | "running" | "failed" | "pending";

/** One of the four user-facing stages from the per-stage rows of a job. */
export function trackState(stageNames: string[], stages: JobStage[]): { state: TrackState; done: number; total: number } {
  const mine = stages.filter((s) => stageNames.includes(s.stage));
  if (mine.length === 0) return { state: "pending", done: 0, total: 0 };
  const latest = new Map<string, JobStage>();
  for (const s of mine) latest.set(s.stage, s); // rows arrive oldest attempt first
  const rows = [...latest.values()];
  const done = rows.reduce((n, s) => n + (s.items_done ?? 0), 0);
  const total = rows.reduce((n, s) => n + (s.items_total ?? 0), 0);
  if (rows.some((s) => s.status === "failed")) return { state: "failed", done, total };
  if (rows.some((s) => s.status === "running")) return { state: "running", done, total };
  if (rows.length === stageNames.length && rows.every((s) => s.status === "succeeded" || s.status === "skipped")) return { state: "done", done, total };
  return { state: rows.every((s) => s.status === "pending") ? "pending" : "running", done, total };
}

const TRACK_TONE: Record<TrackState, StatusTone> = { done: "done", running: "working", failed: "failed", pending: "waiting" };
const TRACK_WORDS: Record<TrackState, string> = { done: "done", running: "in progress", failed: "did not finish", pending: "not started" };

/** The four steps of getting a lecture ready: Video, Speech, Slides, Search (ADR-0018), each a status dot and its words. */
function StageTrack({ job }: { job: Job }) {
  const { data } = useJobDetail(job.job_id, job.job_type === "ingest" || job.job_type === "rerun_stage");
  if (!data) return null;
  return (
    <ol className="m-0 flex list-none flex-wrap gap-x-6 gap-y-2 p-0" aria-label={tx("Steps")} data-testid="stage-track">
      {USER_STAGES.map((stage) => {
        const t = trackState(stage.stages, data.stages);
        return (
          <li key={stage.id} data-state={t.state}>
            <StatusDot tone={TRACK_TONE[t.state]}>
              <span>
                {stage.label}
                {t.state === "running" && t.total > 0 ? <span className="tabular"> {Math.round((t.done / t.total) * 100)}%</span> : null}
                <span className="sr-only"> {TRACK_WORDS[t.state]}</span>
              </span>
            </StatusDot>
          </li>
        );
      })}
    </ol>
  );
}

function DetailsTable({ jobId }: { jobId: string }) {
  const { data } = useJobDetail(jobId);
  if (!data) return <p className="t-small" role="status">{tx("Loading…")}</p>;
  return (
    <table className="t-small w-full text-left">
      <thead className="text-ink">
        <tr className="border-b border-rule">
          <th scope="col" className="py-2 pe-4 font-medium">{tx("Step")}</th><th scope="col" className="pe-4 font-medium">{tx("Status")}</th><th scope="col" className="pe-4 font-medium">{tx("Time")}</th>
          <th scope="col" className="pe-4 font-medium">{tx("Waited for the graphics card")}</th><th scope="col" className="font-medium">{tx("Graphics memory")}</th>
        </tr>
      </thead>
      <tbody>
        {data.stages.map((s) => (
          <tr key={`${s.stage}-${s.attempt}`} className="border-b border-rule">
            <td className="py-2 pe-4">{s.stage}{s.attempt > 1 ? ` (try ${s.attempt})` : ""}</td>
            <td className="pe-4">{s.reused ? "reused" : s.status}</td>
            <td className="tabular pe-4">{s.duration_ms != null ? `${(s.duration_ms / 1000).toFixed(1)} s` : ""}</td>
            <td className="tabular pe-4">{s.lease_wait_ms ? `${(s.lease_wait_ms / 1000).toFixed(1)} s` : ""}</td>
            <td className="tabular">{s.peak_vram_mb != null ? `${s.peak_vram_mb} MB` : ""}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

const WORDS: Record<JobStatus, string> = translated({
  queued: N("Waiting for its turn"), running: N("Working"), awaiting_input: N("Needs your decision"), succeeded: N("Done"), failed: N("Did not finish"), cancelled: N("Stopped"),
});
const TONE: Record<JobStatus, StatusTone> = { queued: "waiting", running: "working", awaiting_input: "attention", succeeded: "done", failed: "failed", cancelled: "waiting" };

/** "today 14:02", "yesterday 09:30" or "12 Nov 14:02", from a timestamp. */
export function whenText(iso: string | null | undefined, now = new Date()): string {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  const clock = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
  const days = Math.round((new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() - new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()) / 86_400_000);
  if (days === 0) return `today ${clock}`;
  if (days === 1) return `yesterday ${clock}`;
  return `${d.toLocaleDateString([], { day: "numeric", month: "short" })} ${clock}`;
}

/** What Stop does to the work so far (ADR-0033). */
function stopText(jobType: string): string {
  if (jobType === "ingest" || jobType === "rerun_stage") return tx("It stops after the current step. What it made so far is thrown away.");
  if (jobType === "model_setup") return tx("It stops within a minute. Models already downloaded are kept.");
  return tx("It stops at its next safe point.");
}

/** `onRemove` (Activity, ADR-0030): a finished row offers "Remove from this list". A task still in progress shows Stop in
 * its row, without opening the details (ADR-0033). */
export function JobRow({ job, title: known, onRemove }: { job: Job; title?: string; onRemove?: () => void }) {
  // M2: a lecture beyond the loaded pages of the library is named by its own title, fetched for this row.
  const fetched = useVideo(job.video_id ?? "", !known && !!job.video_id);
  const kind = JOB_WORDS[job.job_type] ?? job.job_type.replace(/_/g, " ");
  const title = known ?? fetched.data?.video.title ?? kind;
  const qc = useQueryClient();
  const [confirm, setConfirm] = useState(false);
  const cancel = useCancelJob();
  const lease = useQuery<LeaseWait | undefined>({ queryKey: keys.lease(job.job_id), queryFn: () => undefined, enabled: false });
  const active = job.status === "queued" || job.status === "running" || job.status === "awaiting_input";
  const ingest = job.job_type === "ingest" || job.job_type === "rerun_stage";
  const retry = async () => {
    try {
      if (job.video_id) await api.post(`/videos/${job.video_id}/retry`);
      void qc.invalidateQueries({ queryKey: keys.jobs });
      void qc.invalidateQueries({ queryKey: keys.videos });
    } catch (error) {
      toast.error(messageFor(error instanceof ApiError ? error.code : null, tx("It did not start again. Try once more.")));
    }
  };
  const stage = job.current_stage ? (STAGE_LABELS[job.current_stage] ?? job.current_stage) : null;
  const percent = `${Math.round(job.progress * 100)}%`;
  const meta = (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <StatusDot tone={TONE[job.status]}>
          <span className="tabular">
            {WORDS[job.status]}
            {job.status === "succeeded" ? ` · ${whenText(job.finished_at)}` : ""}
            {active && stage ? ` · ${stage}` : ""}
            {active ? ` · ${percent}${job.eta_s != null ? ` · about ${formatEta(job.eta_s)} left` : ""}` : ""}
          </span>
        </StatusDot>
        {!ingest && title !== kind ? <span>{kind}</span> : null}
        {active ? (
          <Button variant="text" size="sm" onClick={() => setConfirm(true)} aria-label={tx("Stop {title}", { title })} data-testid="job-stop">{tx("Stop")}</Button>
        ) : null}
        {lease.data?.waiting ? (
          <span role="status">{tx("Waiting for the graphics card, busy with {what}", { what: lease.data.holderTitle ? `"${lease.data.holderTitle}"` : tx("a question") })}</span>
        ) : null}
      </div>
      {ingest ? <StageTrack job={job} /> : null}
      {active ? <Progress value={job.progress} label={tx("{title} progress", { title })} showValue={false} className="max-w-sm" /> : null}
    </div>
  );
  const body = (
    <div className="flex flex-col items-start gap-4 pt-1">
      {job.error ? (
        <div className="flex flex-col gap-2">
          <Notice tone="danger">
            {job.error.stage ? `${STAGE_LABELS[job.error.stage] ?? "A step"} did not finish. ` : ""}{messageFor(job.error.code, job.error.message)}
            {job.error.retryable && job.status === "queued" ? " WeLe tries again by itself." : ""}
          </Notice>
          <Details code={job.error.code}>{job.error.message}</Details>
        </div>
      ) : null}
      <div className="w-full overflow-x-auto"><DetailsTable jobId={job.job_id} /></div>
      <div className="flex flex-wrap gap-x-6 gap-y-3">
        {job.status === "failed" && job.video_id ? <Button variant="text" size="sm" onClick={retry}>{tx("Try again")}</Button> : null}
        {!active && onRemove ? <Button variant="text" size="sm" onClick={onRemove}>{tx("Remove from this list")}</Button> : null}
      </div>
    </div>
  );
  // The dialog renders in a portal, so the list item stays the only child of the list.
  return (
    <>
      <AccordionRow
        label={tx("Details of {title}", { title })} title={<span lang="en">{title}</span>} meta={meta} body={body} lazy defaultOpen={job.status === "failed"}
        liProps={{ "data-testid": "job-row", "data-status": job.status }}
      />
      <ConfirmDialog
        open={confirm} onOpenChange={setConfirm} title={tx("Stop this?")} description={stopText(job.job_type)}
        confirm={tx("Stop it")} cancel={tx("Keep going")} onConfirm={() => { cancel.mutate(job.job_id); setConfirm(false); }}
      />
    </>
  );
}
