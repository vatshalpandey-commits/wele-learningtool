import { useState, type ReactNode } from "react";
import { Link, useNavigate } from "react-router-dom";
import { toast } from "sonner";
import { ApiError } from "@/api/client";
import { useChapters, useCreateExport, useRenameVideo, useVideoAction } from "@/api/hooks";
import { STATUS_HINTS } from "@/features/activity";
import type { VideoSummary } from "@/contracts/_generated";
import { AccordionRow, Button, Details, InlineEdit, Notice, StatusDot, type StatusTone } from "@/design";
import { formatEta, formatTime, langAttr, languageName } from "@/lib/format";
import { messageFor } from "@/lib/messages";
import { coverage, hasProgress, lectureFraction } from "@/lib/store/progress";
import { resumePoint, type Resume } from "@/lib/store/resume";
import { useProgress } from "@/lib/useProgress";
import { DeleteDialog } from "./DeleteDialog";
import { NearDuplicateDialog } from "./NearDuplicateDialog";
import { RenameDialog } from "./RenameDialog";
import { looksLikeFileName } from "./titles";
import { tx } from "@/i18n";

/** The 96 × 54 thumbnail with the duration under it (AUDIT_AND_UI_BLUEPRINT 6.1). No icon when there is no poster. */
function Thumb({ video }: { video: VideoSummary }) {
  return (
    <div className="flex w-24 flex-col gap-1">
      {video.poster_url
        ? <img src={video.poster_url} alt="" loading="lazy" decoding="async" width={96} height={54} className="h-[54px] w-24 rounded-sm bg-surface object-cover" />
        : <div className="h-[54px] w-24 rounded-sm bg-surface" aria-hidden />}
      {video.duration_s != null ? <span className="t-small tabular" aria-hidden>{formatTime(video.duration_s)}</span> : null}
    </div>
  );
}

/**
 * "3 of 7 chapters" (F2), shown once the learner has watched some of a lecture. Its chapters are fetched only then. A lecture
 * without chapters shows how much of it is done as a percentage. When every chapter is done the line carries a done dot.
 */
function ChapterProgress({ video }: { video: VideoSummary }) {
  const progress = useProgress(video.video_id, video.duration_s);
  const started = hasProgress(progress);
  const chapters = useChapters(video.video_id, "en", started && video.chapters_ready);
  if (!started) return null;
  const list = chapters.data?.chapters ?? [];
  if (list.length > 0) {
    const { done, total } = lectureFraction(progress, list);
    const text = `${done} of ${total} chapters`;
    return <span className="tabular" data-testid="chapter-progress">{done === total ? <StatusDot tone="done">{text}</StatusDot> : text}</span>;
  }
  if (video.chapters_ready && chapters.isLoading) return null;
  const { done, total } = lectureFraction(progress, [], video.duration_s);
  if (total <= 0) return null;
  const pct = done === total ? 100 : Math.round(coverage(progress, 0, video.duration_s ?? 0) * 100);
  return <span className="tabular" data-testid="chapter-progress">{pct === 100 ? <StatusDot tone="done">100%</StatusDot> : `${pct}%`}</span>;
}

/** The status part of the meta line: a dot and its words (5.6.3). A working status is followed by its percentage. */
function StatusLine({ video }: { video: VideoSummary }) {
  if (video.needs_input) return <StatusDot tone="attention">{tx("This looks like a lecture you already have. Open it to decide.")}</StatusDot>;
  if (video.status === "ready") return <ChapterProgress video={video} />;
  if (video.status === "failed") return <StatusDot tone="failed">{STATUS_HINTS.failed}</StatusDot>;
  const tone: StatusTone = video.status === "queued" ? "waiting" : "working";
  const eta = video.active_job?.eta_s != null ? ` · about ${formatEta(video.active_job.eta_s)} left` : "";
  const wait = video.active_job?.waiting_for_gpu ? " · waiting for the graphics card" : "";
  return <StatusDot tone={tone}><span className="tabular">{STATUS_HINTS[video.status]} · {Math.round(video.progress * 100)}%{eta}{wait}</span></StatusDot>;
}

/** What opens under the row: the summary, where to continue, and the actions on this one lecture. */
function Body({ video, resume, onDialog }: { video: VideoSummary; resume?: Resume; onDialog: (d: "rename" | "delete") => void }) {
  const navigate = useNavigate();
  const action = useVideoAction();
  const createExport = useCreateExport();
  const ready = video.status === "ready";
  const processing = video.status !== "ready" && video.status !== "failed" && !video.needs_input;
  const chapters = useChapters(video.video_id, langAttr(video.primary_language), ready && video.chapters_ready);
  const summary = chapters.data?.video_summary;
  const continueAt = ready ? resumePoint(resume ?? null) : null;
  const share = () =>
    createExport.mutate({ video_ids: [video.video_id], include_originals: false }, {
      onSuccess: () => { toast(tx("Making the share file")); navigate("/bundles"); },
      onError: (er) => toast.error(messageFor(er instanceof ApiError ? er.code : null, tx("The share file was not started. Try again."))),
    });
  return (
    <div className="flex flex-col items-start gap-4 pt-1">
      {video.status === "failed" && video.last_error ? (
        <div className="flex flex-col gap-2">
          <Notice tone="danger">{messageFor(video.last_error.code, video.last_error.message)}</Notice>
          <Details code={video.last_error.code}>{video.last_error.message}</Details>
        </div>
      ) : null}
      {summary ? <p className="t-body" lang={langAttr(video.primary_language)}>{summary}</p> : null}
      {continueAt !== null ? <Button asChild variant="secondary" size="sm"><Link to={`/videos/${video.video_id}`}>{tx("Continue from {time}", { time: formatTime(continueAt) })}</Link></Button> : null}
      <div className="flex flex-wrap gap-x-6 gap-y-3">
        <Button variant="text" size="sm" onClick={() => onDialog("rename")}>{tx("Rename")}</Button>
        {ready ? <Button variant="text" size="sm" disabled={createExport.isPending} onClick={share}>{tx("Share")}</Button> : null}
        {processing ? <Button variant="text" size="sm" disabled={action.isPending} onClick={() => action.mutate({ videoId: video.video_id, action: "cancel" })}>{tx("Stop getting it ready")}</Button> : null}
        {video.status === "failed" ? <Button variant="text" size="sm" disabled={action.isPending} onClick={() => action.mutate({ videoId: video.video_id, action: "retry" })}>{tx("Try again")}</Button> : null}
        <Button variant="text" size="sm" className="text-danger hover:text-danger" onClick={() => onDialog("delete")}>{tx("Delete")}</Button>
      </div>
    </div>
  );
}

export function LectureRow({ video, resume, selecting, selected, onSelect, rowProps }: {
  video: VideoSummary; resume?: Resume; selecting: boolean; selected: boolean; onSelect: (id: string, shift: boolean) => void;
  /** Extra attributes for the `<li>` (the virtualiser's measuring ref and position). */
  rowProps?: object;
}) {
  const rename = useRenameVideo();
  const [dialog, setDialog] = useState<"rename" | "delete" | "duplicate" | null>(null);
  const needsInput = !!video.needs_input;
  const language = video.languages.length > 1 ? "mixed" : (video.languages[0] ?? video.primary_language);
  const fileName = looksLikeFileName(video.title) && video.status !== "failed";
  const title: ReactNode = <span lang={langAttr(video.primary_language)}>{video.title}</span>;

  // The title's one action: select (in selection mode), decide (a near duplicate), open (ready), or see its progress.
  const target = video.status === "ready" ? `/videos/${video.video_id}` : "/jobs";
  const titleAction = selecting
    ? { onTitle: () => onSelect(video.video_id, false) }
    : needsInput
      ? { onTitle: () => setDialog("duplicate") }
      : { to: target };

  const lead: ReactNode = selecting ? (
    <label className="flex items-center gap-4">
      <input
        type="checkbox" className="size-5 shrink-0 accent-[var(--cta)]" checked={selected} aria-label={tx("Select {title}", { title: video.title })}
        onChange={() => undefined}
        onClick={(e) => onSelect(video.video_id, e.shiftKey)}
      />
      <Thumb video={video} />
    </label>
  ) : <Thumb video={video} />;

  const meta = (
    <span className="flex flex-wrap items-center gap-x-3 gap-y-1">
      {fileName ? (
        <InlineEdit value={video.title} label={tx("Lecture name")}
          onSave={(next) => rename.mutate({ videoId: video.video_id, title: next }, { onError: (er) => toast.error(messageFor(er instanceof ApiError ? er.code : null, tx("The name was not saved."))) })}>
          <span className="text-ink">{tx("Give this lecture a name")}</span>
        </InlineEdit>
      ) : null}
      {language ? <span lang={language === "mixed" ? "en" : language}>{languageName(language)}</span> : null}
      {video.duration_s != null ? <span className="tabular">{formatTime(video.duration_s)}</span> : null}
      <StatusLine video={video} />
    </span>
  );

  return (
    <>
      <AccordionRow
        label={tx("More about {title}", { title: video.title })}
        title={title}
        meta={meta}
        lead={lead}
        leadWidth={selecting ? 140 : 96}
        {...titleAction}
        defaultOpen={video.status === "failed"}
        lazy
        body={<Body video={video} resume={resume} onDialog={setDialog} />}
        liProps={{ ...rowProps, "data-testid": "video-card", "data-video-id": video.video_id, "data-status": video.status, "data-selected": selected || undefined }}
      />
      {dialog === "rename" ? <RenameDialog video={video} onClose={() => setDialog(null)} /> : null}
      {dialog === "delete" ? <DeleteDialog video={video} onClose={() => setDialog(null)} /> : null}
      {dialog === "duplicate" ? <NearDuplicateDialog video={video} onClose={() => setDialog(null)} /> : null}
    </>
  );
}
