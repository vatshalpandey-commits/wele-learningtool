import { useVideo } from "@/api/hooks";
import { Details, Notice, Progress, Rule, StatusDot } from "@/design";
import { JobTracker, STATUS_HINTS } from "@/features/activity";
import { formatEta } from "@/lib/format";
import { messageFor } from "@/lib/messages";
import { tx } from "@/i18n";

/**
 * A lecture that is not ready yet (AUDIT_AND_UI_BLUEPRINT 6.2.1): what is happening, how far it is, and its steps.
 */
export function Processing({ videoId }: { videoId: string }) {
  const detail = useVideo(videoId);
  const video = detail.data?.video;
  if (!video) return null;
  const job = video.active_job;
  return (
    <section className="mt-12 flex flex-col" data-testid="processing" aria-labelledby="processing-title">
      <Rule strong />
      <h2 id="processing-title" className="t-title mt-8">{tx("This lecture is getting ready")}</h2>
      <p className="t-body mt-3">{tx("You can read it and ask about it as soon as it is ready.")}</p>
      <Progress className="mt-6" value={video.progress} label={tx("Getting ready")} />
      <p className="mt-4" role="status" aria-live="polite">
        <StatusDot tone="working">
          {STATUS_HINTS[video.status]}
          {job?.eta_s != null ? ` · about ${formatEta(job.eta_s)} left` : ""}{job?.waiting_for_gpu ? " · waiting for the graphics card" : ""}
        </StatusDot>
      </p>
      {video.last_error ? (
        <Notice tone="danger" className="mt-6">
          {messageFor(video.last_error.code, video.last_error.message)}
          <Details code={video.last_error.code}>{video.last_error.message}</Details>
        </Notice>
      ) : null}
      <div className="mt-8"><JobTracker videos={new Map([[video.video_id, video]])} /></div>
    </section>
  );
}
