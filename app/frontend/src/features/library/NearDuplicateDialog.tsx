import { toast } from "sonner";
import { ApiError } from "@/api/client";
import { useNearDuplicateDecision, useVideo } from "@/api/hooks";
import type { VideoSummary } from "@/contracts/_generated";
import { Button, Dialog, DialogActions, DialogContent, Eyebrow, Skeleton } from "@/design";
import { formatTime } from "@/lib/format";
import { messageFor } from "@/lib/messages";
import { tx } from "@/i18n";

function Side({ label, poster, title, duration }: { label: string; poster?: string | null; title: string; duration?: number | null }) {
  return (
    <figure className="m-0 flex min-w-0 flex-col gap-2">
      <Eyebrow dot={false}>{label}</Eyebrow>
      {poster ? <img src={poster} alt="" className="aspect-video w-full rounded-sm bg-surface object-cover" /> : <Skeleton className="aspect-video w-full" />}
      <p lang="en" className="t-row line-clamp-2">{title}</p>
      <p className="t-small tabular">{formatTime(duration)}</p>
    </figure>
  );
}

export function NearDuplicateDialog({ video, onClose }: { video: VideoSummary; onClose: () => void }) {
  const matched = video.needs_input;
  const other = useVideo(matched?.matched_video_id ?? "");
  const decide = useNearDuplicateDecision();
  if (!matched) return null;
  const choose = (decision: "keep_both" | "skip") =>
    decide.mutate({ videoId: video.video_id, decision }, {
      onSuccess: () => { toast.success(decision === "keep_both" ? tx("Keeping both lectures") : tx("Skipped. The new one will not be got ready.")); onClose(); },
      onError: (error) => toast.error(messageFor(error instanceof ApiError ? error.code : null, tx("Your choice was not saved. Try again."))),
    });
  return (
    <Dialog open onOpenChange={(open) => { if (!open) onClose(); }}>
      <DialogContent title={tx("This looks like a lecture you already have")} description={tx("{v1}% alike. Keep both, or skip the new one?", { v1: Math.round(matched.similarity * 100) })}>
        <div className="grid grid-cols-2 gap-6">
          <Side label={tx("New")} poster={video.poster_url} title={video.title} duration={video.duration_s} />
          <Side label={tx("In your library")} poster={other.data?.video.poster_url} title={matched.matched_title} duration={other.data?.video.duration_s} />
        </div>
        <DialogActions>
          <Button variant="secondary" disabled={decide.isPending} onClick={() => choose("skip")}>{tx("Skip the new one")}</Button>
          <Button disabled={decide.isPending} onClick={() => choose("keep_both")}>{tx("Keep both")}</Button>
        </DialogActions>
      </DialogContent>
    </Dialog>
  );
}
