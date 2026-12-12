import { toast } from "sonner";
import { ApiError } from "@/api/client";
import { useVideo, useVideoAction } from "@/api/hooks";
import type { VideoSummary } from "@/contracts/_generated";
import { ConfirmDialog } from "@/design";
import { formatBytes } from "@/lib/format";
import { messageFor } from "@/lib/messages";
import { forgetVideo } from "@/lib/store/resume";
import { tx } from "@/i18n";

export function DeleteDialog({ video, onClose }: { video: VideoSummary; onClose: () => void }) {
  const detail = useVideo(video.video_id);
  const action = useVideoAction();
  return (
    <ConfirmDialog open onOpenChange={(open) => { if (!open) onClose(); }} title={tx("Delete this lecture?")}
      description={detail.data ? tx("Everything for \"{title}\" is removed, freeing {size}. Your notes on it go too.", { title: video.title, size: formatBytes(detail.data.storage_bytes) }) : tx("Everything for this lecture is removed.")}
      confirm="Delete" busy={action.isPending}
      onConfirm={() => action.mutate({ videoId: video.video_id, action: "delete" }, {
        onSuccess: () => { forgetVideo(video.video_id); toast.success(tx("Deleted")); onClose(); },
        onError: (er) => toast.error(messageFor(er instanceof ApiError ? er.code : null, tx("The lecture was not deleted. Try again."))),
      })} />
  );
}
