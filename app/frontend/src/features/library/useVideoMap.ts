import { useMemo } from "react";
import { useVideos } from "@/api/hooks";
import type { VideoSummary } from "@/contracts/_generated";

/** Every loaded lecture by id, for the screens that show a lecture's title next to its job. */
export function useVideoMap(): Map<string, VideoSummary> {
  const { data } = useVideos({});
  return useMemo(() => new Map((data?.pages ?? []).flatMap((p) => p.items).map((v) => [v.video_id, v])), [data]);
}
