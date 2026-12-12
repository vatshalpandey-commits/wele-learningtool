/** Lectures: the list, one lecture, its actions, transcript, slides and chapters (REST_API). */
import { keepPreviousData, useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { Chapters, FrameDetail, FrameList, Job, NearDuplicateDecision, SegmentCorrectionResult, SingleLanguage, Transcript, VideoDetail, VideoPage, VideoSummary } from "@/contracts/_generated";
import { ApiError, api, request } from "../client";
import { keys, type TranscriptView } from "../keys";

export interface VideoFilters {
  q?: string;
  status?: string;
  language?: string;
  sort?: "created_desc" | "title" | "duration";
}

export function useVideos(filters: VideoFilters) {
  return useInfiniteQuery({
    queryKey: keys.videoList(filters),
    queryFn: ({ pageParam }) => api.get<VideoPage>("/videos", { ...filters, cursor: pageParam, limit: 100 }),
    initialPageParam: undefined as string | undefined,
    getNextPageParam: (last) => last.next_cursor ?? undefined,
    placeholderData: keepPreviousData,
  });
}

export function useVideo(videoId: string, enabled = true) {
  return useQuery({ queryKey: keys.video(videoId), queryFn: () => api.get<VideoDetail>(`/videos/${videoId}`), enabled: enabled && !!videoId });
}

export function useRenameVideo() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ videoId, title }: { videoId: string; title: string }) => api.patch<VideoDetail>(`/videos/${videoId}`, { title }),
    onSuccess: (detail) => {
      qc.setQueryData(keys.video(detail.video.video_id), detail);
      void qc.invalidateQueries({ queryKey: keys.videos });
    },
  });
}

export function useVideoAction() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async ({ videoId, action }: { videoId: string; action: "retry" | "cancel" | "delete" }) => {
      if (action === "delete") await api.delete(`/videos/${videoId}`);
      else await api.post<Job>(`/videos/${videoId}/${action}`);
    },
    onSettled: () => {
      void qc.invalidateQueries({ queryKey: keys.videos });
      void qc.invalidateQueries({ queryKey: keys.jobs });
    },
  });
}

export function useNearDuplicateDecision() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ videoId, decision }: { videoId: string; decision: NearDuplicateDecision["decision"] }) =>
      api.post<VideoSummary | null>(`/videos/${videoId}/near-duplicate`, { decision }),
    onSettled: () => {
      void qc.invalidateQueries({ queryKey: keys.videos });
      void qc.invalidateQueries({ queryKey: keys.jobs });
    },
  });
}

/** A transcript view. `translating` (202) arrives with a job; the SSE hub refetches when that job succeeds. */
export function useTranscript(videoId: string, view: TranscriptView, enabled = true) {
  return useQuery({
    queryKey: keys.transcript(videoId, view),
    queryFn: async () => (await request<Transcript>("GET", `/videos/${videoId}/transcript`, { query: { view } })).data,
    enabled,
    staleTime: 60_000,
  });
}

export function useCorrectSegment(videoId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ segmentId, text }: { segmentId: string; text: string }) =>
      api.put<SegmentCorrectionResult>(`/videos/${videoId}/transcript/segments/${segmentId}`, { text }),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["transcript", videoId] }),
  });
}

export function useFrames(videoId: string, enabled = true) {
  return useQuery({ queryKey: keys.frames(videoId), queryFn: () => api.get<FrameList>(`/videos/${videoId}/frames`), enabled });
}

export function useFrame(videoId: string, frameId: string | null) {
  return useQuery({
    queryKey: keys.frame(videoId, frameId ?? ""), queryFn: () => api.get<FrameDetail>(`/videos/${videoId}/frames/${frameId}`),
    enabled: !!frameId,
  });
}

export function useChapters(videoId: string, lang: SingleLanguage, enabled = true) {
  return useQuery({
    queryKey: keys.chapters(videoId, lang),
    queryFn: () => api.get<Chapters>(`/videos/${videoId}/chapters`, { lang }),
    enabled,
    retry: (count, error) => !(error instanceof ApiError && error.status === 409) && count < 2, // 409: not made yet
  });
}
