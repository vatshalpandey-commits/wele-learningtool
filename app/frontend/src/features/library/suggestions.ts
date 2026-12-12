import { useQueries } from "@tanstack/react-query";
import { api } from "@/api/client";
import { keys } from "@/api/keys";
import type { Chapters, VideoSummary } from "@/contracts/_generated";
import { formatTime } from "@/lib/format";
import { tx } from "@/i18n";

/** Chapters of a few lectures, from the API, for suggestions and "Continue learning". Missing chapters are simply left out. */
export function useChaptersOf(videoIds: string[], enabled = true) {
  return useQueries({
    queries: videoIds.map((id) => ({
      queryKey: keys.chapters(id, "en"), queryFn: () => api.get<Chapters>(`/videos/${id}/chapters`, { lang: "en" }),
      enabled, retry: false, staleTime: 5 * 60_000,
    })),
  });
}

export interface Suggestion { id: string; label: string; detail: string; to: string }

/** As the student types, matching lecture and chapter titles: jump straight to a moment without waiting for an answer. */
export function suggestionsFor(text: string, videos: VideoSummary[], chapters: (Chapters | undefined)[], max = 6): Suggestion[] {
  const q = text.trim().toLowerCase();
  if (q.length < 2) return [];
  const out: Suggestion[] = [];
  for (const v of videos) {
    if (v.status === "ready" && v.title.toLowerCase().includes(q)) out.push({ id: `v-${v.video_id}`, label: v.title, detail: tx("Lecture"), to: `/videos/${v.video_id}` });
  }
  for (const c of chapters) {
    if (!c) continue;
    const title = videos.find((v) => v.video_id === c.video_id)?.title ?? "";
    for (const ch of c.chapters) {
      if (ch.title.toLowerCase().includes(q)) out.push({ id: `c-${c.video_id}-${ch.chapter_id}`, label: ch.title, detail: `${title} · ${formatTime(ch.start)}`, to: `/videos/${c.video_id}?t=${Math.floor(ch.start)}` });
    }
  }
  return out.slice(0, max);
}
