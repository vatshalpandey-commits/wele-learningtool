import type { VideoSummary } from "@/contracts/_generated";
import { tx } from "@/i18n";

export type Show = "all" | "ready" | "processing" | "attention";

export const SHOW: { id: Show; label: string }[] = [
  { id: "all", get label() { return tx("All"); } }, { id: "ready", get label() { return tx("Ready"); } }, { id: "processing", get label() { return tx("Getting ready"); } }, { id: "attention", get label() { return tx("Needs attention"); } },
];

/** Which of the four plain-language groups a lecture is in (the seven pipeline statuses are detail, shown on the card). */
export function showGroup(video: Pick<VideoSummary, "status" | "needs_input">): Exclude<Show, "all"> {
  if (video.status === "failed" || video.needs_input) return "attention";
  return video.status === "ready" ? "ready" : "processing";
}
