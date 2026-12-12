/** TanStack Query keys, in one place so the SSE hub and the screens agree on them. */
import type { SingleLanguage } from "@/contracts/_generated";

export type TranscriptView = "orig" | "en" | SingleLanguage;

export const keys = {
  videos: ["videos"] as const,
  videoList: (filters: object) => ["videos", "list", filters] as const,
  video: (id: string) => ["video", id] as const,
  jobs: ["jobs"] as const,
  jobList: (filters: object = {}) => ["jobs", "list", filters] as const,
  job: (id: string) => ["jobs", "detail", id] as const,
  gpu: ["gpu"] as const,
  health: ["health"] as const,
  settings: ["settings"] as const,
  models: ["models"] as const,
  transcript: (videoId: string, view: TranscriptView) => ["transcript", videoId, view] as const,
  frames: (videoId: string) => ["frames", videoId] as const,
  frame: (videoId: string, frameId: string) => ["frame", videoId, frameId] as const,
  chapters: (videoId: string, lang: SingleLanguage) => ["chapters", videoId, lang] as const,
  turns: (scope: string) => ["turns", scope] as const,
  turn: (id: string) => ["turn", id] as const,
  /** Live state of a streaming answer: the draft sentences received so far (never persisted). */
  draft: (turnId: string) => ["draft", turnId] as const,
  lease: (jobId: string) => ["lease", jobId] as const,
  intakes: ["intakes"] as const,
  storage: ["storage"] as const,
  reclaimSuggestions: ["storage", "reclaim-suggestions"] as const,
  bundleExports: ["bundles", "exports"] as const,
  setupStatus: ["setup", "status"] as const,
  /** Live per-model progress of a model_setup job, from its stage_progress events (never fetched). */
  setupProgress: (jobId: string) => ["setup", "progress", jobId] as const,
  backups: ["backups"] as const,
  quiz: (id: string) => ["quiz", id] as const,
  quizCards: (filters: object = {}) => ["quiz-cards", filters] as const,
};
