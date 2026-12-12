/**
 * SSE events -> TanStack Query cache (SSE_EVENTS "Client guidance"). A pure function of the query client and one event,
 * so the library page, the player page and the tests all update the cache the same way.
 */
import type { QueryClient } from "@tanstack/react-query";
import type { AnswerSentence, Job, JobPage, QaTurn, SseEvent, VideoPage, VideoSummary } from "@/contracts/_generated";
import { keys } from "./keys";

export interface Draft {
  status: string;
  detail: string;
  /** Sentences by `index`; a gap means that event has not arrived yet. */
  sentences: (AnswerSentence | undefined)[];
}

export interface LeaseWait {
  purpose: string;
  holderTitle: string | null;
  waiting: boolean;
}

function data<T>(event: SseEvent): T {
  return event.data as T;
}

function patchVideo(qc: QueryClient, videoId: string, patch: (video: VideoSummary) => VideoSummary): void {
  qc.setQueriesData<{ pages: VideoPage[]; pageParams: unknown[] }>({ queryKey: ["videos", "list"] }, (old) =>
    old ? { ...old, pages: old.pages.map((page) => ({ ...page, items: page.items.map((v) => (v.video_id === videoId ? patch(v) : v)) })) } : old);
  qc.setQueryData<{ video: VideoSummary } & Record<string, unknown>>(keys.video(videoId), (old) =>
    old ? { ...old, video: patch(old.video) } : old);
}

function patchJob(qc: QueryClient, jobId: string, patch: (job: Job) => Job): void {
  qc.setQueriesData<JobPage>({ queryKey: ["jobs", "list"] }, (old) =>
    old ? { ...old, items: old.items.map((j) => (j.job_id === jobId ? patch(j) : j)) } : old);
  qc.setQueryData<{ job: Job } & Record<string, unknown>>(keys.job(jobId), (old) => (old ? { ...old, job: patch(old.job) } : old));
}

interface SetupProgressEvent {
  items_done: number; items_total: number; model_key: string; phase: "checking" | "downloading" | "done";
  done_bytes: number | null; total_bytes: number | null;
}

/** What the first-run wizard shows while models download (keys.setupProgress). */
export interface SetupProgress {
  done: number;
  total: number;
  models: Record<string, { phase: SetupProgressEvent["phase"]; done_bytes: number | null; total_bytes: number | null }>;
}

export function applyEvent(qc: QueryClient, event: SseEvent): void {
  switch (event.type) {
    case "status_changed": {
      const d = data<{ scope: "video" | "job"; new: string; progress?: number; job_type?: string }>(event);
      if (d.scope === "video" && event.video_id) {
        patchVideo(qc, event.video_id, (v) => ({
          ...v,
          status: d.new as VideoSummary["status"],
          progress: d.progress ?? v.progress,
        }));
        if (d.new === "ready" || d.new === "failed") {
          void qc.invalidateQueries({ queryKey: keys.videos });
          void qc.invalidateQueries({ queryKey: keys.jobs });
        }
      } else if (d.scope === "job" && event.job_id) {
        patchJob(qc, event.job_id, (j) => ({ ...j, status: d.new as Job["status"] }));
        void qc.invalidateQueries({ queryKey: keys.jobs });
        if (event.video_id && (d.new === "succeeded" || d.new === "failed" || d.new === "queued")) {
          void qc.invalidateQueries({ queryKey: keys.videos });
        }
        if (d.job_type === "storage_reclaim" || d.job_type === "bundle_export" || d.job_type === "bundle_import") {
          void qc.invalidateQueries({ queryKey: keys.storage });
          void qc.invalidateQueries({ queryKey: keys.bundleExports });
          void qc.invalidateQueries({ queryKey: keys.videos });
        }
        if (d.job_type === "backup") void qc.invalidateQueries({ queryKey: keys.backups });
        if (d.job_type === "model_setup" && (d.new === "succeeded" || d.new === "failed")) {
          void qc.invalidateQueries({ queryKey: keys.setupStatus });
        }
        if (d.job_type === "translate_transcript" && d.new === "succeeded" && event.video_id) {
          void qc.invalidateQueries({ queryKey: ["transcript", event.video_id] });
        }
      }
      break;
    }
    case "stage_started": {
      const d = data<{ stage: Job["current_stage"] }>(event);
      if (event.job_id) patchJob(qc, event.job_id, (j) => ({ ...j, current_stage: d.stage }));
      if (event.video_id) {
        patchVideo(qc, event.video_id, (v) => (v.active_job ? { ...v, active_job: { ...v.active_job, current_stage: d.stage } } : v));
      }
      break;
    }
    case "stage_progress": {
      const d = data<{ stage: Job["current_stage"]; items_done: number; items_total: number; eta_s: number | null }>(event);
      if (d.stage === "model_download" && event.job_id) {
        const m = data<SetupProgressEvent>(event);
        qc.setQueryData<SetupProgress>(keys.setupProgress(event.job_id), (old) => ({
          done: m.items_done, total: m.items_total,
          models: { ...(old?.models ?? {}), [m.model_key]: { phase: m.phase, done_bytes: m.done_bytes, total_bytes: m.total_bytes } },
        }));
      }
      if (event.job_id) {
        patchJob(qc, event.job_id, (j) => ({ ...j, current_stage: d.stage, eta_s: d.eta_s }));
        qc.setQueryData(["jobs", "stage", event.job_id, d.stage], { items_done: d.items_done, items_total: d.items_total });
      }
      if (event.video_id) {
        patchVideo(qc, event.video_id, (v) =>
          v.active_job ? { ...v, active_job: { ...v.active_job, current_stage: d.stage, eta_s: d.eta_s } } : v);
      }
      break;
    }
    case "stage_finished":
    case "retry_scheduled":
    case "error": {
      void qc.invalidateQueries({ queryKey: keys.jobs });
      if (event.video_id) void qc.invalidateQueries({ queryKey: keys.videos });
      break;
    }
    case "lease_waiting":
    case "lease_acquired": {
      const d = data<{ purpose: string; holder_title?: string | null }>(event);
      if (event.job_id) {
        qc.setQueryData<LeaseWait>(keys.lease(event.job_id), {
          purpose: d.purpose, holderTitle: d.holder_title ?? null, waiting: event.type === "lease_waiting",
        });
      }
      break;
    }
    case "duplicate_detected":
    case "near_duplicate_detected":
    case "awaiting_input":
    case "input_received": {
      void qc.invalidateQueries({ queryKey: keys.videos });
      void qc.invalidateQueries({ queryKey: keys.jobs });
      void qc.invalidateQueries({ queryKey: keys.intakes });
      break;
    }
    case "qa_progress": {
      if (!event.turn_id) break;
      const d = data<{ status: string; detail?: string }>(event);
      qc.setQueryData<Draft>(keys.draft(event.turn_id), (old) => ({
        sentences: old?.sentences ?? [], status: d.status, detail: d.detail ?? "",
      }));
      qc.setQueryData<QaTurn>(keys.turn(event.turn_id), (old) => (old ? { ...old, status: d.status as QaTurn["status"] } : old));
      break;
    }
    case "qa_partial": {
      if (!event.turn_id) break;
      const d = data<{ index: number; sentence: AnswerSentence }>(event);
      qc.setQueryData<Draft>(keys.draft(event.turn_id), (old) => {
        const sentences = [...(old?.sentences ?? [])];
        sentences[d.index] = d.sentence;
        return { status: old?.status ?? "answering", detail: old?.detail ?? "", sentences };
      });
      break;
    }
    case "qa_completed": {
      if (!event.turn_id) break;
      const d = data<{ turn: QaTurn }>(event);
      qc.setQueryData<QaTurn>(keys.turn(event.turn_id), d.turn); // the final answer replaces every streamed draft
      qc.removeQueries({ queryKey: keys.draft(event.turn_id) });
      void qc.invalidateQueries({ queryKey: ["turns"] });
      break;
    }
    case "qa_failed": {
      if (!event.turn_id) break;
      // A stopped answer keeps the sentences already shown (ADR-0020); any other failure drops its draft.
      if (data<{ code?: string }>(event).code !== "E_CANCELLED") qc.removeQueries({ queryKey: keys.draft(event.turn_id) });
      void qc.invalidateQueries({ queryKey: keys.turn(event.turn_id) });
      void qc.invalidateQueries({ queryKey: ["turns"] });
      break;
    }
    case "storage_warning": {
      qc.setQueryData(["storage-warning"], event.data);
      void qc.invalidateQueries({ queryKey: keys.storage });
      break;
    }
  }
}
