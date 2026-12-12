/** The words for statuses, stages and kinds of work (specs/ux/VOICE.md). */
import type { VideoStatus } from "@/contracts/_generated";
import { N, translated, tx } from "@/i18n";

/** What a kind of work is called on screen (specs/ux/VOICE.md: no "job", no "bundle", no "reclaim"). */
export const JOB_WORDS: Record<string, string> = translated({
  ingest: N("Getting ready"), rerun_stage: N("Getting ready again"), youtube_fetch: N("Downloading from YouTube"), translate_transcript: N("Translating the transcript"),
  bundle_export: N("Making a share file"), bundle_import: N("Receiving lectures"), reclaim: N("Freeing up space"), archive: N("Moving originals to the archive"),
  // ADR-0030: the contract's names (JobType); without them Activity showed "storage reclaim"
  storage_reclaim: N("Freeing up space"), reindex: N("Making it searchable"),
  backup: N("Backing up"), model_setup: N("Downloading models"), restore: N("Restoring a backup"),
});

export const STAGE_LABELS: Record<string, string> = translated({
  download: N("Downloading"), probe: N("Getting the video ready"), playback_proxy: N("Getting the video ready"), audio_extract: N("Getting the video ready"),
  frame_candidates: N("Getting the video ready"), frame_gating: N("Getting the video ready"), vad_lid: N("Listening to the speech"), asr: N("Listening to the speech"),
  ocr: N("Reading the slides"), visual_description: N("Reading the slides"), pivot_translation: N("Making it searchable"), chunking: N("Making it searchable"),
  embedding: N("Making it searchable"), vector_upsert: N("Making it searchable"), chaptering: N("Finding the chapters"),
  translate_transcript: N("Translating the transcript"), bundle_export: N("Making a share file"), bundle_import: N("Receiving lectures"),
  model_download: N("Downloading models"), backup: N("Backing up"),
});

/** What WeLe is doing to a lecture at each status, in a learner's words (shown next to the status badge). */
export const STATUS_HINTS: Record<VideoStatus, string> = translated({
  queued: N("Waiting for its turn"),
  extracting: N("Getting the video ready"),
  transcribing: N("Listening to the speech"),
  analyzing_frames: N("Reading the slides"),
  indexing: N("Making it searchable"),
  ready: N("Ready to study"),
  failed: N("Something went wrong"),
});

/** The four user-facing stages of an ingest job, in order (SQLITE_METADATA_SCHEMA "Stages and user-facing status"). */
export const USER_STAGES: { id: string; label: string; stages: string[] }[] = [
  { id: "extracting", get label() { return tx("Video"); }, stages: ["probe", "playback_proxy", "audio_extract", "frame_candidates", "frame_gating"] },
  { id: "transcribing", get label() { return tx("Speech"); }, stages: ["vad_lid", "asr"] },
  { id: "analyzing_frames", get label() { return tx("Slides"); }, stages: ["ocr", "visual_description"] },
  { id: "indexing", get label() { return tx("Search"); }, stages: ["pivot_translation", "chunking", "embedding", "vector_upsert"] },
];
