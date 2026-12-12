/**
 * One sentence per error code: what happened and what to do (ADR-0018 P-6, specs/ux/VOICE.md). The code itself is never
 * part of the message; screens put it in a "Details" disclosure for support.
 */
import { ApiError } from "@/api/client";
import { N, tx } from "@/i18n";

export const ERROR_MESSAGES: Record<string, string> = {
  // API errors (REST_API "API error codes")
  E_VALIDATION: N("Something in the request was not right. Check what you typed and try again."),
  E_UNAUTHORIZED: N("This browser is not signed in. Open WeLe from the tray icon."),
  E_FORBIDDEN: N("WeLe only answers on this computer. Open it from the tray icon."),
  E_NOT_FOUND: N("That is no longer in your library. It may have been deleted."),
  E_CONFLICT: N("That cannot be done right now. Wait a moment and try again."),
  E_NOT_READY: N("This lecture is still getting ready. Try again when it says Ready to study."),
  E_OFFSET_MISMATCH: N("The upload got out of step. It continues by itself."),
  E_UPLOAD_INCOMPLETE: N("The upload did not finish. Add the file again to continue."),
  E_UNSUPPORTED_FILE: N("WeLe cannot open this kind of file. Add a video file or a .welepack."),
  E_PAYLOAD_TOO_LARGE: N("That is too large. Voice questions can be up to 30 seconds."),
  E_RANGE_NOT_SATISFIABLE: N("The video could not be played from that point. Reload the page."),
  E_NO_SPEECH: N("No speech was heard. Try again a little closer to the microphone."),
  E_DISK_FULL: N("The disk is full. Free up space in Storage, then try again."),
  E_SERVICE_UNAVAILABLE: N("Part of WeLe is not running. Restart WeLe from the tray icon."),
  E_INTERNAL: N("Something went wrong inside WeLe. Try again; if it keeps happening, make a diagnostics file in Settings."),
  // Pipeline, question and quiz errors (SQLITE_METADATA_SCHEMA "Error codes")
  E_PROBE_FAILED: N("This file could not be read as a video. Try another copy of it."),
  E_NO_VIDEO_STREAM: N("This file has sound but no picture. Add the video version."),
  E_UNSUPPORTED_CODEC: N("This video uses a format WeLe cannot convert. Try another copy of it."),
  E_YT_UNAVAILABLE: N("This YouTube video is private, removed or restricted, so it cannot be downloaded."),
  E_YT_RUNTIME: N("The YouTube download stopped. Try again later."),
  E_GPU_OOM: N("The graphics card ran out of memory. WeLe tries again with smaller steps."),
  E_LEASE_TIMEOUT: N("The graphics card is busy with another lecture. Try again in a few minutes."),
  E_MODEL_LOAD: N("A model WeLe needs is missing. Run setup again in Settings."),
  E_OLLAMA_UNAVAILABLE: N("The answering model is not running. Restart WeLe from the tray icon."),
  E_QDRANT_UNAVAILABLE: N("The search store is not running. Restart WeLe from the tray icon."),
  E_CANCELLED: N("You stopped this."),
  E_BUNDLE_INVALID: N("This share file is damaged or was not made by WeLe."),
  E_ARCHIVE_UNAVAILABLE: N("The archive folder is not reachable. Connect the drive it is on."),
  E_MODEL_DOWNLOAD: N("A model could not be downloaded. Check the connection and run setup again."),
  E_BACKUP_TARGET_UNAVAILABLE: N("The backup folder is not reachable. Connect its drive or choose another folder."),
  E_INSUFFICIENT_EVIDENCE: N("The lecture does not say enough about this."),
};

/** The sentence for a code, or a plain fallback. */
export function messageFor(code: string | null | undefined, fallback = tx("Something went wrong. Try again.")): string {
  return (code && ERROR_MESSAGES[code] ? tx(ERROR_MESSAGES[code]) : fallback); // ADR-0028: the sentence in the interface language
}

/** The sentence for anything thrown by the API client, and its code for the Details disclosure. */
export function explain(error: unknown, fallback?: string): { message: string; code: string | null } {
  if (error instanceof ApiError) return { message: messageFor(error.code, fallback ?? error.message), code: error.code };
  return { message: fallback ?? tx("Something went wrong. Try again."), code: null };
}
