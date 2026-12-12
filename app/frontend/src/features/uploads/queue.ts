/**
 * The upload queue (UPLOAD_AND_JOB_TRACKER "Add videos sheet"): up to 3 uploads in parallel, each cut into chunks sent in
 * order (the server decides the chunk size; 16 MiB by default), with speed and time left, Pause, Cancel and Resume.
 *
 * Resume: the intake ID of an unfinished upload is kept in localStorage. After a reload the sheet lists those uploads and
 * asks for each file again (a browser cannot reopen a file by itself); `resume` then continues from the server's
 * `bytes_received`.
 */
import type { Intake, IntakeCompletion } from "@/contracts/_generated";
import { ApiError, request } from "@/api/client";
import { readUnfinished, writeUnfinished, type UnfinishedUpload } from "@/lib/prefs";
import { tx } from "@/i18n";

export const PARALLEL_UPLOADS = 3;
export const CHUNK_BYTES = 16 * 1024 * 1024;
export const VIDEO_EXTENSIONS = ["mp4", "m4v", "mkv", "mov", "webm", "avi", "wmv", "flv", "mpg", "mpeg", "ts", "m2ts", "3gp"];
export const BUNDLE_EXTENSION = "welepack";

export type UploadState = "waiting" | "uploading" | "paused" | "finishing" | "done" | "duplicate" | "failed" | "cancelled" | "rejected";

export interface UploadItem {
  id: string;
  file: File;
  state: UploadState;
  intakeId: string | null;
  bytesSent: number;
  speedBps: number;
  error: string | null;
  videoId: string | null;
  duplicateOf: { video_id: string; title: string } | null;
  startedAt: number;
}

/** The extension check done before anything is sent; a rejected file shows its reason. */
export function checkFile(file: Pick<File, "name" | "size">, freeBytes?: number | null): string | null {
  const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
  if (!VIDEO_EXTENSIONS.includes(ext) && ext !== BUNDLE_EXTENSION) {
    return `.${ext || "?"} files are not supported (MP4, MKV, MOV, WEBM, AVI ... or a .welepack bundle)`;
  }
  if (file.size <= 0) return tx("The file is empty");
  if (freeBytes != null && file.size > freeBytes) return tx("There is not enough free disk space for this file");
  return null;
}

/** The byte ranges a file is sent in, starting from `offset`. */
type Listener = (items: UploadItem[]) => void;
type Sender = typeof request;

export class UploadQueue {
  items: UploadItem[] = [];
  private listeners = new Set<Listener>();
  private controllers = new Map<string, AbortController>();
  private counter = 0;

  constructor(private readonly send: Sender = request, readonly parallel = PARALLEL_UPLOADS) {}

  subscribe(listener: Listener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  private emit(): void {
    this.items = [...this.items];
    for (const listener of this.listeners) listener(this.items);
  }

  private update(id: string, patch: Partial<UploadItem>): void {
    this.items = this.items.map((item) => (item.id === id ? { ...item, ...patch } : item));
    for (const listener of this.listeners) listener(this.items);
  }

  private get(id: string): UploadItem | undefined {
    return this.items.find((item) => item.id === id);
  }

  /** Add files; each is checked first. Returns the items added. */
  add(files: File[], freeBytes?: number | null): UploadItem[] {
    const added: UploadItem[] = files.map((file) => {
      const error = checkFile(file, freeBytes);
      return {
        id: `u${++this.counter}`, file, state: error ? "rejected" : "waiting", intakeId: null, bytesSent: 0, speedBps: 0,
        error, videoId: null, duplicateOf: null, startedAt: 0,
      };
    });
    this.items = [...this.items, ...added];
    this.emit();
    this.pump();
    return added;
  }

  /** Continue an unfinished upload with the file the user picked again (the intake ID comes from localStorage). */
  resume(intakeId: string, file: File): UploadItem {
    const item: UploadItem = {
      id: `u${++this.counter}`, file, state: "waiting", intakeId, bytesSent: 0, speedBps: 0, error: null, videoId: null,
      duplicateOf: null, startedAt: 0,
    };
    this.items = [...this.items, item];
    this.emit();
    this.pump();
    return item;
  }

  pause(id: string): void {
    this.controllers.get(id)?.abort();
    this.update(id, { state: "paused", speedBps: 0 });
  }

  continue(id: string): void {
    const item = this.get(id);
    if (item && (item.state === "paused" || item.state === "failed")) {
      this.update(id, { state: "waiting", error: null });
      this.pump();
    }
  }

  async cancel(id: string): Promise<void> {
    const item = this.get(id);
    if (!item) return;
    this.controllers.get(id)?.abort();
    this.update(id, { state: "cancelled", speedBps: 0 });
    if (item.intakeId) {
      this.forget(item.intakeId);
      try {
        await this.send("DELETE", `/intakes/${item.intakeId}`);
      } catch {
        /* already registered or gone: nothing to abort */
      }
    }
    this.pump();
  }

  remove(id: string): void {
    this.items = this.items.filter((item) => item.id !== id);
    this.emit();
  }

  private running(): number {
    return this.items.filter((item) => item.state === "uploading" || item.state === "finishing").length;
  }

  /** Start waiting uploads until `parallel` are running. */
  pump(): void {
    for (const item of this.items) {
      if (this.running() >= this.parallel) return;
      if (item.state === "waiting") {
        this.update(item.id, { state: "uploading", startedAt: Date.now() });
        void this.run(item.id);
      }
    }
  }

  private remember(item: UploadItem, intakeId: string): void {
    const rest = readUnfinished().filter((u) => u.intakeId !== intakeId);
    const entry: UnfinishedUpload = { intakeId, filename: item.file.name, size: item.file.size };
    writeUnfinished([...rest, entry]);
  }

  private forget(intakeId: string): void {
    writeUnfinished(readUnfinished().filter((u) => u.intakeId !== intakeId));
  }

  private async run(id: string): Promise<void> {
    const controller = new AbortController();
    this.controllers.set(id, controller);
    try {
      const item = this.get(id);
      if (!item) return;
      let chunkBytes = CHUNK_BYTES;
      let offset = 0;
      let intakeId = item.intakeId;
      if (intakeId) {
        const intake = (await this.send<Intake>("GET", `/intakes/${intakeId}`, { signal: controller.signal })).data;
        offset = intake.bytes_received;
        chunkBytes = intake.chunk_size_bytes;
      } else {
        const bundle = item.file.name.toLowerCase().endsWith(`.${BUNDLE_EXTENSION}`);
        const intake = (await this.send<Intake>("POST", "/intakes", {
          body: { source_type: bundle ? "bundle" : "upload", filename: item.file.name, size_bytes: item.file.size, mime_type: item.file.type || null },
          signal: controller.signal,
        })).data;
        intakeId = intake.intake_id;
        chunkBytes = intake.chunk_size_bytes;
        this.update(id, { intakeId });
      }
      this.remember(item, intakeId);
      this.update(id, { bytesSent: offset });
      const started = performance.now();
      const startedBytes = offset;
      let position = offset;
      while (position < item.file.size) {
        if (controller.signal.aborted) return;
        const end = Math.min(position + chunkBytes, item.file.size);
        try {
          await this.send("PUT", `/intakes/${intakeId}/chunks`, {
            query: { offset: position }, raw: item.file.slice(position, end), headers: { "Content-Type": "application/octet-stream" },
            signal: controller.signal,
          });
        } catch (error) {
          // The server has a different idea of how much it received (a chunk arrived but its answer was lost): go on from there.
          const expected = error instanceof ApiError && error.code === "E_OFFSET_MISMATCH" ? error.details.expected_offset : undefined;
          if (typeof expected === "number" && expected !== position) {
            position = expected;
            this.update(id, { bytesSent: position });
            continue;
          }
          throw error;
        }
        position = end;
        const seconds = Math.max((performance.now() - started) / 1000, 0.001);
        this.update(id, { bytesSent: end, speedBps: (end - startedBytes) / seconds });
      }
      this.update(id, { state: "finishing", speedBps: 0 });
      const done = (await this.send<IntakeCompletion>("POST", `/intakes/${intakeId}/complete`, { signal: controller.signal })).data;
      this.forget(intakeId);
      if (done.state === "duplicate") {
        this.update(id, {
          state: "duplicate", videoId: done.duplicate_of?.video_id ?? done.video_id,
          duplicateOf: done.duplicate_of ? { video_id: done.duplicate_of.video_id, title: done.duplicate_of.title } : null,
        });
      } else {
        this.update(id, { state: "done", videoId: done.video_id, bytesSent: item.file.size });
      }
    } catch (error) {
      if (controller.signal.aborted) return; // paused or cancelled: the state was set by the caller
      const message = error instanceof ApiError ? error.message : error instanceof Error ? error.message : tx("Upload failed");
      this.update(id, { state: "failed", error: message, speedBps: 0 });
    } finally {
      this.controllers.delete(id);
      this.pump();
    }
  }
}
