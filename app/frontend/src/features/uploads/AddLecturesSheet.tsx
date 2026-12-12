import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { ApiError, request } from "@/api/client";
import { useHealth } from "@/api/hooks";
import { keys } from "@/api/keys";
import { useAddLectures } from "./AddLecturesContext";
import { Button, Field, Input, Sheet, SheetContent } from "@/design";
import type { Intake, IntakeCompletion } from "@/contracts/_generated";
import { cn } from "@/lib/utils";
import { messageFor } from "@/lib/messages";
import { youtubeLinkProblem } from "@/lib/youtube";
import { DropTarget } from "./DropTarget";
import { OtherIntakes, Unfinished, UploadRow, useUploads } from "./UploadRow";
import { tx } from "@/i18n";

export function AddVideosSheet() {
  const { addOpen, setAddOpen, uploads } = useAddLectures();
  const qc = useQueryClient();
  const items = useUploads(uploads);
  const { data: health } = useHealth();
  const [over, setOver] = useState(false);
  const [url, setUrl] = useState("");
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const linkRef = useRef<(link: string) => Promise<void>>(async () => {});

  // Dropping files, a .welepack or a YouTube link anywhere on the page opens the sheet and adds them (UPLOAD_AND_JOB_TRACKER).
  // While something is dragged over the window, a full-window target says what can be dropped (ADR-0018).
  useEffect(() => {
    let depth = 0;
    const carries = (e: DragEvent) => !!e.dataTransfer && (e.dataTransfer.types.includes("Files") || e.dataTransfer.types.includes("text/uri-list"));
    const enter = (e: DragEvent) => { if (carries(e)) { depth += 1; setDragging(true); } };
    const leave = (e: DragEvent) => { if (carries(e)) { depth = Math.max(0, depth - 1); if (depth === 0) setDragging(false); } };
    const prevent = (e: DragEvent) => { if (carries(e)) e.preventDefault(); };
    const drop = (e: DragEvent) => {
      depth = 0;
      setDragging(false);
      if (e.defaultPrevented) return; // a drop zone on the page (Share → Receive) handled it
      if (e.dataTransfer?.files.length) {
        e.preventDefault();
        setAddOpen(true);
        uploads.add([...e.dataTransfer.files], health?.disk_free_bytes);
        return;
      }
      const link = (e.dataTransfer?.getData("text/uri-list") || e.dataTransfer?.getData("text/plain") || "").split(/\s+/)[0];
      if (link) {
        e.preventDefault();
        setAddOpen(true);
        void linkRef.current(link);
      }
    };
    window.addEventListener("dragenter", enter);
    window.addEventListener("dragleave", leave);
    window.addEventListener("dragover", prevent);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragenter", enter); window.removeEventListener("dragleave", leave);
      window.removeEventListener("dragover", prevent); window.removeEventListener("drop", drop);
    };
  }, [uploads, setAddOpen, health?.disk_free_bytes]);

  useEffect(() => {
    // A registered upload shows up in the library and the job list at once.
    if (items.some((i) => i.state === "done" || i.state === "duplicate")) {
      void qc.invalidateQueries({ queryKey: keys.videos });
      void qc.invalidateQueries({ queryKey: keys.jobs });
    }
  }, [items, qc]);

  const addYoutube = async (dropped?: string) => {
    const link = (dropped ?? url).trim();
    const problem = youtubeLinkProblem(link);
    if (problem) { toast.error(problem); return; }
    setBusy(true);
    try {
      const { status, data } = await request<Intake | IntakeCompletion>("POST", "/intakes/youtube", { body: { url: link } });
      if (status === 200 && "duplicate_of" in data && data.state === "duplicate") toast.info(tx("That lecture is already in your library"));
      else toast.success(tx("Downloading the lecture from YouTube"));
      setUrl("");
      void qc.invalidateQueries({ queryKey: keys.videos });
      void qc.invalidateQueries({ queryKey: keys.intakes });
    } catch (error) {
      toast.error(error instanceof ApiError ? (error.code === "E_VALIDATION" ? error.message : messageFor(error.code, error.message)) : tx("The link was not added. Try again."));
    } finally {
      setBusy(false);
    }
  };
  linkRef.current = addYoutube;

  const uploading = items.filter((i) => ["uploading", "finishing", "paused", "failed"].includes(i.state));
  const waiting = items.filter((i) => i.state === "waiting");
  const finished = items.filter((i) => ["done", "duplicate", "rejected", "cancelled"].includes(i.state));
  return (
    <>
      {dragging ? <DropTarget /> : null}
      <Sheet open={addOpen} onOpenChange={setAddOpen}>
        <SheetContent title={tx("Add lectures")} description={tx("Upload recordings, or add a YouTube link.")}>
          <div className="flex flex-col gap-8">
            <div
              onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={() => setOver(false)}
              className={cn("flex flex-col items-start gap-4 rounded-lg border-[1.5px] border-dashed border-control p-8", over && "border-ink")}
            >
              <p className="t-body text-ink">{tx("Drop lecture videos here")}</p>
              <p className="t-small">{tx("MP4 · MKV · MOV · WEBM · AVI and more, or a .welepack share file")}</p>
              <input
                ref={picker} type="file" multiple className="sr-only" aria-label={tx("Choose files")} data-testid="file-input"
                accept="video/*,.mkv,.avi,.mov,.wmv,.flv,.m2ts,.ts,.welepack"
                onChange={(e) => { uploads.add([...(e.target.files ?? [])], health?.disk_free_bytes); e.target.value = ""; }}
              />
              <Button variant="secondary" onClick={() => picker.current?.click()}>{tx("Choose files")}</Button>
            </div>

            <form className="flex items-end gap-4" onSubmit={(e) => { e.preventDefault(); void addYoutube(); }}>
              <Field label={tx("Or paste a YouTube link")} className="min-w-0 flex-1">
                <Input value={url} onChange={(e) => setUrl(e.target.value)} placeholder={tx("https://youtu.be/...")} inputMode="url" />
              </Field>
              <Button type="submit" size="sm" className="mb-1.5" busy={busy} disabled={!url.trim()}>{tx("Add")}</Button>
            </form>

            <Unfinished queue={uploads} />
            {uploading.length ? (
              <section aria-labelledby="uploading">
                <h3 id="uploading" className="t-eyebrow pb-4">{tx("Uploading ({count} at a time)", { count: uploads.parallel })}</h3>
                <ul className="m-0 list-none border-t border-rule p-0">{uploading.map((i) => <UploadRow key={i.id} item={i} queue={uploads} />)}</ul>
              </section>
            ) : null}
            {waiting.length ? (
              <section aria-labelledby="waiting">
                <h3 id="waiting" className="t-eyebrow pb-4">{tx("Waiting")}</h3>
                <ul className="m-0 list-none border-t border-rule p-0">{waiting.map((i) => <UploadRow key={i.id} item={i} queue={uploads} />)}</ul>
              </section>
            ) : null}
            {finished.length ? <ul className="m-0 list-none border-t border-rule p-0">{finished.map((i) => <UploadRow key={i.id} item={i} queue={uploads} />)}</ul> : null}
            <OtherIntakes />
          </div>
        </SheetContent>
      </Sheet>
    </>
  );
}
