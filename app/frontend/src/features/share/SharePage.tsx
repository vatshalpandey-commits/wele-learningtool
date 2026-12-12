import { useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { ApiError } from "@/api/client";
import { useBundleExports, useCreateExport, useDeleteExport, useJobs, useVideos } from "@/api/hooks";
import { useAddLectures } from "@/features/uploads";
import type { BundleExport } from "@/contracts/_generated";
import {
  AccordionList, AccordionRow, Button, Details, IconButton, LectureRowSkeleton, Notice, PageIntro, Progress, Rule, SplitLayout, StatusDot,
  Switch, type StatusTone,
} from "@/design";
import { formatBytes } from "@/lib/format";
import { messageFor } from "@/lib/messages";
import { cn } from "@/lib/utils";
import { plural, tx } from "@/i18n";

const STATUS: Record<BundleExport["status"], { text: string; tone: StatusTone }> = {
  building: { get text() { return tx("Being made"); }, tone: "working" }, ready: { get text() { return tx("Ready"); }, tone: "done" },
  failed: { get text() { return tx("Did not finish"); }, tone: "failed" }, expired: { get text() { return tx("Expired"); }, tone: "waiting" },
};

function day(timestamp: string): string {
  return new Date(timestamp).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

type Flow = "none" | "send" | "receive";

/** A step's lead: its number, or a done dot once it is finished (the dot's word is for screen readers). */
function StepLead({ number, done }: { number: string; done: boolean }) {
  return done
    ? <span className="block w-8"><StatusDot tone="done"><span className="sr-only">{tx("Done")}</span></StatusDot></span>
    : <span className="t-small tabular block w-8">{number}</span>;
}

/** One share file in the history: name, size and date, its status, Download and Delete. */
function ExportRow({ item, progress, onDelete, deleting }: { item: BundleExport; progress: number | undefined; onDelete: () => void; deleting: boolean }) {
  const status = STATUS[item.status];
  const name = `${item.video_count} ${item.video_count === 1 ? "lecture" : "lectures"}`;
  return (
    <AccordionRow
      label={name}
      title={<>{name}{item.size_bytes != null ? <span className="tabular"> · {formatBytes(item.size_bytes)}</span> : null}</>}
      meta={
        <div className="flex flex-col gap-2">
          <span>{tx("Made {date}", { date: day(item.created_at) })}{item.status === "ready" ? ` · ${tx("kept until {date}", { date: day(item.expires_at) })}` : ""}</span>
          <StatusDot tone={status.tone}>{status.text}{item.status === "building" && progress != null ? <span className="tabular"> · {Math.round(progress * 100)}%</span> : null}</StatusDot>
          {item.status === "building" && progress != null ? <Progress value={progress} label={tx("Making the share file")} showValue={false} className="max-w-xs" /> : null}
        </div>
      }
      trailing={
        <div className="flex items-center gap-4">
          {item.status === "ready" && item.download_url ? <Button asChild variant="secondary" size="sm"><a href={item.download_url} download>{tx("Download")}</a></Button> : null}
          <IconButton icon="x" size="sm" label={tx("Delete this share file")} disabled={item.status === "building" || deleting} onClick={onDelete} />
        </div>
      }
      liProps={{ "data-status": item.status }}
    />
  );
}

/**
 * Share (I11; ADR-0018; AUDIT_AND_UI_BLUEPRINT 6.5): two flows, Send lectures and Receive lectures, each a short list of
 * numbered steps with only the current one open. A share file (.welepack) carries lectures that are ready to study, so the
 * other PC does not have to get them ready again.
 */
export function BundlesPage() {
  const { uploads, setAddOpen } = useAddLectures();
  const videos = useVideos({ status: "ready", sort: "title" });
  const exports = useBundleExports();
  const jobs = useJobs();
  const create = useCreateExport();
  const remove = useDeleteExport();
  const [flow, setFlow] = useState<Flow>("none");
  const [step, setStep] = useState<1 | 2>(1);
  const [picked, setPicked] = useState<Set<string>>(new Set());
  const [originals, setOriginals] = useState(false);
  const [withNotes, setWithNotes] = useState(false); // ADR-0025: personal notes stay out unless asked
  const [dragging, setDragging] = useState(false);
  const [refused, setRefused] = useState(false);
  const [received, setReceived] = useState(0);
  const fileInput = useRef<HTMLInputElement>(null);
  const ready = useMemo(() => videos.data?.pages.flatMap((p) => p.items) ?? [], [videos.data]);
  const progressOf = (jobId: string) => jobs.data?.items.find((j) => j.job_id === jobId)?.progress;

  const open = (next: Flow) => { setFlow(next); setStep(1); setRefused(false); setReceived(0); };
  const toggle = (id: string) => setPicked((old) => { const next = new Set(old); if (next.has(id)) next.delete(id); else next.add(id); return next; });
  const exportNow = () =>
    create.mutate({ video_ids: [...picked], include_originals: originals, include_notes: withNotes }, {
      onSuccess: () => { toast(tx("Making the share file. It appears below when it is ready.")); setPicked(new Set()); setFlow("none"); },
      onError: (e) => toast.error(messageFor(e instanceof ApiError ? e.code : null, tx("The share file was not started. Try again."))),
    });
  const importFiles = (files: FileList | File[]) => {
    const packs = [...files].filter((f) => f.name.toLowerCase().endsWith(".welepack"));
    if (!packs.length) { setRefused(true); return; }
    setRefused(false);
    uploads.add(packs);
    setReceived(packs.length);
    setStep(2);
    setAddOpen(true);
  };
  const count = picked.size;

  const context = (
    <PageIntro
      eyebrow={tx("Share")} title={<>{tx("Send lectures,")}{" "}<em>{tx("ready to study.")}</em></>} lead={tx("Send lectures to another PC, or receive them.")}
      action={<Button onClick={() => open("send")}>{tx("Send lectures")}</Button>}
      secondary={<Button variant="text" onClick={() => open("receive")}>{tx("Receive lectures")}</Button>}
    />
  );

  return (
    <div className="page pt-8 lg:pt-16">
      <SplitLayout variant="A" context={context}>
        <div className="flex flex-col gap-16">
          {flow === "send" ? (
            <section aria-labelledby="send-h">
              <Rule strong />
              <div className="flex items-center justify-between gap-4 py-6">
                <h2 id="send-h" className="t-eyebrow">{tx("Send lectures")}</h2>
                <Button variant="text" size="sm" onClick={() => setFlow("none")}>{tx("Cancel")}</Button>
              </div>
              <AccordionList ordered className="border-t border-rule">
                <AccordionRow
                  label={tx("Choose lectures")} title={tx("Choose lectures")} meta={count ? `${count} chosen` : undefined}
                  lead={<StepLead number="01" done={count > 0 && step === 2} />} leadWidth={32}
                  open={step === 1} onOpenChange={(o) => setStep(o ? 1 : 2)}
                  body={
                    <div className="flex flex-col items-start gap-6 pt-1">
                      {videos.isLoading ? <p className="t-small" role="status">{tx("Loading…")}</p> : null}
                      {!videos.isLoading && ready.length === 0 ? <p className="t-body">{tx("No lecture is ready to share yet.")}</p> : (
                        <ul className="m-0 max-h-80 w-full list-none overflow-auto border-t border-rule p-0" data-testid="export-picker">
                          {ready.map((v) => (
                            <li key={v.video_id} className="border-b border-rule">
                              <label className="flex min-h-11 cursor-pointer items-center gap-4 py-3 text-ink">
                                <input type="checkbox" className="size-5 shrink-0 accent-[var(--cta)]" checked={picked.has(v.video_id)} onChange={() => toggle(v.video_id)} aria-label={v.title} />
                                <span lang="und" className="t-body min-w-0 flex-1 truncate text-ink">{v.title}</span>
                              </label>
                            </li>
                          ))}
                        </ul>
                      )}
                      <Button variant="secondary" size="sm" disabled={count === 0} onClick={() => setStep(2)}>{tx("Next")}</Button>
                    </div>
                  }
                />
                <AccordionRow
                  label={tx("Make the share file")} title={tx("Make the share file")}
                  lead={<StepLead number="02" done={false} />} leadWidth={32}
                  open={step === 2} onOpenChange={(o) => setStep(o ? 2 : 1)}
                  body={
                    <div className="flex flex-col items-start gap-6 pt-1">
                      <label className="flex items-center gap-4 text-ink">
                        <Switch className="inline-target" checked={originals} onCheckedChange={setOriginals} aria-label={tx("Include the original videos")} />
                        <span className="t-body text-ink">{tx("Include the original videos")}</span>
                      </label>
                      <p className="t-small">{tx("Larger files; needed only to get them ready again on the other PC.")}</p>
                      <label className="flex items-center gap-4 text-ink">
                        <Switch className="inline-target" checked={withNotes} onCheckedChange={setWithNotes} aria-label={tx("Include my notes")} />
                        <span className="t-body text-ink">{tx("Include my notes")}</span>
                      </label>
                      <p className="t-small">{tx("Off by default: your notes are personal. Whoever opens the share file can read them.")}</p>
                      <Button busy={create.isPending} disabled={count === 0} onClick={exportNow}>
                        {count ? plural(count, "Make the share file for 1 lecture", "Make the share file for {count} lectures") : tx("Make the share file")}
                      </Button>
                      {count === 0 ? <p className="t-small">{tx("Choose at least one lecture in step 01.")}</p> : null}
                    </div>
                  }
                />
              </AccordionList>
            </section>
          ) : null}

          {flow === "receive" ? (
            <section aria-labelledby="receive-h">
              <Rule strong />
              <div className="flex items-center justify-between gap-4 py-6">
                <h2 id="receive-h" className="t-eyebrow">{tx("Receive lectures")}</h2>
                <Button variant="text" size="sm" onClick={() => setFlow("none")}>{tx("Cancel")}</Button>
              </div>
              <AccordionList ordered className="border-t border-rule">
                <AccordionRow
                  label={tx("Choose a share file")} title={tx("Choose a share file")} lead={<StepLead number="01" done={received > 0 && step === 2} />} leadWidth={32}
                  open={step === 1} onOpenChange={(o) => setStep(o ? 1 : 2)}
                  body={
                    <div className="flex flex-col gap-4 pt-1">
                      <div
                        className={cn("flex flex-col items-start gap-4 rounded-lg border-[1.5px] border-dashed border-control p-8", dragging && "border-ink")}
                        onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
                        onDrop={(e) => { e.preventDefault(); setDragging(false); importFiles(e.dataTransfer.files); }} data-testid="import-drop"
                      >
                        <p className="t-body">{tx("Drop a")}{" "}<code className="t-mono">{tx(".welepack")}</code>{" "}{tx("file here")}</p>
                        <Button variant="secondary" size="sm" onClick={() => fileInput.current?.click()}>{tx("Choose a file")}</Button>
                        <input ref={fileInput} type="file" accept=".welepack" hidden aria-label={tx("Choose a share file")} onChange={(e) => { if (e.target.files) importFiles(e.target.files); e.target.value = ""; }} />
                      </div>
                      {refused ? <Notice tone="danger">{tx("That is not a share file. Choose a file that ends in .welepack.")}</Notice> : null}
                    </div>
                  }
                />
                <AccordionRow
                  label={tx("Check and add")} title={tx("Check and add")} lead={<StepLead number="02" done={false} />} leadWidth={32}
                  open={step === 2} onOpenChange={(o) => setStep(o ? 2 : 1)}
                  body={
                    <div className="flex flex-col items-start gap-4 pt-1">
                      <p className="t-body">{received > 0 ? tx("WeLe is reading the file. Its lectures appear on Learn as they are added.") : tx("Choose a share file in step 01 first.")}</p>
                      <p className="t-small">{tx("Lectures you already have are skipped. The rest take a few minutes to become searchable here.")}</p>
                      {received > 0 ? <Button variant="text" size="sm" onClick={() => setAddOpen(true)}>{tx("Show progress")}</Button> : null}
                    </div>
                  }
                />
              </AccordionList>
            </section>
          ) : null}

          <section aria-labelledby="history-h">
            <Rule strong />
            <h2 id="history-h" className="t-eyebrow py-6">{tx("Share files you made")}</h2>
            {exports.isLoading ? <div role="status" aria-label={tx("Loading your share files")}><LectureRowSkeleton /></div> : null}
            {exports.error ? (
              <div className="flex flex-col gap-3">
                <Notice tone="danger" action={<Button variant="text" size="sm" onClick={() => void exports.refetch()}>{tx("Try again")}</Button>}>
                  {messageFor(exports.error instanceof ApiError ? exports.error.code : null, tx("Your share files did not load."))}
                </Notice>
                <Details code={exports.error instanceof ApiError ? exports.error.code : null}>{exports.error.message}</Details>
              </div>
            ) : null}
            {exports.data?.length ? (
              <>
                <p className="t-small mb-4">{tx("Share files are kept for 7 days.")}</p>
                <AccordionList className="border-t border-rule" data-testid="export-history">
                  {exports.data.map((e) => (
                    <ExportRow
                      key={e.bundle_id} item={e} progress={progressOf(e.job_id)} deleting={remove.isPending}
                      onDelete={() => remove.mutate(e.bundle_id, { onError: (er) => toast.error(messageFor(er instanceof ApiError ? er.code : null, tx("It was not deleted. Try again."))) })}
                    />
                  ))}
                </AccordionList>
              </>
            ) : null}
            {!exports.isLoading && !exports.error && !exports.data?.length ? <p className="t-body">{tx("You have not made a share file yet.")}</p> : null}
          </section>
        </div>
      </SplitLayout>
    </div>
  );
}
