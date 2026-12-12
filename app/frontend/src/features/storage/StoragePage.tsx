import { useEffect, useMemo, useState } from "react";
import { toast } from "sonner";
import { ApiError } from "@/api/client";
import { usePatchSettings, useReclaim, useReclaimSuggestions, useSettings, useStorage, useVideos } from "@/api/hooks";
import type { ReclaimAction, ReclaimSuggestion, StorageSummary } from "@/contracts/_generated";
import {
  AccordionList, AccordionRow, Button, ConfirmDialog, Details, Field, IconCircle, Input, Notice, PageIntro, PageIntroSkeleton, Rule, SplitLayout,
  StatusDot,
} from "@/design";
import { formatBytes } from "@/lib/format";
import { messageFor } from "@/lib/messages";
import { N, plural, translated, tx } from "@/i18n";

/** What each action is called, what it removes, and whether it can be undone (SETTINGS_STORAGE_AND_BUNDLES "Storage"). */
export const RECLAIM_TEXT: Record<ReclaimAction, { label: string; removes: string; recreated: string }> = {
  delete_superseded: { get label() { return tx("Delete old results"); }, get removes() { return tx("Results that newer ones replaced, and old sets of slide images."); }, get recreated() { return tx("Nothing is lost."); } },
  empty_temporary: { get label() { return tx("Empty temporary files"); }, get removes() { return tx("Leftover temporary files, finished upload folders and old share files."); }, get recreated() { return tx("Nothing is lost. Share files can be made again."); } },
  delete_asr_audio: { get label() { return tx("Delete speech audio (re-created when needed)"); }, get removes() { return tx("The extracted speech audio of finished videos."); }, get recreated() { return tx("It is extracted again, in seconds, when a step needs it."); } },
  delete_remux_copies: { get label() { return tx("Delete repackaged playback copies (re-created fast)"); }, get removes() { return tx("Playback copies that were repackaged from the original file."); }, get recreated() { return tx("Each is made again from the original the next time the video is played."); } },
  archive_originals: { get label() { return tx("Move originals to another folder"); }, get removes() { return tx("The original files, moved (not deleted) to your archive folder."); }, get recreated() { return tx("The videos stay searchable and playable. Re-running an early step needs the archive folder to be connected."); } },
};

export const LEVEL_TEXT: Record<StorageSummary["level"], string> = translated({
  ok: N("Within budget"), warn: N("Getting full"), critical: N("Almost full"),
});

type ClassKey = "originals" | "playback" | "frames" | "other";

/** The usage bar's four segments: ink at 100, 70, 45 and 25 % (AUDIT_AND_UI_BLUEPRINT 6.6). */
const SEGMENTS: { key: ClassKey; label: string; opacity: string }[] = [
  { key: "originals", get label() { return tx("Originals"); }, opacity: "opacity-100" },
  { key: "playback", get label() { return tx("Playback copies"); }, opacity: "opacity-70" },
  { key: "frames", get label() { return tx("Slide images"); }, opacity: "opacity-45" },
  { key: "other", get label() { return tx("Speech audio and search data"); }, opacity: "opacity-25" },
];

function bytesByClass(s: StorageSummary): Record<ClassKey, number> {
  return { originals: s.by_class.source, playback: s.by_class.playback, frames: s.by_class.frames, other: s.by_class.audio + s.by_class.artifacts };
}

/** 8 px tall, `rule` track, the budget as a 1.5 px ink tick; under it a legend with a swatch per segment. */
function UsageBar({ summary }: { summary: StorageSummary }) {
  const budget = summary.budget_bytes ?? 0;
  const scale = Math.max(budget, summary.used_bytes, 1);
  const parts = bytesByClass(summary);
  const total = summary.used_bytes || 1;
  const pct = budget > 0 ? Math.round((summary.used_bytes / budget) * 100) : 0;
  return (
    <div className="flex flex-col gap-4">
      <div
        className="relative h-2 w-full bg-rule" role="progressbar" aria-label={tx("Storage budget used")} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.min(100, pct)}
        aria-valuetext={budget > 0 ? `${pct}% of ${formatBytes(budget)}` : formatBytes(summary.used_bytes)}
      >
        <div className="flex h-full" aria-hidden>
          {SEGMENTS.map(({ key, opacity }) => parts[key] > 0 ? <span key={key} className={`h-full bg-ink ${opacity}`} style={{ width: `${(parts[key] / scale) * 100}%` }} /> : null)}
        </div>
        {budget > 0 ? <span className="absolute -top-1 bottom-[-4px] w-[1.5px] bg-ink" style={{ left: `${(budget / scale) * 100}%` }} aria-hidden data-testid="budget-tick" /> : null}
      </div>
      {summary.used_bytes > 0 ? (
        <ul className="t-small m-0 flex list-none flex-col gap-2 p-0" data-testid="by-class">
          {SEGMENTS.filter(({ key }) => parts[key] > 0).map(({ key, label, opacity }) => (
            <li key={key} className="flex items-center gap-2 text-ink">
              <span className={`size-2 shrink-0 bg-ink ${opacity}`} aria-hidden />
              <span>{label} {Math.round((parts[key] * 100) / total)}%<span className="tabular text-body"> · {formatBytes(parts[key])}</span></span>
            </li>
          ))}
        </ul>
      ) : <p className="t-small">{tx("Nothing is stored yet.")}</p>}
      <p className="t-small">{tx("{size} free on the drive.", { size: formatBytes(summary.free_disk_bytes) })}</p>
    </div>
  );
}

function ReclaimRow({ item, archiveSet, titles }: { item: ReclaimSuggestion; archiveSet: boolean; titles: Map<string, string> }) {
  const text = RECLAIM_TEXT[item.action];
  const reclaim = useReclaim();
  const [confirm, setConfirm] = useState(false);
  const needsFolder = item.requires_archive_root && !archiveSet;
  const count = item.video_ids.length;
  const verb = item.action === "archive_originals" ? tx("Move") : tx("Free");
  return (
    <AccordionRow
      label={tx("Details of {label}", { label: text.label })} title={text.label}
      meta={
        <>
          <span className="tabular">{formatBytes(item.bytes)}</span>{" "}{count ? plural(count, "across 1 lecture.", "across {count} lectures.") : tx("across your lectures.")}{" "}{text.recreated}
        </>
      }
      body={
        <div className="flex flex-col items-start gap-4 pt-1">
          <p className="t-body"><strong className="font-semibold text-ink">{tx("Removes:")}</strong> {text.removes}</p>
          {count ? (
            <div>
              <p className="t-small font-medium text-ink">{plural(count, "From this lecture:", "From these {count} lectures:")}</p>
              <ul className="t-small m-0 mt-2 max-h-40 list-disc space-y-1 overflow-auto ps-5" data-testid="reclaim-preview">
                {item.video_ids.map((id) => <li key={id} lang="und">{titles.get(id) ?? "A lecture"}</li>)}
              </ul>
            </div>
          ) : null}
          <Button variant="secondary" size="sm" disabled={needsFolder || reclaim.isPending} title={needsFolder ? tx("Choose an archive folder first") : undefined} onClick={() => setConfirm(true)}>
            {verb} {formatBytes(item.bytes)}
          </Button>
          {needsFolder ? <p className="t-small">{tx("Choose an archive folder first.")}</p> : null}
          <ConfirmDialog
            open={confirm} onOpenChange={setConfirm} title={`${text.label}?`} description={tx("This frees about {v1}.", { v1: formatBytes(item.bytes) })}
            confirm={item.action === "archive_originals" ? tx("Move them") : tx("Free up")} cancel="Cancel" destructive={false} busy={reclaim.isPending}
            onConfirm={() => reclaim.mutate({ action: item.action }, {
              onSuccess: () => { toast(tx("Freeing up space. You can follow it under Activity.")); setConfirm(false); },
              onError: (e) => toast.error(messageFor(e instanceof ApiError ? e.code : null, tx("It did not start. Try again."))),
            })}
          >
            <p className="t-body"><strong className="font-semibold text-ink">{tx("Removes:")}</strong> {text.removes}</p>
            <p className="t-body"><strong className="font-semibold text-ink">{tx("Afterwards:")}</strong> {text.recreated}</p>
          </ConfirmDialog>
        </div>
      }
      liProps={{ "data-testid": "reclaim-row", "data-action": item.action }}
    />
  );
}

/** Storage (I12; AUDIT_AND_UI_BLUEPRINT 6.6): the budget, what uses it, and ways to free space. */
export function StoragePage() {
  const storage = useStorage();
  const suggestions = useReclaimSuggestions();
  const settings = useSettings();
  const patch = usePatchSettings();
  const library = useVideos({});
  const titles = useMemo(() => new Map((library.data?.pages ?? []).flatMap((p) => p.items).map((v) => [v.video_id, v.title])), [library.data]);
  const [budget, setBudget] = useState("");
  const [archive, setArchive] = useState("");
  const s = settings.data;
  useEffect(() => {
    if (s) { setBudget(s.storage_budget_gb != null ? String(s.storage_budget_gb) : ""); setArchive(s.archive_root ?? ""); }
  }, [s]);
  const save = (change: Parameters<typeof patch.mutate>[0], label: string) =>
    patch.mutate(change, {
      onSuccess: () => { toast(tx("{label} saved", { label })); void storage.refetch(); void suggestions.refetch(); },
      onError: (e) => {
        toast.error(e instanceof ApiError && e.code === "E_VALIDATION" ? e.message : messageFor(e instanceof ApiError ? e.code : null, `The ${label.toLowerCase()} was not saved.`));
        if (s) { setBudget(s.storage_budget_gb != null ? String(s.storage_budget_gb) : ""); setArchive(s.archive_root ?? ""); }
      },
    });

  const shell = (children: React.ReactNode) => <div className="page pt-8 lg:pt-16">{children}</div>;
  if (storage.isLoading) {
    return shell(
      <div className="flex max-w-[44ch] flex-col gap-6">
        <PageIntro eyebrow={tx("Storage")} title={<em>{tx("Storage.")}</em>} />
        <p className="t-small" role="status">{tx("Loading…")}</p>
        <PageIntroSkeleton />
      </div>,
    );
  }
  if (!storage.data) {
    const code = storage.error instanceof ApiError ? storage.error.code : null;
    return shell(
      <div className="flex max-w-[60ch] flex-col gap-6">
        <PageIntro eyebrow={tx("Storage")} title={<em>{tx("Storage.")}</em>} />
        <Notice tone="danger" action={<Button variant="text" size="sm" onClick={() => void storage.refetch()}>{tx("Try again")}</Button>}>{tx("The storage numbers did not load.")}</Notice>
        <Details code={code}>{storage.error?.message}</Details>
      </div>,
    );
  }
  const summary = storage.data;
  const freeable = (suggestions.data ?? []).filter((x) => x.action !== "archive_originals").reduce((n, x) => n + x.bytes, 0);
  const pct = summary.budget_bytes ? Math.round((summary.used_bytes / summary.budget_bytes) * 100) : null;

  const context = (
    <div className="flex flex-col gap-12">
      <PageIntro
        eyebrow={tx("Storage")} title={<><em>{formatBytes(summary.used_bytes)}</em>{" "}{tx("of lectures.")}</>}
        lead={<><span data-testid="freeable">{formatBytes(freeable)}</span>{" "}{tx("can be freed safely.")}</>}
      />
      <div className="flex flex-col gap-4">
        {summary.level !== "ok" ? (
          <Notice tone={summary.level === "critical" ? "danger" : "warning"}>
            {pct != null ? tx("Your lectures use {pct}% of the {budget} you set aside.", { pct, budget: formatBytes(summary.budget_bytes) }) : tx("Your lectures use {size}.", { size: formatBytes(summary.used_bytes) })}
          </Notice>
        ) : null}
        <div data-testid="storage-level"><StatusDot tone={summary.level === "ok" ? "done" : summary.level === "warn" ? "attention" : "failed"}>{LEVEL_TEXT[summary.level]}</StatusDot></div>
        <UsageBar summary={summary} />
      </div>
      <Field label={tx("Budget (GB)")} hint={tx("At least 10. Warnings appear at {v1}% and 95%.", { v1: s?.storage_warn_pct ?? 80 })}>
        <Input
          size="sm" className="w-28" inputMode="numeric" value={budget} onChange={(e) => setBudget(e.target.value.replace(/\D/g, ""))}
          onBlur={() => { const n = Number(budget); if (n >= 10 && n !== s?.storage_budget_gb) save({ storage_budget_gb: n }, tx("Budget")); else if (s) setBudget(String(s.storage_budget_gb ?? "")); }}
          onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }}
        />
      </Field>
    </div>
  );

  return shell(
    <SplitLayout variant="A" context={context}>
      <div className="flex flex-col gap-16">
        <section aria-labelledby="free-up">
          <Rule strong />
          <h2 id="free-up" className="t-title py-6">{tx("Free up space")}</h2>
          {suggestions.data?.length ? (
            <AccordionList className="border-t border-rule">
              {suggestions.data.map((item) => <ReclaimRow key={item.action} item={item} archiveSet={!!s?.archive_root} titles={titles} />)}
            </AccordionList>
          ) : <p className="t-body">{tx("Nothing can be freed right now.")}</p>}
          <div className="mt-8">
            <Field label={tx("Archive folder")} hint={tx("A folder on another drive, such as E:\\WeLe-archive. Lectures moved there stay searchable and playable.")}>
              <Input
                className="max-w-md" value={archive} placeholder={tx("Not set")} maxLength={240} onChange={(e) => setArchive(e.target.value)}
                onBlur={() => { const v = archive.trim() || null; if (v !== (s?.archive_root ?? null)) save({ archive_root: v }, tx("Archive folder")); }}
                onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }}
              />
            </Field>
          </div>
        </section>

        {summary.top_videos.length ? (
          <section aria-labelledby="largest">
            <Rule strong />
            <h2 id="largest" className="t-title py-6">{tx("Largest lectures")}</h2>
            <AccordionList className="border-t border-rule" data-testid="top-videos">
              {summary.top_videos.slice(0, 5).map((v) => (
                <AccordionRow
                  key={v.video_id} label={v.title} title={<span lang="und">{v.title}</span>} to={`/videos/${v.video_id}`}
                  meta={<span className="tabular">{formatBytes(v.bytes)}</span>} trailing={<IconCircle icon="arrow-right" />}
                />
              ))}
            </AccordionList>
          </section>
        ) : null}
      </div>
    </SplitLayout>,
  );
}
