import { useQuery } from "@tanstack/react-query";
import { useRef, useState, useSyncExternalStore } from "react";
import { Link } from "react-router-dom";
import { toast } from "sonner";
import { api } from "@/api/client";
import { keys } from "@/api/keys";
import type { Intake, IntakePage } from "@/contracts/_generated";
import { Button, IconButton, Notice, Progress, StatusDot } from "@/design";
import { formatBytes, formatEta } from "@/lib/format";
import { readUnfinished, writeUnfinished, type UnfinishedUpload } from "@/lib/prefs";
import { UploadQueue, type UploadItem } from "./queue";
import { tx } from "@/i18n";

/** The queue's items, re-rendering when they change. */
export function useUploads(queue: UploadQueue): UploadItem[] {
  return useSyncExternalStore(
    (listener) => queue.subscribe(listener),
    () => queue.items,
  );
}

/** A hairline row in the Add lectures sheet: the file name, what it is doing, and its buttons (AUDIT_AND_UI_BLUEPRINT 6.10). */
export function UploadRow({ item, queue }: { item: UploadItem; queue: UploadQueue }) {
  const total = item.file.size;
  const left = item.speedBps > 0 ? (total - item.bytesSent) / item.speedBps : null;
  const active = item.state === "uploading" || item.state === "finishing";
  const ended = item.state === "done" || item.state === "duplicate" || item.state === "rejected" || item.state === "cancelled";
  return (
    <li className="flex flex-col gap-2 border-b border-rule py-4" data-testid="upload-row" data-state={item.state}>
      <div className="flex items-center gap-4">
        <span className="t-body line-clamp-1 min-w-0 flex-1 font-medium text-ink" lang="en">{item.file.name}</span>
        {active ? <Button variant="text" size="sm" title={item.file.name} onClick={() => queue.pause(item.id)}>{tx("Pause")}</Button> : null}
        {item.state === "paused" || item.state === "failed" ? <Button variant="text" size="sm" title={item.file.name} onClick={() => queue.continue(item.id)}>{tx("Resume")}</Button> : null}
        {ended
          ? <IconButton icon="x" size="sm" label={tx("Dismiss {name}", { name: item.file.name })} onClick={() => queue.remove(item.id)} />
          : <IconButton icon="x" size="sm" label={tx("Cancel {name}", { name: item.file.name })} onClick={() => void queue.cancel(item.id)} />}
      </div>
      {item.state === "waiting" ? <StatusDot tone="waiting">{tx("Waiting")}</StatusDot> : null}
      {item.state === "uploading" || item.state === "paused" || item.state === "finishing" ? (
        <>
          <Progress value={total ? item.bytesSent / total : 0} label={tx("Upload of {name}", { name: item.file.name })} />
          <p className="t-small tabular">
            {item.state === "finishing" ? tx("Checking the file...") : `${formatBytes(item.bytesSent)} / ${formatBytes(total)}`}
            {item.speedBps > 0 ? ` · ${formatBytes(item.speedBps)}/s` : ""}{left != null ? ` · ${formatEta(left)} left` : ""}
            {item.state === "paused" ? " · Paused" : ""}
          </p>
        </>
      ) : null}
      {item.state === "done" ? (
        <StatusDot tone="done"><span>{tx("Added to your library")}{item.videoId ? <> · <Link className="underline underline-offset-4 hover:text-accent-text" to="/">{tx("Open library")}</Link></> : null}</span></StatusDot>
      ) : null}
      {item.state === "duplicate" ? (
        <StatusDot tone="done">
          <span>
            {item.duplicateOf ? <><span lang="en">{item.duplicateOf.title}</span>{" "}{tx("is")}</> : tx("This file is")}{" "}{tx("already in your library")}{" "}
            {item.videoId ? <Link className="font-medium underline underline-offset-4 hover:text-accent-text" to={`/videos/${item.videoId}`}>{tx("Open")}</Link> : null}
          </span>
        </StatusDot>
      ) : null}
      {item.state === "rejected" || item.state === "failed" ? <Notice tone="danger">{item.error}</Notice> : null}
    </li>
  );
}

/** Uploads that stopped before the page was reloaded: pick the same file again to continue where it stopped. */
export function Unfinished({ queue }: { queue: UploadQueue }) {
  const [items, setItems] = useState<UnfinishedUpload[]>(() => readUnfinished());
  const live = useUploads(queue);
  const refs = useRef<Record<string, HTMLInputElement | null>>({});
  const pending = items.filter((u) => !live.some((l) => l.intakeId === u.intakeId));
  if (pending.length === 0) return null;
  return (
    <section aria-labelledby="unfinished">
      <h3 id="unfinished" className="t-eyebrow pb-2">{tx("Unfinished uploads")}</h3>
      <p className="t-small pb-4">{tx("Pick the same file again to continue where it stopped.")}</p>
      <ul className="m-0 list-none border-t border-rule p-0">
        {pending.map((u) => (
          <li key={u.intakeId} className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-rule py-4">
            <span className="t-body line-clamp-1 min-w-0 flex-1 text-ink" lang="en">{u.filename}</span>
            <span className="t-small tabular">{formatBytes(u.size)}</span>
            <input
              ref={(el) => { refs.current[u.intakeId] = el; }} type="file" className="sr-only" aria-label={tx("Choose {filename} again", { filename: u.filename })}
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (!file) return;
                if (file.name !== u.filename || file.size !== u.size) { toast.error(tx("That is not {filename}", { filename: u.filename })); return; }
                queue.resume(u.intakeId, file);
              }}
            />
            <Button variant="text" size="sm" onClick={() => refs.current[u.intakeId]?.click()}>{tx("Choose the file again")}</Button>
            <IconButton
              icon="x" size="sm" label={tx("Forget {filename}", { filename: u.filename })}
              onClick={() => {
                void api.delete(`/intakes/${u.intakeId}`).catch(() => undefined);
                const rest = items.filter((x) => x.intakeId !== u.intakeId);
                writeUnfinished(rest);
                setItems(rest);
              }}
            />
          </li>
        ))}
      </ul>
    </section>
  );
}

/** Files picked up by the watch folder (I18) and YouTube downloads in progress. */
export function OtherIntakes() {
  const { data } = useQuery({ queryKey: keys.intakes, queryFn: () => api.get<IntakePage>("/intakes", { limit: 20 }), refetchInterval: 10_000 });
  const rows = (data?.items ?? []).filter((i) => (i.source_type === "watch_folder" || i.source_type === "youtube")
    && ["receiving", "downloading", "verifying"].includes(i.state));
  if (rows.length === 0) return null;
  return (
    <section aria-labelledby="other-intakes">
      <h3 id="other-intakes" className="t-eyebrow pb-4">{tx("Also adding")}</h3>
      <ul className="m-0 list-none border-t border-rule p-0">
        {rows.map((i: Intake) => (
          <li key={i.intake_id} className="flex flex-col gap-2 border-b border-rule py-4">
            <div className="flex items-center gap-4">
              <span className="t-body line-clamp-1 min-w-0 flex-1 text-ink" lang="en">{i.filename ?? i.source_url}</span>
              <span className="t-small">{i.source_type === "watch_folder" ? tx("From watch folder") : tx("YouTube")}</span>
            </div>
            {i.size_bytes ? <Progress value={i.bytes_received / i.size_bytes} label={tx("Progress of {filename}", { filename: i.filename })} /> : <p className="t-small">{i.state}</p>}
          </li>
        ))}
      </ul>
    </section>
  );
}
