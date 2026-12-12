import { useEffect, useState } from "react";
import { toast } from "sonner";
import { ApiError } from "@/api/client";
import { useBackups, useJobs, useRunBackup } from "@/api/hooks";
import { whenText } from "@/features/activity";
import type { Settings, SettingsPatch } from "@/contracts/_generated";
import { Button, Input, Progress, Select, StatusDot, Switch } from "@/design";
import { formatBytes } from "@/lib/format";
import { SettingRow } from "./SettingRow";
import { getLocale, plural, tx } from "@/i18n";

/** OneDrive syncs to the cloud; the server allows it but the screen warns (FIRST_RUN_AND_OPERATIONS "Settings → Backups"). */
export function looksLikeOneDrive(path: string | null | undefined): boolean {
  return !!path && /(^|[\\/])onedrive( - [^\\/]+)?([\\/]|$)/i.test(path);
}

export function BackupsSection({ s, save }: { s: Settings; save: (id: string, change: SettingsPatch) => void }) {
  const runs = useBackups();
  const jobs = useJobs();
  const run = useRunBackup();
  const [folder, setFolder] = useState(s.backup_folder ?? "");
  const [time, setTime] = useState(s.backup_time ?? "02:00");
  useEffect(() => { setFolder(s.backup_folder ?? ""); if (s.backup_time) setTime(s.backup_time); }, [s.backup_folder, s.backup_time]);
  const history = runs.data ?? [];
  const running = history.find((r) => r.status === "running");
  const last = history.find((r) => r.status !== "running");
  const progress = running ? jobs.data?.items.find((j) => j.job_id === running.job_id)?.progress : undefined;
  return (
    <>
      <SettingRow
        id="backup_folder" label={tx("Backup folder")} htmlFor="backup-folder"
        hint={<>{tx("A folder on this PC outside the data root, such as E:\\WeLe-backups. The videos are backed up only when Include the videos is on.")}
          {looksLikeOneDrive(folder) ? <span role="alert" className="mt-2 block text-warning">{tx("This folder is inside OneDrive, so your backups will sync to the cloud.")}</span> : null}</>}
      >
        <Input id="backup-folder" size="sm" className="w-72" value={folder} placeholder={tx("Not set")} maxLength={240} onChange={(e) => setFolder(e.target.value)}
          onBlur={() => { const v = folder.trim() || null; if (v !== s.backup_folder) save("backup_folder", { backup_folder: v }); }}
          onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); }} />
      </SettingRow>
      <SettingRow id="backup_time" label={tx("Every day at")} htmlFor="backup-time" hint={tx("If WeLe is busy then, the backup runs when it is free.")}>
        <Input id="backup-time" size="sm" type="time" className="w-32" value={time} disabled={!s.backup_time}
          onChange={(e) => setTime(e.target.value)} onBlur={() => { if (s.backup_time && time && time !== s.backup_time) save("backup_time", { backup_time: time }); }} />
        <Switch className="inline-target" aria-label={tx("Daily backup")} checked={!!s.backup_time} onCheckedChange={(on) => save("backup_time", { backup_time: on ? time || "02:00" : null })} />
      </SettingRow>
      <SettingRow id="backup_keep" label={tx("Keep")} htmlFor="backup-keep" hint={tx("How many backup sets to keep.")}>
        <Select id="backup-keep" size="sm" value={String(s.backup_keep)} onChange={(e) => save("backup_keep", { backup_keep: Number(e.target.value) })}>
          {[...new Set([1, 3, 5, 7, 10, 14, 30, s.backup_keep])].sort((a, b) => a - b).map((n) => <option key={n} value={n}>{plural(n, "1 set", "{count} sets")}</option>)}
        </Select>
      </SettingRow>
      <SettingRow id="backup_include_media" label={tx("Include the videos")} htmlFor="backup-media"
        hint={tx("Each lecture's original file is copied once, then reused by every later backup. Needs as much space as the videos take now.")}>
        <Switch className="inline-target" id="backup-media" checked={s.backup_include_media} onCheckedChange={(v) => save("backup_include_media", { backup_include_media: v })} />
      </SettingRow>
      <SettingRow id="backup_now" label={tx("Back up now")}>
        <Button variant="secondary" size="sm" busy={run.isPending} disabled={!s.backup_folder}
          onClick={() => run.mutate(undefined, {
            onSuccess: () => toast(tx("Backup started")),
            onError: (error) => toast.error(error instanceof ApiError ? error.message : tx("Could not start the backup")),
          })}>{tx("Back up now")}</Button>
      </SettingRow>
      <div className="border-b border-rule py-6">
        <h3 className="t-row">{tx("History")}</h3>
        <div className="mt-3 flex flex-col gap-3" data-testid="backup-status">
          {running ? (
            <>
              <StatusDot tone="working">{tx("Backing up…")}{progress != null ? <span className="tabular"> {Math.round(progress * 100)}%</span> : null}</StatusDot>
              {progress != null ? <Progress value={progress} label={tx("Backing up")} showValue={false} className="max-w-xs" /> : null}
            </>
          ) : last ? (
            <StatusDot tone={last.status === "failed" ? "failed" : "done"}>{tx("Last backup: {when}", { when: whenText(last.started_at) })}</StatusDot>
          ) : <p className="t-body">{tx("No backup has been made yet.")}</p>}
        </div>
        {history.length ? (
          <table className="t-small mt-4 w-full text-left">
            <thead className="text-ink"><tr className="border-b border-rule"><th scope="col" className="py-2 font-medium">{tx("Date")}</th><th scope="col" className="font-medium">{tx("Status")}</th><th scope="col" className="font-medium">{tx("New data")}</th><th scope="col" className="font-medium">{tx("Total")}</th></tr></thead>
            <tbody>
              {history.slice(0, 10).map((r) => (
                <tr key={r.run_id} className="border-b border-rule">
                  <td className="py-2">{new Date(r.started_at).toLocaleString(getLocale())}</td>
                  <td>{r.status === "failed" ? <span className="text-danger" title={r.error?.message}>{tx("Failed")} · {r.error?.code}</span> : r.status === "running" ? tx("Running…") : <span title={r.set_name ?? ""}>{tx("OK")}</span>}</td>
                  <td className="tabular">{formatBytes(r.bytes_new)}</td>
                  <td className="tabular">{formatBytes(r.bytes_total)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : null}
      </div>
      <SettingRow id="restore" label={tx("Restore")} hint={<>Stop WeLe (tray menu → Stop WeLe), then run <code className="t-mono">{tx("wele backup list")}</code>{" "}{tx("and")}{" "}<code className="t-mono">wele backup restore --set &lt;timestamp&gt;</code>{" "}{tx("in a terminal in the WeLe folder.")}</>}>
        <span />
      </SettingRow>
    </>
  );
}
