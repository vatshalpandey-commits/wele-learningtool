import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { useStorage } from "@/api/hooks";
import type { StorageSummary } from "@/contracts/_generated";
import { Button, Notice } from "@/design";
import { formatBytes } from "@/lib/format";
import { tx } from "@/i18n";

/** Appears at or above the warning level (I12), with a link to /storage. Hidden while the storage API does not answer. */
export function StorageNotice() {
  const summary = useStorage(); // S8: the one storage query
  const live = useQuery<Record<string, unknown> | undefined>({ queryKey: ["storage-warning"], queryFn: () => undefined, enabled: false });
  const data = summary.data;
  const level = (live.data?.level as StorageSummary["level"] | undefined) ?? data?.level;
  if (!level || level === "ok") return null;
  const used = (live.data?.used_bytes as number | undefined) ?? data?.used_bytes ?? 0;
  const budget = (live.data?.budget_bytes as number | undefined) ?? data?.budget_bytes ?? null;
  return (
    <Notice
      tone={level === "critical" ? "danger" : "warning"}
      action={<Button asChild variant="text" size="sm"><Link to="/storage">{tx("Free up space")}</Link></Button>}
    >
      {budget ? tx("Your lectures use {pct}% of the {budget} you set aside.", { pct: Math.round((used / budget) * 100), budget: formatBytes(budget) }) : tx("Your lectures use {size}.", { size: formatBytes(used) })}
    </Notice>
  );
}
