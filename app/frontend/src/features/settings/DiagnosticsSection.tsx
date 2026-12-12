import { useState } from "react";
import { useCreateDiagnostics } from "@/api/hooks";
import type { DiagnosticsResult } from "@/contracts/_generated";
import { Button, Notice } from "@/design";
import { formatBytes } from "@/lib/format";
import { SettingRow } from "./SettingRow";
import { getLocale, tx } from "@/i18n";

export function DiagnosticsSection() {
  const create = useCreateDiagnostics();
  const [result, setResult] = useState<DiagnosticsResult | null>(null);
  const [failed, setFailed] = useState(false);
  return (
    <>
      <SettingRow id="diagnostics" label={tx("Diagnostics file")} hint={tx("A zip that is safe to share when you ask for help. The link works for 7 days.")}>
        <div className="flex flex-col items-start gap-3 sm:items-end">
          <Button variant="secondary" size="sm" busy={create.isPending}
            onClick={() => { setFailed(false); create.mutate(undefined, { onSuccess: setResult, onError: () => setFailed(true) }); }}>
            {create.isPending ? tx("Creating…") : tx("Make a diagnostics file")}
          </Button>
          {result ? (
            <Button asChild variant="text" size="sm">
              <a href={result.download_url} download>{tx("Download ({size}, until {date})", { size: formatBytes(result.size_bytes), date: new Date(result.expires_at).toLocaleDateString(getLocale()) })}</a>
            </Button>
          ) : null}
        </div>
      </SettingRow>
      {failed ? <Notice tone="danger" className="my-4">{tx("The diagnostics file was not made. Try again.")}</Notice> : null}
      <div className="grid grid-cols-1 gap-8 border-b border-rule py-6 sm:grid-cols-2">
        <div><h3 className="t-row">{tx("Included")}</h3><p className="t-small mt-1">{tx("Logs from the last 7 days, check results, versions, settings, graphics card readings, recent activity and network events.")}</p></div>
        <div><h3 className="t-row">{tx("Never included")}</h3><p className="t-small mt-1">{tx("Videos, transcripts, slide text, questions, answers, video titles, tokens. Titles shorter than 8 characters are left in the logs so ordinary words stay readable.")}</p></div>
      </div>
    </>
  );
}
