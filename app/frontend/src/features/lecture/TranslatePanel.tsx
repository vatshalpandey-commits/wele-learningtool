import { useState } from "react";
import { ApiError } from "@/api/client";
import { useTranscript } from "@/api/hooks";
import { IconButton, Notice, Select } from "@/design";
import { readPref } from "@/lib/prefs";
import { messageFor } from "@/lib/messages";
import { tx } from "@/i18n";


type Target = "en" | "hi" | "ta" | "ml";

/** "Translate this": the selected lines in another transcript view (the CPU translation the transcript already uses). */
export function TranslatePanel({ videoId, ids, onClose }: { videoId: string; ids: string[]; onClose: () => void }) {
  const pinned = readPref<string>("language_pin", "auto");
  const [target, setTarget] = useState<Target>(pinned === "hi" || pinned === "ta" || pinned === "ml" ? pinned : "en");
  const { data, isLoading, error } = useTranscript(videoId, target);
  const lines = (data?.segments ?? []).filter((s) => ids.includes(s.segment_id));
  return (
    <div className="flex flex-col gap-3 rounded-md border border-ink bg-canvas px-4 py-3" data-testid="translate-panel">
      <div className="flex items-center gap-4">
        <label className="t-small flex items-center gap-2 font-medium text-ink">{tx("Translate into")}
          <Select size="sm" aria-label={tx("Translate into")} value={target} onChange={(e) => setTarget(e.target.value as Target)}>
            <option value="en">{tx("English")}</option><option value="hi" lang="hi">हिन्दी</option><option value="ta" lang="ta">தமிழ்</option><option value="ml" lang="ml">മലയാളം</option>
          </Select>
        </label>
        <IconButton icon="x" size="sm" label={tx("Close the translation")} className="ml-auto" onClick={onClose} />
      </div>
      {data?.status === "translating" ? <Notice>{tx("Translating this lecture. It shows here when it is ready.")}</Notice> : null}
      {isLoading ? <p className="t-small" role="status">{tx("Loading…")}</p> : null}
      {error ? <Notice tone="danger">{messageFor(error instanceof ApiError ? error.code : null)}</Notice> : null}
      {data?.status !== "translating" ? lines.map((s) => <p key={s.segment_id} lang={target} className="t-body text-ink">{s.text}</p>) : null}
    </div>
  );
}
