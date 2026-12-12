import { useId, useState } from "react";
import { Button, Select, Switch } from "@/design";
import { LANGUAGE_NAMES, SINGLE_LANGUAGES } from "@/lib/format";
import type { LanguagePin } from "@/lib/prefs";
import { tx } from "@/i18n";

export type AskScope = "video" | "library";

/**
 * What a question is about, the language of the answer, and "think longer" (deep mode), behind one text button under the
 * composer (M13). The button says how many differ from their default: "Options · 1 changed".
 */
export function AskOptions({ showScope, scope, defaultScope, onScope, pin, onPin, deep, onDeep }: {
  /** Inside a lecture the learner may ask the whole library instead; the library sheet is always about the library. */
  showScope: boolean;
  scope: AskScope;
  defaultScope: AskScope;
  onScope: (scope: AskScope) => void;
  pin: LanguagePin;
  onPin: (pin: LanguagePin) => void;
  deep: boolean;
  onDeep: (deep: boolean) => void;
}) {
  const [open, setOpen] = useState(false);
  const id = useId();
  const changed = (showScope && scope !== defaultScope ? 1 : 0) + (pin !== "auto" ? 1 : 0) + (deep ? 1 : 0);
  return (
    <div className="flex flex-col gap-4">
      <Button variant="text" size="sm" className="self-start" aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}>
        {changed > 0 ? tx("Options · {changed} changed", { changed }) : tx("Options")}
      </Button>
      <div id={id} hidden={!open} className="flex flex-wrap items-end gap-6" data-testid="ask-options">
        {showScope ? (
          <label className="t-small flex flex-col gap-2 font-medium text-ink">{tx("Ask about")}
            <Select size="sm" aria-label={tx("Scope")} value={scope} onChange={(e) => onScope(e.target.value as AskScope)}>
              <option value="video">{tx("This video")}</option><option value="library">{tx("Whole library")}</option>
            </Select>
          </label>
        ) : null}
        <label className="t-small flex flex-col gap-2 font-medium text-ink">{tx("Language")}
          <Select size="sm" aria-label={tx("Language")} value={pin} onChange={(e) => onPin(e.target.value as LanguagePin)}>
            <option value="auto">{tx("Auto")}</option>
            {SINGLE_LANGUAGES.map((l) => <option key={l} value={l} lang={l}>{LANGUAGE_NAMES[l]}</option>)}
          </Select>
        </label>
        <label className="t-small flex h-9 items-center gap-2 font-medium text-ink" title={tx("Uses the larger model: slower, more careful")}>
          {tx("Think longer")}{" "}<Switch aria-label={tx("Deep mode")} checked={deep} onCheckedChange={onDeep} />
        </label>
      </div>
    </div>
  );
}
