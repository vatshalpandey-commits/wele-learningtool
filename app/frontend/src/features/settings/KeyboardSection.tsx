import { useState } from "react";
import { readShortcutMode, writePref, type ShortcutMode } from "@/lib/prefs";
import { RadioRow } from "./SettingRow";
import { tx } from "@/i18n";

/** Kept in this browser (it is about this keyboard, not about the library), so it needs no server setting. */
export function KeyboardSection({ onSaved }: { onSaved: (id: string) => void }) {
  const [mode, setMode] = useState<ShortcutMode>(() => readShortcutMode());
  return (
    <RadioRow
      id="shortcuts" name="shortcuts" label={tx("Letter shortcuts")} value={mode}
      hint={tx("Keys such as J, L, M and T control the player. Switch them off, or put them behind Alt, if you use speech input or they get in your way. Space and the arrow keys always work.")}
      options={[{ value: "on", get label() { return tx("On"); } }, { value: "with_alt", get label() { return tx("Only with Alt"); } }, { value: "off", get label() { return tx("Off"); } }]}
      onChange={(next) => { setMode(next); writePref("shortcuts", next); onSaved("shortcuts"); }}
    />
  );
}
