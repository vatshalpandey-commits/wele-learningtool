import { useState } from "react";
import { applyTheme, readPref, writePref, type Theme } from "@/lib/prefs";
import { RadioRow } from "./SettingRow";
import { tx } from "@/i18n";

/** Settings → Appearance: the theme, as three native radios. Kept in this browser. */
export function AppearanceSection({ onSaved }: { onSaved: (id: string) => void }) {
  const [theme, setTheme] = useState<Theme>(() => readPref<Theme>("theme", "system"));
  return (
    <RadioRow
      id="theme" name="theme" label={tx("Theme")} hint={tx("System follows the light or dark setting of this PC.")} value={theme}
      options={[{ value: "system", get label() { return tx("System"); } }, { value: "light", get label() { return tx("Light"); } }, { value: "dark", get label() { return tx("Dark"); } }]}
      onChange={(next) => { writePref("theme", next); applyTheme(next); setTheme(next); onSaved("theme"); }}
    />
  );
}
