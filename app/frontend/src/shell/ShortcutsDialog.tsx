import { Link } from "react-router-dom";
import { Dialog, DialogContent, Kbd, Rule } from "@/design";
import { readShortcutMode } from "@/lib/prefs";
import { SHORTCUTS, shownKeys, type ShortcutScope } from "@/lib/shortcuts";
import { cn } from "@/lib/utils";
import { useShell } from "./ShellContext";
import { tx } from "@/i18n";

const GROUPS: { scope: ShortcutScope; title: string }[] = [
  { scope: "global", get title() { return tx("Everywhere"); } },
  { scope: "lecture", get title() { return tx("In a lecture"); } },
];

/**
 * Keyboard shortcuts (AUDIT_AND_UI_BLUEPRINT F5, 6.10): the one list in `lib/shortcuts.ts`, as two hairline lists. With
 * "Only with Alt" the keys read "Alt + J"; with "Off" the letter rows are greyed and the note says they are switched off.
 */
export function ShortcutsDialog() {
  const { helpOpen, setHelpOpen } = useShell();
  const mode = readShortcutMode();
  return (
    <Dialog open={helpOpen} onOpenChange={setHelpOpen}>
      <DialogContent title={tx("Keyboard shortcuts")} description={tx("Shortcuts are off while you type in a text field.")}>
        <ShortcutLists mode={mode} />
        <p className="t-small">
          {mode === "off" ? `${tx("Letter shortcuts are switched off.")} ` : mode === "with_alt" ? `${tx("Letter shortcuts need the Alt key.")} ` : ""}
          {tx("You can switch letter shortcuts off, or put them behind Alt, in")}{" "}<Link className="underline decoration-1 underline-offset-4" to="/settings" onClick={() => setHelpOpen(false)}>{tx("Settings")}</Link>.
        </p>
      </DialogContent>
    </Dialog>
  );
}

/** The two lists of the dialog, from the one keyboard map (F5). */
export function ShortcutLists({ mode }: { mode: "on" | "with_alt" | "off" }) {
  return (
    <>
      {GROUPS.map(({ scope, title }) => (
        <section key={scope} aria-labelledby={`keys-${scope}`} className="flex flex-col">
          <h3 id={`keys-${scope}`} className="t-eyebrow mb-4">{title}</h3>
          <Rule strong />
          <dl data-testid={`shortcuts-${scope}`}>
            {SHORTCUTS.filter((s) => s.scope === scope).map((s) => (
              <div key={s.id} data-shortcut={s.id} className={cn("flex items-center gap-6 border-b border-rule py-3", s.character && mode === "off" && "opacity-40")}>
                <dt className="w-36 shrink-0"><Kbd>{shownKeys(s, mode)}</Kbd></dt>
                <dd className="t-small text-ink">{s.label}</dd>
              </div>
            ))}
          </dl>
        </section>
      ))}
    </>
  );
}
