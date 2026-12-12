import { useEffect } from "react";
import { readShortcutMode, shortcutAllowed } from "@/lib/prefs";
import { shortcutFor } from "@/lib/shortcuts";
import { useShell } from "./ShellContext";

/** Keys that work on every screen. The player adds its own (Space, arrows, J/L, ...). */
export function useGlobalKeys() {
  const { setHelpOpen } = useShell();
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const el = event.target as HTMLElement | null;
      if (el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable)) return;
      if (shortcutFor(event.key, "global")?.shortcut.id === "help" && shortcutAllowed(event, readShortcutMode())) { // F5: the one list
        event.preventDefault();
        setHelpOpen(true);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setHelpOpen]);
}
