import { useEffect, useRef } from "react";
import { readShortcutMode, shortcutAllowed } from "@/lib/prefs";
import { shortcutFor } from "@/lib/shortcuts";

/** A lecture shortcut's handler: gets the key (after aliases) and the focused element; true when it used the key. */
export type LectureKeyHandler = (key: string, el: HTMLElement | null) => boolean;

/**
 * The lecture screen's keyboard shortcuts (F5): one window listener, attached once; the handlers are kept in a ref (H1).
 * The rows of `lib/shortcuts.ts` decide which key goes to which handler, so the help dialog lists exactly these keys.
 * Nothing happens while typing in a text field, while a dialog is open on top (M17), or when a list already used the key.
 * Character keys obey the learner's setting (on, only with Alt, off; WCAG 2.1.4); Space, the arrows and Escape always work.
 */
export function useLectureKeys(handlers: Partial<Record<string, LectureKeyHandler>>): void {
  const ref = useRef(handlers);
  ref.current = handlers;
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.defaultPrevented) return; // a list (the slide strip) already used the key
      if (document.querySelector('[role="dialog"][data-state="open"]')) return; // M17: a dialog on top has the keys
      const el = event.target as HTMLElement | null;
      const tag = el?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el?.isContentEditable) return;
      const found = shortcutFor(event.key.length === 1 ? event.key.toLowerCase() : event.key, "lecture");
      if (!found) return;
      if (found.shortcut.character ? !shortcutAllowed(event, readShortcutMode()) : event.altKey) return;
      if (ref.current[found.shortcut.id]?.(found.key, el)) event.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
}
