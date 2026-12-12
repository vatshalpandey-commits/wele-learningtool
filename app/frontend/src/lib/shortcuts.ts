import { tx } from "@/i18n";
/**
 * The one keyboard map (AUDIT_AND_UI_BLUEPRINT F5, fix M14): the shortcuts dialog and the key handlers both read this list,
 * so the help cannot drift from what the keys do.
 *
 * `match` holds the `KeyboardEvent.key` values (letters in lower case) a row answers to; `keys` is how the row is shown.
 * `character` keys obey the learner's setting (on, only with Alt, off; WCAG 2.1.4); Space, the arrows and Escape always work.
 */
export type ShortcutScope = "global" | "lecture";

export interface Shortcut {
  id: string;
  keys: string;
  match: string[];
  label: string;
  scope: ShortcutScope;
  character: boolean;
}

export const SHORTCUTS: Shortcut[] = [
  { id: "help", keys: "?", match: ["?"], get label() { return tx("Show this list"); }, scope: "global", character: true },
  { id: "play", keys: "Space", match: [" "], get label() { return tx("Play / pause"); }, scope: "lecture", character: false },
  { id: "seek5", keys: "← / →", match: ["ArrowLeft", "ArrowRight"], get label() { return tx("Back / forward 5 s"); }, scope: "lecture", character: false },
  { id: "seek10", keys: "J / L", match: ["j", "l"], get label() { return tx("Back / forward 10 s"); }, scope: "lecture", character: true },
  { id: "slide", keys: ", / .", match: [",", "."], get label() { return tx("Previous / next slide"); }, scope: "lecture", character: true },
  { id: "chapter", keys: "[ / ]", match: ["[", "]"], get label() { return tx("Previous / next chapter"); }, scope: "lecture", character: true },
  { id: "panel", keys: "O · T · S", match: ["o", "t", "s"], get label() { return tx("Outline, Transcript or Slides tab"); }, scope: "lecture", character: true },
  { id: "tab", keys: "1 – 4", match: ["1", "2", "3", "4"], get label() { return tx("The four tabs, in order"); }, scope: "lecture", character: true },
  { id: "ask", keys: "/", match: ["/"], get label() { return tx("Focus the question box"); }, scope: "lecture", character: true },
  { id: "record", keys: "M", match: ["m"], get label() { return tx("Start or stop voice recording"); }, scope: "lecture", character: true },
  { id: "note", keys: "N", match: ["n"], get label() { return tx("Write a note at this moment"); }, scope: "lecture", character: true },
  { id: "focus", keys: "Z", match: ["z"], get label() { return tx("Focus mode: only the video and questions"); }, scope: "lecture", character: true },
  { id: "leave", keys: "Esc", match: ["Escape"], get label() { return tx("Leave focus mode"); }, scope: "lecture", character: false },
  { id: "read", keys: "R", match: ["r"], get label() { return tx("Switch between Watch and Read"); }, scope: "lecture", character: true },
];

/** Keys that still work but are not listed (F5: C was the Chapters tab; it now opens the Outline). */
export const ALIASES: Record<string, string> = { c: "o" };

/** The row a key belongs to, after aliases; undefined when no shortcut uses it. */
export function shortcutFor(key: string, scope: ShortcutScope): { shortcut: Shortcut; key: string } | undefined {
  const k = ALIASES[key] ?? key;
  const shortcut = SHORTCUTS.find((s) => s.scope === scope && s.match.includes(k));
  return shortcut ? { shortcut, key: k } : undefined;
}

/** How a row's keys read under the learner's setting: "Alt + J / L" when letters need Alt. */
export function shownKeys(shortcut: Shortcut, mode: "on" | "with_alt" | "off"): string {
  return shortcut.character && mode === "with_alt" ? `Alt + ${shortcut.keys}` : shortcut.keys;
}
