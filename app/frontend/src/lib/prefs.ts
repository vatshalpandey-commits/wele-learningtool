/**
 * UI preferences in localStorage: theme, panel sizes, language pin, and the IDs of unfinished uploads. Nothing else is
 * stored there: never answers or transcripts . Every access is guarded: a private window or blocked
 * storage must not break the app.
 */
import type { SingleLanguage } from "@/contracts/_generated";

const PREFIX = "wele.";

export function readPref<T>(name: string, fallback: T): T {
  try {
    const raw = window.localStorage.getItem(PREFIX + name);
    return raw === null ? fallback : (JSON.parse(raw) as T);
  } catch {
    return fallback;
  }
}

/** True when the value was stored; false when storage is blocked or full (C2: a caller that keeps the learner's writing must know). */
export function writePref(name: string, value: unknown): boolean {
  try {
    window.localStorage.setItem(PREFIX + name, JSON.stringify(value));
    return true;
  } catch {
    return false; /* storage is blocked or full: a preference is simply not remembered */
  }
}

export function removePref(name: string): void {
  try {
    window.localStorage.removeItem(PREFIX + name);
  } catch {
    /* storage is blocked */
  }
}

export type Theme = "system" | "light" | "dark";

export function systemPrefersDark(): boolean {
  return !!window.matchMedia?.("(prefers-color-scheme: dark)").matches;
}

export function applyTheme(theme: Theme): void {
  const dark = theme === "dark" || (theme === "system" && systemPrefersDark());
  document.documentElement.classList.toggle("dark", dark);
}

export type LanguagePin = SingleLanguage | "auto";

/** A unfinished upload: enough to ask for the file again and continue from `bytes_received`. */
export interface UnfinishedUpload {
  intakeId: string;
  filename: string;
  size: number;
}

export function readUnfinished(): UnfinishedUpload[] {
  return readPref<UnfinishedUpload[]>("unfinished_uploads", []);
}

export function writeUnfinished(items: UnfinishedUpload[]): void {
  writePref("unfinished_uploads", items);
}

/**
 * Single-key shortcuts (J, L, M, T ...) can be switched off or moved behind Alt, so that speech input and stray key
 * presses do not trigger them (WCAG 2.1.4). Space and the arrow keys on the player are not character keys and stay on.
 */
export type ShortcutMode = "on" | "with_alt" | "off";

export function readShortcutMode(): ShortcutMode {
  const value = readPref<ShortcutMode>("shortcuts", "on");
  return value === "with_alt" || value === "off" ? value : "on";
}

export function shortcutAllowed(event: Pick<KeyboardEvent, "altKey" | "ctrlKey" | "metaKey">, mode: ShortcutMode): boolean {
  if (mode === "off" || event.ctrlKey || event.metaKey) return false;
  return mode === "with_alt" ? event.altKey : !event.altKey;
}

export const PLAYBACK_RATES = [0.75, 1, 1.25, 1.5, 1.75, 2] as const;

export function readPlaybackRate(): number {
  const value = readPref<number>("playback_rate", 1);
  return (PLAYBACK_RATES as readonly number[]).includes(value) ? value : 1;
}
