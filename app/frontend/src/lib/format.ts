import type { Language, SingleLanguage } from "@/contracts/_generated";
import { getLocale, tx } from "@/i18n";

/** `MM:SS` under an hour, otherwise `HH:MM:SS` (UX_FOUNDATIONS "Timestamps"). */
export function formatTime(seconds: number | null | undefined, forceHours = false): string {
  const total = Math.max(0, Math.floor(seconds ?? 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const two = (n: number) => String(n).padStart(2, "0");
  return h > 0 || forceHours ? `${two(h)}:${two(m)}:${two(s)}` : `${two(m)}:${two(s)}`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null) return "";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  // ADR-0028: the number in the interface language (Latin digits in all four); units stay B, KB, MB, GB, TB
  const number = new Intl.NumberFormat(getLocale(), { maximumFractionDigits: value >= 100 || unit === 0 ? 0 : 1, minimumFractionDigits: value >= 100 || unit === 0 ? 0 : 1 }).format(value);
  return `${number} ${units[unit]}`;
}

export function formatEta(seconds: number | null | undefined): string {
  if (seconds == null) return "";
  if (seconds < 60) return `${Math.max(1, Math.round(seconds))} s`;
  if (seconds < 3600) return `${Math.round(seconds / 60)} min`;
  return `${Math.floor(seconds / 3600)} h ${Math.round((seconds % 3600) / 60)} min`;
}

/** Language names in their own script (UX_FOUNDATIONS "Multilingual text"). */
export const LANGUAGE_NAMES: Record<SingleLanguage, string> = { en: "English", hi: "हिन्दी", ta: "தமிழ்", ml: "മലയാളം" };

export function languageName(language: Language | null | undefined): string {
  if (!language) return "";
  return language === "mixed" ? tx("Mixed") : LANGUAGE_NAMES[language];
}

/** The `lang` attribute for a content element; `mixed` content uses its dominant language, English when unknown. */
export function langAttr(language: Language | null | undefined, fallback: SingleLanguage = "en"): SingleLanguage {
  return language && language !== "mixed" ? language : fallback;
}

export const SINGLE_LANGUAGES: SingleLanguage[] = ["en", "hi", "ta", "ml"];
