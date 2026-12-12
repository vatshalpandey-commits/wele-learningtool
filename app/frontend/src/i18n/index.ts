/**
 * The interface in English, हिन्दी, தமிழ் and മലയാളം (ADR-0028).
 *
 * The English sentence is the key (`tx("Ask")`), so the English interface reads exactly as written and a missing
 * translation falls back to English instead of showing a key. `{name}` placeholders are filled from `values`.
 * The Hindi, Tamil and Malayalam catalogues are machine-drafted and marked as drafts until a native reader checks them
 * (`REVIEW.md`). `i18n.test.ts` checks that every `tx("...")` in the source exists in all three and none is unused.
 *
 * The locale is one value for the whole app: changing it sets `<html lang>` and re-renders the routes (`useLocale`).
 * Media times stay HH:MM:SS in Latin digits; dates, numbers and sizes go through `Intl` with the locale.
 */
import { useSyncExternalStore } from "react";
import hi from "./hi";
import ml from "./ml";
import ta from "./ta";

export type Locale = "en" | "hi" | "ta" | "ml";
export const LOCALES: { code: Locale; name: string }[] = [
  { code: "en", name: "English" }, { code: "hi", name: "हिन्दी" }, { code: "ta", name: "தமிழ்" }, { code: "ml", name: "മലയാളം" },
];
const CATALOGUES: Record<Exclude<Locale, "en">, Record<string, string>> = { hi, ta, ml };

function fromBrowser(): Locale {
  const lang = typeof navigator !== "undefined" ? navigator.language.slice(0, 2).toLowerCase() : "en";
  return (["hi", "ta", "ml"].includes(lang) ? lang : "en") as Locale;
}

let current: Locale = fromBrowser();
const listeners = new Set<() => void>();

export function getLocale(): Locale {
  return current;
}

/** `null` follows the browser (the `ui_locale` setting's default). */
export function setLocale(locale: Locale | null | undefined): void {
  const next = locale ?? fromBrowser();
  if (typeof document !== "undefined") document.documentElement.lang = next;
  if (next === current) return;
  current = next;
  for (const listener of [...listeners]) listener();
}

export function useLocale(): Locale {
  return useSyncExternalStore((onChange) => { listeners.add(onChange); return () => listeners.delete(onChange); }, getLocale, getLocale);
}

/** The interface text in the current language. */
export function tx(english: string, values?: Record<string, string | number | null | undefined>): string {
  const text = current === "en" ? english : CATALOGUES[current][english] ?? english;
  return values ? text.replace(/\{(\w+)\}/g, (whole, name: string) => (name in values ? String(values[name] ?? "") : whole)) : text;
}

/** `one` when the count calls for the singular in the current language, else `other`; both may use `{count}`. */
export function plural(count: number, one: string, other: string): string {
  const rule = new Intl.PluralRules(current).select(count);
  return tx(rule === "one" ? one : other, { count });
}

/** Marks English text for translation where a table defines it; `tx` (or `translated`) translates it where it is read. */
export const N = (english: string): string => english;

/** A table (record or list) whose string values are translated each time they are read. Ids and keys are left alone. */
export function translated<T extends object>(table: T): T {
  return new Proxy(table, {
    get(target, key, receiver) {
      const value: unknown = Reflect.get(target, key, receiver);
      return typeof value === "string" && typeof key === "string" ? tx(value) : value;
    },
  });
}
