import { afterEach, describe, expect, it } from "vitest";
import { messageFor } from "@/lib/messages";
import hi from "./hi";
import { getLocale, plural, setLocale, translated, tx, N } from "./index";
import ml from "./ml";
import ta from "./ta";

// Every source file of the interface, as text (Vite reads them at test time).
const SOURCES = import.meta.glob(["/src/**/*.ts", "/src/**/*.tsx", "!/src/**/*.test.*", "!/src/i18n/**", "!/src/test/**"],
  { query: "?raw", import: "default", eager: true }) as Record<string, string>;

const STR = String.raw`"(?:[^"\\]|\\.)*"`;

function usedKeys(): Set<string> {
  const keys = new Set<string>();
  for (const source of Object.values(SOURCES)) {
    for (const m of source.matchAll(new RegExp(String.raw`\b(?:tx|N)\(\s*(${STR})`, "g"))) keys.add(JSON.parse(m[1]) as string);
    for (const m of source.matchAll(new RegExp(String.raw`\bplural\([^,]+,\s*(${STR}),\s*(${STR})`, "g"))) {
      keys.add(JSON.parse(m[1]) as string);
      keys.add(JSON.parse(m[2]) as string);
    }
  }
  return keys;
}

afterEach(() => setLocale("en"));

describe("the interface in four languages (ADR-0028)", () => {
  it("has every interface string in Hindi, Tamil and Malayalam, and no string that is not used", () => {
    const used = usedKeys();
    expect(used.size).toBeGreaterThan(600);
    for (const [name, catalogue] of Object.entries({ hi, ta, ml })) {
      expect([...used].filter((k) => !(k in catalogue)), `missing in ${name}`).toEqual([]);
      expect(Object.keys(catalogue).filter((k) => !used.has(k)), `unused in ${name}`).toEqual([]);
      for (const [english, text] of Object.entries(catalogue)) { // the same {placeholders} on both sides
        expect((text.match(/\{\w+\}/g) ?? []).sort(), `${name}: ${english}`).toEqual((english.match(/\{\w+\}/g) ?? []).sort());
      }
    }
  });

  it("leaves no interface text outside tx(): no literal eyebrow, title or label, and no bare English between tags", () => {
    const found: string[] = [];
    for (const [file, source] of Object.entries(SOURCES)) {
      source.split("\n").forEach((line, i) => {
        if (/^\s*(\/\/|\*|\/\*|import )/.test(line)) return;
        const literal = /\b(?:eyebrow|title|label|placeholder|aria-label)(?:="|:\s*")([^"{}]*[A-Za-z]{2,}[^"{}]*)"/.exec(line);
        if (literal && !/^(?:English|[a-z0-9_./:#-]+)$/.test(literal[1])) found.push(`${file}:${i + 1}: ${literal[1]}`);
        const text = />\s*([A-Z][a-z]+(?: [A-Za-z]+)+)\s*(?=<|\{)/.exec(line);
        if (text && !/\b(?:Promise|void|Array)\b/.test(text[1])) found.push(`${file}:${i + 1}: ${text[1]}`);
        if (!file.endsWith(".tsx")) return;
        const branch = /(?:\?|\s:)\s*"([A-Z][a-z]+(?: [a-z]+)+[^"]*)"/.exec(line); // cond ? "Some words" : "Other words"
        if (branch) found.push(`${file}:${i + 1}: ${branch[1]}`);
        const leading = /^\s+([A-Z][a-z]+(?: [a-z]+)+)\s*\{/.exec(line); // JSX text at the start of a line, before a value
        if (leading) found.push(`${file}:${i + 1}: ${leading[1]}`);
      });
    }
    expect(found).toEqual([]);
  });

  it("switching the language changes <html lang> and the words, and English stays as written", () => {
    expect(tx("Ask")).toBe("Ask");
    setLocale("hi");
    expect(getLocale()).toBe("hi");
    expect(document.documentElement.lang).toBe("hi");
    expect(tx("Ask")).toBe("पूछें");
    expect(tx("Play from {time}", { time: "12:40" })).toBe("12:40 से चलाएँ"); // media times stay in Latin digits
    setLocale("ta");
    expect(tx("Settings")).toBe("அமைப்புகள்");
    setLocale("ml");
    expect(tx("Notes")).toBe("കുറിപ്പുകൾ");
    expect(tx("A sentence nobody translated")).toBe("A sentence nobody translated"); // falls back to English
  });

  it("error codes, plurals and tables follow the language", () => {
    setLocale("hi");
    expect(messageFor("E_DISK_FULL")).toBe("डिस्क भर गई है। स्टोरेज में जगह खाली करें, फिर से कोशिश करें।");
    expect(plural(3, "Deleted 1 lecture", "Deleted {count} lectures")).toBe("3 लेक्चर हटाए गए");
    const table = translated({ ready: N("Ready to study") });
    expect(table.ready).toBe("पढ़ने के लिए तैयार");
    setLocale("en");
    expect(table.ready).toBe("Ready to study");
    expect(plural(1, "Deleted 1 lecture", "Deleted {count} lectures")).toBe("Deleted 1 lecture");
  });
});
