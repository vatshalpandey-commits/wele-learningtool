/**
 * The visual rules of ADR-0021 (AUDIT_AND_UI_BLUEPRINT 5.1.3 rule 4 and 5): no gradient, no shadow, no backdrop filter,
 * no blur, and no colour literal outside `src/design/tokens.css`.
 *
 * "gradient" and "blur(" are matched in their CSS forms (`linear-gradient(`, `bg-linear-to-r`, `blur(4px)`, `blur-sm`),
 * so the DOM method `input.blur()` and a lecture about gradient descent do not trip it.
 *
 * SKIP lists folders not rebuilt yet. It is empty since Phase C step 6: every file follows the rules.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const SRC = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SELF = "design/noSlop.test.ts";
const TOKENS = "design/tokens.css";

/** Paths relative to `src/`, with forward slashes. A folder ends with "/". */
export const SKIP: string[] = [];

const RULES: [string, RegExp][] = [
  ["shadow", /shadow-|box-shadow/],
  ["backdrop filter", /backdrop-/],
  ["gradient", /(?:linear|radial|conic)-gradient\(|\bbg-gradient-|\bbg-(?:linear|radial|conic)-|\b(?:from|via|to)-\[/],
  ["blur", /(?<![.\w])blur\(|\bblur-(?:none|xs|sm|md|lg|xl|2xl|3xl|\[)/],
];
const COLOUR: [string, RegExp] = ["colour literal", /#[0-9a-fA-F]{6}(?:[0-9a-fA-F]{2})?\b|\brgba?\(|\boklch\(/];

function files(dir: string): string[] {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) return entry.name === "_generated" ? [] : files(full);
    return /\.(ts|tsx|css)$/.test(entry.name) ? [full] : [];
  });
}

const rel = (full: string) => path.relative(SRC, full).split(path.sep).join("/");
const skipped = (file: string) => SKIP.some((s) => (s.endsWith("/") ? file.startsWith(s) : file === s));

describe("no slop (ADR-0021)", () => {
  const all = files(SRC).map(rel).filter((f) => f !== SELF);

  it("finds the source", () => {
    expect(all).toContain(TOKENS);
    expect(all.length).toBeGreaterThan(20);
  });

  it("has no shadow, backdrop filter, gradient, blur or colour literal outside the tokens", () => {
    const found: string[] = [];
    for (const file of all.filter((f) => !skipped(f))) {
      const lines = fs.readFileSync(path.join(SRC, file), "utf8").split("\n");
      const rules = file === TOKENS ? RULES : [...RULES, COLOUR];
      lines.forEach((line, i) => {
        for (const [name, re] of rules) if (re.test(line)) found.push(`${file}:${i + 1} ${name}: ${line.trim().slice(0, 120)}`);
      });
    }
    expect(found).toEqual([]);
  });

  it("only skips folders that still exist", () => {
    for (const s of SKIP) expect(fs.existsSync(path.join(SRC, s)), `${s} is gone: remove it from SKIP`).toBe(true);
  });
});
