// Computes the WCAG contrast ratio of the colour tokens in src/design/tokens.css, for `:root` (light) and `.dark`
// (ADR-0021, AUDIT_AND_UI_BLUEPRINT 5.1.1). Run: node scripts/contrast.mjs
// Prints a Markdown table and exits with 1 when a pair is below its minimum. The accent green is printed but never fails
// the run: it is used only for display headings, dots and fills (decision D1).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const css = fs.readFileSync(path.join(here, "..", "src", "design", "tokens.css"), "utf8");

function block(selector) {
  const start = css.search(new RegExp(`^${selector.replace(".", "\\.")} \\{`, "m"));
  if (start < 0) throw new Error(`no ${selector} block in tokens.css`);
  const body = css.slice(start, css.indexOf("}", start));
  const out = {};
  for (const m of body.matchAll(/--([\w-]+):\s*#([0-9a-fA-F]{6})\b/g)) out[m[1]] = m[2];
  return out;
}

const channel = (v) => { const c = v / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
function luminance(hex) {
  const [r, g, b] = [0, 2, 4].map((i) => channel(parseInt(hex.slice(i, i + 2), 16)));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
const ratio = (a, b) => { const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };

// [foreground, background, minimum]; a minimum of null is reported only.
const PAIRS = [
  ["ink", "canvas", 7], ["ink", "surface", 7], ["body", "canvas", 7], ["body", "surface", 7],
  ["label", "canvas", 4.5], ["accent-text", "canvas", 4.5], ["accent-text", "surface", 4.5],
  ["danger", "canvas", 4.5], ["warning", "canvas", 4.5], ["on-cta", "cta", 4.5],
  ["control", "canvas", 3],
  ["accent", "canvas", null],
];

let failed = 0;
const rows = [];
for (const [theme, selector] of [["light", ":root"], ["dark", ".dark"]]) {
  const t = block(selector);
  for (const [fg, bg, min] of PAIRS) {
    if (!t[fg] || !t[bg]) throw new Error(`${theme}: token --${!t[fg] ? fg : bg} has no hex value`);
    const r = ratio(t[fg], t[bg]);
    const ok = min == null || r >= min;
    if (!ok) failed += 1;
    rows.push(`| ${theme} | \`${fg}\` on \`${bg}\` | ${r.toFixed(2)}:1 | ${min == null ? "reported (D1)" : `${min}:1`} | ${min == null ? "info" : ok ? "pass" : "FAIL"} |`);
  }
}
console.log("| Theme | Pair | Ratio | Minimum | Result |\n|---|---|---|---|---|\n" + rows.join("\n"));
process.exit(failed ? 1 : 0);
