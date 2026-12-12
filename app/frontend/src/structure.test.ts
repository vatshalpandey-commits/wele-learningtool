/**
 * The folder rules of AUDIT_AND_UI_BLUEPRINT 2.2 (ADR-0021):
 * - a feature reaches another feature only through its entry point (`@/features/y`, the folder's index.ts);
 * - nothing outside `app/` and `shell/` imports from `shell/`;
 * - `design/` imports nothing from `features/`, `shell/` or `api/`.
 * Every `import … from`, `export … from`, `import("…")` and `vi.mock("…")` is read, in every .ts and .tsx file.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const SRC = path.dirname(fileURLToPath(import.meta.url));
const SPEC = /(?:\bfrom\s+|\bimport\s*\(\s*|\bvi\.mock\(\s*|^\s*import\s+)["']([^"']+)["']/gm;

function files(dir: string): string[] {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) return entry.name === "_generated" ? [] : files(full);
    return /\.(ts|tsx)$/.test(entry.name) ? [full] : [];
  });
}

const rel = (full: string) => path.relative(SRC, full).split(path.sep).join("/");

/** The `src/`-relative target of an import, or null for a package. */
function target(from: string, spec: string): string | null {
  if (spec.startsWith("@/")) return spec.slice(2).replace(/\/$/, "");
  if (spec.startsWith(".")) return rel(path.resolve(path.dirname(path.join(SRC, from)), spec));
  return null;
}

export function edges(): { from: string; to: string }[] {
  const out: { from: string; to: string }[] = [];
  for (const full of files(SRC)) {
    const from = rel(full);
    const text = fs.readFileSync(full, "utf8");
    for (const m of text.matchAll(SPEC)) {
      const to = target(from, m[1]);
      if (to) out.push({ from, to });
    }
  }
  return out;
}

const top = (p: string) => p.split("/")[0];
const feature = (p: string) => (p.startsWith("features/") ? p.split("/")[1] : null);

export function problems(list: { from: string; to: string }[]): string[] {
  const found: string[] = [];
  for (const { from, to } of list) {
    const a = feature(from);
    const b = feature(to);
    if (a && b && a !== b && to !== `features/${b}` && to !== `features/${b}/index`) {
      found.push(`${from} reaches into ${to}: import "@/features/${b}" instead`);
    }
    if (top(to) === "shell" && top(from) !== "shell" && top(from) !== "app") found.push(`${from} imports ${to}: only app/ may import shell/`);
    if (top(from) === "design" && ["features", "shell", "api"].includes(top(to))) found.push(`${from} imports ${to}: design/ stands alone`);
  }
  return found;
}

describe("folder structure (AUDIT_AND_UI_BLUEPRINT 2.2)", () => {
  const list = edges();

  it("reads the imports", () => {
    expect(list).toContainEqual({ from: "app/App.tsx", to: "shell/AppShell" });
    expect(list.length).toBeGreaterThan(200);
  });

  it("breaks each rule when it should", () => {
    expect(problems([{ from: "features/library/LibraryPage.tsx", to: "features/ask/QuestionPanel" }])).toHaveLength(1);
    expect(problems([{ from: "features/library/LibraryPage.tsx", to: "features/ask" }])).toEqual([]);
    expect(problems([{ from: "features/library/LectureRow.tsx", to: "features/library/titles" }])).toEqual([]);
    expect(problems([{ from: "features/lecture/LecturePage.tsx", to: "shell/ShellContext" }])).toHaveLength(1);
    expect(problems([{ from: "app/App.tsx", to: "shell/AppShell" }])).toEqual([]);
    expect(problems([{ from: "design/Button.tsx", to: "api/client" }])).toHaveLength(1);
  });

  it("keeps the rules", () => {
    expect(problems(list)).toEqual([]);
  });

  it("has no file left in the old folders", () => {
    for (const old of ["components", "screens", "player", "uploads"]) expect(fs.existsSync(path.join(SRC, old)), old).toBe(false);
  });
});
