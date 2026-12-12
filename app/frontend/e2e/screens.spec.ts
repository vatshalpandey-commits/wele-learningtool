import fs from "node:fs";
import path from "node:path";
import { expect, test, type Page } from "@playwright/test";

// Screenshots of every screen at two sizes and in both themes (STUDENT_EXPERIENCE_PLAN P-0 and section 4).
// It runs only when WELE_SCREENSHOTS_DIR names the folder to write to, for example docs/audit/ui-baseline:
//   WELE_SCREENSHOTS_DIR=../../docs/audit/ui-baseline npx playwright test e2e/screens.spec.ts
const OUT = process.env.WELE_SCREENSHOTS_DIR;
const LECTURE = path.resolve("e2e/.media/lecture.mp4");

const SIZES = [
  { name: "wide", width: 1440, height: 900 },
  { name: "phone", width: 390, height: 844 },
] as const;
const THEMES = ["light", "dark"] as const;

test.skip(!OUT, "set WELE_SCREENSHOTS_DIR to take the screenshots");

async function ensureReadyLecture(page: Page): Promise<string> {
  await page.goto("/");
  const card = page.getByTestId("video-card");
  if ((await card.count()) === 0) {
    await page.getByRole("button", { name: "Add lectures" }).first().click();
    await page.getByTestId("file-input").setInputFiles(LECTURE);
    await expect(page.getByTestId("upload-row")).toHaveAttribute("data-state", /done|finishing/, { timeout: 60_000 });
    await page.keyboard.press("Escape");
  }
  await expect(card.first()).toHaveAttribute("data-status", "ready", { timeout: 120_000 });
  await card.first().getByRole("link").first().click();
  await expect(page).toHaveURL(/\/videos\/[0-9a-f-]{36}$/);
  return new URL(page.url()).pathname;
}

test("screenshots of every screen", async ({ page }) => {
  test.setTimeout(600_000);
  const lecture = await ensureReadyLecture(page);
  const screens: { name: string; path: string; layout?: "read" }[] = [
    { name: "home", path: "/" },
    { name: "lecture", path: lecture },
    { name: "lecture-read", path: lecture, layout: "read" }, // F4: the lecture in Read mode
    { name: "setup", path: "/setup" },
    { name: "activity", path: "/jobs" },
    { name: "share", path: "/bundles" },
    { name: "storage", path: "/storage" },
    { name: "settings", path: "/settings" },
    { name: "not-found", path: "/no-such-page" },
  ];
  fs.mkdirSync(OUT!, { recursive: true });
  const overflow: string[] = [];
  for (const theme of THEMES) {
    await page.evaluate((t) => localStorage.setItem("wele.theme", JSON.stringify(t)), theme);
    for (const size of SIZES) {
      await page.setViewportSize({ width: size.width, height: size.height });
      for (const screen of screens) {
        await page.evaluate((layout) => localStorage.setItem("wele.layout", JSON.stringify(layout)), screen.layout ?? "watch");
        await page.goto(screen.path);
        await page.waitForLoadState("networkidle");
        await page.waitForTimeout(400);
        const scroll = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
        if (scroll > 0) overflow.push(`${screen.name} ${size.name} ${theme}: ${scroll}px`);
        await page.screenshot({ path: path.join(OUT!, `${screen.name}-${size.name}-${theme}.png`), fullPage: true });
      }
    }
  }
  fs.writeFileSync(path.join(OUT!, "horizontal-overflow.txt"), overflow.join("\n") + "\n");
});
