import fs from "node:fs";
import path from "node:path";
import { expect, test, type Page } from "@playwright/test";

// STUDENT_EXPERIENCE_PLAN section 4, items 3 and 4: a new student on an empty library, timed, keyboard only after the file
// is picked (the OS file dialog is the one thing a browser test cannot type into). Run it alone, on a fresh server:
//   WELE_WALKTHROUGH=1 npx playwright test e2e/walkthrough.spec.ts
// WELE_WALKTHROUGH_OUT names a file to append the step times to.
const LECTURE = path.resolve("e2e/.media/lecture.mp4");
test.skip(!process.env.WELE_WALKTHROUGH, "set WELE_WALKTHROUGH=1 and run this file alone, on an empty library");

/** Presses Tab until the focused element matches, as a keyboard user would (at most 120 presses). */
async function tabTo(page: Page, matches: (el: Element) => boolean, describe: string, key = "Tab"): Promise<number> {
  if (await page.evaluate(`(${matches.toString()})(document.activeElement)`)) return 0; // already there
  for (let presses = 1; presses <= 120; presses += 1) {
    await page.keyboard.press(key);
    if (await page.evaluate(`(${matches.toString()})(document.activeElement)`)) return presses;
  }
  throw new Error(`Tab never reached ${describe}`);
}

test("a new student: add a lecture, wait, ask, open a citation, write a note, take a quiz", async ({ page }) => {
  test.setTimeout(300_000);
  const steps: [string, number, number][] = [];
  let mark = Date.now();
  const step = (name: string, presses = 0) => { const now = Date.now(); steps.push([name, now - mark, presses]); mark = now; };

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Your first lecture is three steps away" })).toBeVisible();
  let presses = await tabTo(page, (el) => el.textContent?.trim() === "Add lectures", "Add lectures");
  await page.keyboard.press("Enter");
  await page.getByTestId("file-input").setInputFiles(LECTURE); // the file dialog
  await expect(page.getByTestId("upload-row")).toHaveAttribute("data-state", /done|finishing/, { timeout: 60_000 });
  await page.keyboard.press("Escape");
  step("Add a lecture", presses + 1);

  const card = page.getByTestId("video-card");
  await expect(card).toHaveAttribute("data-status", "ready", { timeout: 120_000 });
  step("Wait until it is ready to study");

  // The skip link first, then on to the card.
  await page.keyboard.press("Tab");
  await page.keyboard.press("Enter");
  presses = 2 + await tabTo(page, (el) => el.tagName === "A" && !!el.closest("[data-testid=video-card]"), "the lecture title");
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/videos\//);
  await expect.poll(() => page.getByTestId("video").evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThanOrEqual(1);
  step("Open the lecture", presses + 1);

  await page.keyboard.press("/");
  await expect(page.getByLabel("Your question")).toBeFocused();
  await page.keyboard.type("What is explained at 0:40?");
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("answer-final")).toBeVisible({ timeout: 60_000 });
  step("Ask a question", 1);

  // The answer sits just above the question box: back up to it with Shift+Tab.
  presses = await tabTo(page, (el) => el.hasAttribute("data-citation"), "a citation chip", "Shift+Tab");
  const start = Number(await page.evaluate(() => document.activeElement?.getAttribute("data-start")));
  await page.keyboard.press("Enter");
  await expect.poll(() => page.getByTestId("video").evaluate((v: HTMLVideoElement) => v.currentTime)).toBeGreaterThanOrEqual(start - 1);
  step("Open a citation", presses + 1);

  await page.locator("body").focus();
  await page.keyboard.press("n");
  await expect(page.locator("#note")).toBeFocused();
  await page.keyboard.type("The learning rate sets the step size");
  await page.keyboard.press("Control+Enter");
  await expect(page.getByTestId("note")).toHaveCount(1);
  step("Write a note", 2);

  presses = await tabTo(page, (el) => el.textContent?.trim() === "Quiz me on this", "Quiz me on this");
  await page.keyboard.press("Enter");
  await expect(page.getByTestId("quiz-card")).toBeVisible({ timeout: 60_000 });
  let quizPresses = presses + 1;
  for (let i = 0; i < 20 && (await page.getByTestId("quiz-card").count()) > 0; i += 1) {
    quizPresses += await tabTo(page, (el) => el.textContent?.trim() === "Show the answer", "Show the answer");
    await page.keyboard.press("Enter");
    quizPresses += await tabTo(page, (el) => el.textContent?.trim() === "Got it", "Got it");
    await page.keyboard.press("Enter");
    quizPresses += 2; // the two Enters
  }
  await expect(page.getByText(/^You knew \d+ of \d+$/)).toBeVisible();
  step("Take a quiz", quizPresses);

  const table = steps.map(([name, ms, keys]) => `| ${name} | ${(ms / 1000).toFixed(1)} s | ${keys || "—"} |`).join("\n");
  console.log(`| Step | Time | Key presses |\n|---|---|---|\n${table}`);
  if (process.env.WELE_WALKTHROUGH_OUT) fs.appendFileSync(process.env.WELE_WALKTHROUGH_OUT, `${table}\n`);
});
