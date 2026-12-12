import path from "node:path";
import { expect, test, type Page } from "@playwright/test";
import { deleteAllNotes } from "./notes";

// The student experience features of ADR-0018, ADR-0019 and ADR-0020, against the seeded backend. Runs after the control
// flows (which delete their lecture), so it uploads its own when the library is empty.
const LECTURE = path.resolve("e2e/.media/lecture.mp4");
let lectureUrl = "";

async function openLecture(page: Page, query = ""): Promise<void> {
  if (!lectureUrl) {
    await page.goto("/");
    await expect(page.getByRole("heading", { name: /Your lectures|Your first lecture/ })).toBeVisible();
    const card = page.getByTestId("video-card");
    if ((await card.count()) === 0) {
      await page.getByRole("button", { name: "Add lectures" }).first().click();
      await page.getByTestId("file-input").setInputFiles(LECTURE);
      await expect(page.getByTestId("upload-row").last()).toHaveAttribute("data-state", /done|finishing/, { timeout: 60_000 });
      await page.keyboard.press("Escape");
    }
    await expect(card.first()).toHaveAttribute("data-status", "ready", { timeout: 120_000 });
    lectureUrl = `/videos/${await card.first().getAttribute("data-video-id")}`;
  }
  await page.goto(lectureUrl + query);
  await expect.poll(() => page.getByTestId("video").evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThanOrEqual(1);
}

async function ask(page: Page, question: string) {
  const before = await page.getByTestId("turn").count();
  await page.getByLabel("Your question").fill(question);
  await page.getByLabel("Your question").press("Enter");
  await expect(page.getByTestId("turn")).toHaveCount(before + 1);
  return page.getByTestId("turn").nth(before);
}

test.describe("student experience", () => {
  test("an answer offers its evidence, follow-ups, Add to my notes and Quiz me on this; quiz cards come back for review", async ({ page }) => {
    await openLecture(page, "?t=0");
    const turn = await ask(page, "What is gradient descent?");
    await expect(turn).toHaveAttribute("data-status", "completed", { timeout: 60_000 });
    const evidence = turn.getByRole("button", { name: /^Based on \d+ moments?$/ });
    await evidence.click();
    await expect(evidence).toHaveAttribute("aria-expanded", "true");

    // Add to my notes: a note with the answer quoted, and a marker on the seek bar
    await turn.getByRole("button", { name: "Add to my notes" }).click();
    await expect(page.getByRole("tab", { name: /Notes/ })).toContainText("1");
    await expect(page.getByTestId("note-marker")).toHaveCount(1);

    // A follow-up is a new question
    await turn.getByRole("button", { name: "Explain more simply" }).click();
    const follow = page.getByTestId("turn").last();
    await expect(follow).toContainText("Explain this more simply");
    await expect(follow).toHaveAttribute("data-status", "completed", { timeout: 60_000 });

    // Quiz me on this: cards that cite the lecture
    await turn.getByRole("button", { name: "Quiz me on this" }).click();
    const sheet = page.getByTestId("quiz-sheet");
    await expect(sheet.getByTestId("quiz-card")).toBeVisible({ timeout: 60_000 });
    await expect(sheet).toContainText("Card 1 of");
    await sheet.getByRole("button", { name: "Show the answer" }).click();
    await expect(sheet.getByTestId("quiz-answer")).toBeVisible();
    await sheet.getByRole("button", { name: "Not yet" }).click();
    await expect(sheet).toContainText("Card 2 of");
    await page.keyboard.press("Escape");

    // The cards not reviewed yet are due now: the home screen lists them for review
    await page.goto("/");
    const review = page.getByTestId("review-list");
    await expect(review).toBeVisible();
    await review.getByRole("button", { name: "Start review" }).click();
    await expect(page.getByTestId("quiz-card")).toBeVisible();
    await page.getByRole("button", { name: /Play the moment/ }).click();
    await expect(page).toHaveURL(/\/videos\/[0-9a-f-]{36}\?t=\d+/);
  });

  test("Stop ends a streaming answer and keeps what was already written", async ({ page }) => {
    await openLecture(page, "?t=0");
    const turn = await ask(page, "Take your time: what is the learning rate?");
    await expect(turn.getByTestId("answer-draft")).toBeVisible({ timeout: 30_000 });
    await turn.getByTestId("stop-answer").click();
    await expect(turn).toHaveAttribute("data-status", "failed", { timeout: 15_000 });
    await expect(turn).toContainText("You stopped this answer.");
    await expect(turn.getByTestId("answer-draft")).toBeVisible();
    await expect(turn.getByRole("button", { name: "Ask again" })).toBeVisible();
  });

  test("selecting transcript text offers Explain, Translate and Add to notes", async ({ page }) => {
    await deleteAllNotes(page.request);
    await openLecture(page, "?t=0");
    await page.getByRole("tab", { name: "Transcript" }).click(); // Outline is the tab selected by default (F1)
    const row = page.getByTestId("segment").nth(1).locator("p");
    await row.evaluate((el) => {
      const range = document.createRange();
      range.selectNodeContents(el);
      const selection = window.getSelection()!;
      selection.removeAllRanges();
      selection.addRange(range);
    });
    await row.dispatchEvent("mouseup");
    const popover = page.getByTestId("selection-popover");
    await expect(popover).toBeVisible();
    await popover.getByRole("button", { name: "Add to notes" }).click();
    await page.getByRole("tab", { name: /Notes/ }).click();
    await expect(page.getByTestId("note").locator("blockquote")).toHaveCount(1);
    await expect(page.getByTestId("note").locator("blockquote")).toContainText("gradient descent");

    await page.getByRole("tab", { name: "Transcript" }).click();
    await row.evaluate((el) => { const r = document.createRange(); r.selectNodeContents(el); const s = window.getSelection()!; s.removeAllRanges(); s.addRange(r); });
    await row.dispatchEvent("mouseup");
    await page.getByTestId("selection-popover").getByRole("button", { name: "Translate this" }).click();
    const panel = page.getByTestId("translate-panel");
    await expect(panel).toBeVisible();
    await expect(panel.locator("p").first()).not.toBeEmpty({ timeout: 60_000 });

    await row.evaluate((el) => { const r = document.createRange(); r.selectNodeContents(el); const s = window.getSelection()!; s.removeAllRanges(); s.addRange(r); });
    await row.dispatchEvent("mouseup");
    await page.getByTestId("selection-popover").getByRole("button", { name: "Explain this" }).click();
    await expect(page.getByTestId("turn").last()).toContainText("Explain this part of the lecture");
  });

  test("Watch · Read is remembered, focus mode hides the rest, slides only shows every slide", async ({ page }) => {
    await openLecture(page, "?t=0");
    await page.getByRole("tab", { name: "Read" }).click();
    await expect(page.getByTestId("player")).toHaveAttribute("data-layout", "read");
    await expect(page.getByTestId("reading-block").first()).toBeVisible();
    await page.reload();
    await expect(page.getByTestId("player")).toHaveAttribute("data-layout", "read");
    // The mini player plays the same video, hidden
    await page.getByTestId("mini-player").getByRole("button", { name: "Play", exact: true }).click();
    await expect.poll(() => page.getByTestId("video").evaluate((v: HTMLVideoElement) => v.paused)).toBe(false);
    await page.getByTestId("mini-player").getByRole("button", { name: "Pause", exact: true }).click();
    await page.getByTestId("mini-player").getByRole("button", { name: "Ask" }).click();
    await expect(page.getByRole("dialog", { name: "Ask this lecture" }).getByLabel("Your question")).toBeVisible();
    await page.keyboard.press("Escape");
    await page.getByRole("tab", { name: "Watch" }).click();
    await expect(page.getByTestId("player")).toHaveAttribute("data-layout", "watch");

    await page.locator("body").click({ position: { x: 5, y: 300 } });
    await page.keyboard.press("z");
    await expect(page.getByTestId("player")).toHaveAttribute("data-focus", "true");
    await expect(page.getByRole("tab", { name: "Transcript" })).toHaveCount(0);
    await page.keyboard.press("Escape");
    await expect(page.getByTestId("player")).not.toHaveAttribute("data-focus", "true");

    await page.getByRole("tab", { name: "Slides" }).click();
    await page.getByRole("button", { name: "Slides only" }).click();
    await expect(page.getByTestId("slides-only").locator("> li")).toHaveCount(3);
  });

  test("the seek bar shows chapters as segments and previews where the pointer is", async ({ page }) => {
    await openLecture(page, "?t=30");
    const seek = page.getByRole("slider", { name: "Seek" });
    await expect(page.getByTestId("chapter-marker")).toHaveCount(3);
    await expect(page.locator('[data-testid="chapter-marker"][data-current]')).toHaveCount(1);
    const box = (await seek.boundingBox())!;
    await page.mouse.move(box.x + box.width * 0.1, box.y + box.height / 2);
    await expect(page.getByTestId("seek-preview")).toContainText("Introduction");
  });

  test("home: suggestions jump to a chapter, continue learning names the chapter, select several", async ({ page }) => {
    await openLecture(page, "?t=40");
    await page.waitForTimeout(600); // the place is saved every few seconds and on leaving
    await page.goto("/");
    await expect(page.getByTestId("continue-chapter")).toContainText("A worked example");

    const box = page.getByLabel("Ask across your lectures");
    await box.fill("worked");
    const options = page.getByTestId("ask-suggestions").getByRole("option");
    await expect(options.first()).toContainText("A worked example");
    await box.press("ArrowDown");
    await box.press("Enter");
    await expect(page).toHaveURL(/\/videos\/[0-9a-f-]{36}\?t=25/);

    await page.goto("/");
    await page.getByRole("button", { name: "Select", exact: true }).click();
    await page.getByTestId("video-card").first().getByRole("checkbox", { name: /^Select / }).click();
    await expect(page.getByTestId("selection-bar")).toContainText("1 selected");
    await page.getByTestId("selection-bar").getByRole("button", { name: /Share/ }).click();
    await expect(page).toHaveURL(/\/bundles$/);
  });

  test("dragging a file over the window shows what can be dropped", async ({ page }) => {
    await page.goto("/");
    await page.evaluate(() => {
      const data = new DataTransfer();
      data.items.add(new File(["x"], "lecture.mp4", { type: "video/mp4" }));
      window.dispatchEvent(new DragEvent("dragenter", { dataTransfer: data }));
    });
    await expect(page.getByTestId("drop-target")).toContainText(".welepack");
    await page.evaluate(() => {
      const data = new DataTransfer();
      data.items.add(new File(["x"], "lecture.mp4", { type: "video/mp4" }));
      window.dispatchEvent(new DragEvent("dragleave", { dataTransfer: data }));
    });
    await expect(page.getByTestId("drop-target")).toHaveCount(0);
  });

  test.describe("on a 390 × 844 phone", () => {
    test.use({ viewport: { width: 390, height: 844 }, hasTouch: true });

    test("no screen scrolls sideways", async ({ page }) => {
      await openLecture(page, "?t=0");
      for (const url of ["/", lectureUrl, "/jobs", "/bundles", "/storage", "/settings", "/setup", "/no-such-page"]) { // the eight routes
        await page.goto(url);
        await page.waitForLoadState("networkidle");
        expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth), url).toBeLessThanOrEqual(0);
      }
    });

    test("the lecture stacks: video, then a tab bar at the bottom with 44 px targets, and Ask works", async ({ page }) => {
      await openLecture(page, "?t=0");
      const bar = page.getByRole("tablist", { name: "Lecture panels" });
      const box = (await bar.boundingBox())!;
      expect(box.y + box.height).toBeGreaterThan(844 - 4); // at the bottom, within thumb reach
      for (const tab of await bar.getByRole("tab").all()) {
        const b = (await tab.boundingBox())!;
        expect(b.height).toBeGreaterThanOrEqual(44);
        expect(b.x, "a tab keeps clear of the left edge").toBeGreaterThanOrEqual(8);
        expect(b.x + b.width, "a tab keeps clear of the right edge").toBeLessThanOrEqual(390 - 8);
      }
      const full = (await page.getByRole("button", { name: "Full screen" }).boundingBox())!;
      expect(full.x + full.width, "the transport fits the window").toBeLessThanOrEqual(390);
      await bar.getByRole("tab", { name: "Ask" }).click();
      await expect(page.getByLabel("Your question")).toBeVisible();
    });
  });
});
