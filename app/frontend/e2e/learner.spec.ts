import path from "node:path";
import { expect, test, type Page } from "@playwright/test";

// The Phase D learner features (AUDIT_AND_UI_BLUEPRINT F1 to F4) and the Phase C/D structure checks, against the seeded
// backend. The seeded lecture is about 80 s long with three chapters (Introduction, A worked example at 25 s, Summary)
// and three slides. Each test has a fresh browser profile, so progress made in one test is not seen by another.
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

const time = (page: Page) => page.getByTestId("video").evaluate((v: HTMLVideoElement) => v.currentTime);

test.describe("learner features", () => {
  test("F1: the outline answers to Up, Down, Home, End, Enter, Space, Left and Right", async ({ page }) => {
    await openLecture(page, "?t=0");
    const chapters = page.getByRole("list", { name: "Chapters" });
    const heads = chapters.getByRole("button", { name: /, play from / });
    await expect(heads).toHaveCount(3);
    await heads.first().focus();
    await page.keyboard.press("ArrowDown");
    await expect(heads.nth(1)).toBeFocused();
    await page.keyboard.press("End");
    await expect(heads.nth(2)).toBeFocused();
    await page.keyboard.press("Home");
    await expect(heads.first()).toBeFocused();
    await page.keyboard.press("ArrowDown");
    await page.keyboard.press("ArrowUp");
    await expect(heads.first()).toBeFocused();

    // Space opens, Left closes, Right opens; one row open at a time
    const more = (name: string) => chapters.getByRole("button", { name: `More about ${name}` });
    await page.keyboard.press("ArrowDown");
    await page.keyboard.press("Space");
    await expect(more("A worked example")).toHaveAttribute("aria-expanded", "true");
    await page.keyboard.press("ArrowLeft");
    await expect(more("A worked example")).toHaveAttribute("aria-expanded", "false");
    await page.keyboard.press("ArrowRight");
    await expect(more("A worked example")).toHaveAttribute("aria-expanded", "true");
    await expect(more("Introduction")).toHaveAttribute("aria-expanded", "false");

    // Enter seeks to the chapter and does not toggle it
    await page.keyboard.press("End");
    await page.keyboard.press("Enter");
    await expect.poll(() => time(page)).toBeGreaterThan(50);
    await expect(more("Summary")).toHaveAttribute("aria-expanded", "false");
  });

  test("F4: Read mode shows paragraphs under chapter headings, follows playback, and is remembered", async ({ page }) => {
    await openLecture(page, "?t=0");
    await page.locator("body").click({ position: { x: 5, y: 300 } });
    await page.keyboard.press("r");
    const player = page.getByTestId("player");
    await expect(player).toHaveAttribute("data-layout", "read");
    const blocks = page.getByTestId("reading-block");
    await expect(blocks).toHaveCount(3);
    await expect(blocks.first().getByRole("heading", { level: 2 })).toHaveText("Introduction");
    await expect(page.getByRole("heading", { level: 1 })).toHaveCount(1);
    // The watch layout stays mounted for playback but is not shown (at 1440 px too, where it is a grid)
    await expect(page.getByTestId("video")).toBeHidden();
    await expect(page.getByRole("button", { name: "Full screen" })).toBeHidden();

    // Clicking a sentence seeks to it
    const sentence = page.locator("[data-segment-id]").nth(4);
    const start = Number(await sentence.getAttribute("data-start"));
    await sentence.click();
    await expect.poll(() => time(page)).toBeGreaterThanOrEqual(start - 0.5);
    await expect(sentence).toHaveAttribute("data-active", "true");

    // The active sentence follows playback
    await page.getByTestId("mini-player").getByRole("button", { name: "Play", exact: true }).click();
    await expect.poll(() => page.locator("[data-segment-id][data-active]").getAttribute("data-segment-id"), { timeout: 15_000 })
      .not.toBe(await sentence.getAttribute("data-segment-id"));
    await page.getByTestId("mini-player").getByRole("button", { name: "Pause", exact: true }).click();

    // Selecting text offers the transcript's actions
    const target = page.locator("[data-segment-id]").nth(1);
    await target.evaluate((el) => {
      const range = document.createRange();
      range.selectNodeContents(el);
      const selection = window.getSelection()!;
      selection.removeAllRanges();
      selection.addRange(range);
    });
    await target.dispatchEvent("mouseup");
    const popover = page.getByTestId("selection-popover");
    await expect(popover).toBeVisible();
    await expect(popover.getByRole("button", { name: "Translate this" })).toBeVisible();
    await popover.getByRole("button", { name: "Explain this" }).click();
    await expect(page.getByRole("dialog", { name: "Ask this lecture" }).getByTestId("turn").last()).toContainText("Explain this part of the lecture");
    await page.keyboard.press("Escape");

    // The choice survives a reload; R goes back to Watch
    await page.reload();
    await expect(player).toHaveAttribute("data-layout", "read");
    await page.locator("body").click({ position: { x: 5, y: 300 } });
    await page.keyboard.press("r");
    await expect(player).toHaveAttribute("data-layout", "watch");
  });

  test("tab order: from the seek bar to the first tab in at most 12 stops, with 60 slides", async ({ page }) => {
    // The seeded lecture has three slides; the blueprint's check is for 60. Serve 60, made from the three real ones.
    await page.route(/\/api\/v1\/videos\/[^/]+\/frames$/, async (route) => {
      const response = await route.fetch();
      const body = await response.json() as { frames: { frame_id: string; span_start: number; span_end: number }[] };
      const real = body.frames;
      const step = 75 / 60;
      body.frames = Array.from({ length: 60 }, (_, i) => ({ ...real[i % real.length], frame_id: `${real[i % real.length].frame_id}-${i}`, span_start: i * step, span_end: (i + 1) * step }));
      await route.fulfill({ response, json: body });
    });
    await openLecture(page, "?t=0");
    await expect(page.getByTestId("slide-strip").getByRole("option")).toHaveCount(60);
    await page.getByRole("slider", { name: "Seek" }).focus();
    let stops = 0;
    for (; stops < 40; stops += 1) {
      await page.keyboard.press("Tab");
      if (await page.evaluate(() => document.activeElement?.getAttribute("role") === "tab" && document.activeElement.closest('[aria-label="Lecture panels"]') !== null)) break;
    }
    console.log(`seek bar to first tab: ${stops + 1} stops`);
    expect(stops + 1).toBeLessThanOrEqual(12);
  });

  test("every screen has one h1, one main and headings in order", async ({ page }) => {
    await openLecture(page);
    for (const url of ["/", lectureUrl, "/jobs", "/bundles", "/storage", "/settings", "/setup", "/no-such-page"]) {
      await page.goto(url);
      await expect(page.getByRole("heading", { level: 1 }), url).toHaveCount(1);
      await expect(page.locator("main"), url).toHaveCount(1);
      // Set up shows only the wordmark in the top bar (6.8)
      await expect(page.getByRole("navigation", { name: "Main" }), url).toHaveCount(url === "/setup" ? 0 : 1);
      // Headings in order: none skips a level on the way down (a rotor lists them as an outline)
      const levels = await page.evaluate(() => [...document.querySelectorAll("h1, h2, h3, h4, h5, h6")]
        .filter((h) => (h as HTMLElement).offsetParent !== null || getComputedStyle(h).position === "fixed")
        .map((h) => Number(h.tagName[1])));
      const skips = levels.flatMap((l, i) => (i > 0 && l > levels[i - 1] + 1 ? [`h${levels[i - 1]} → h${l}`] : []));
      expect(skips, `${url}: ${levels.join(" ")}`).toEqual([]);
    }
  });

  test("F2: watching 90% of a chapter marks it done, a seek does not, the mark survives a reload, deleting the lecture forgets it", async ({ page }) => {
    await openLecture(page, "?t=0");
    const count = page.getByTestId("outline-progress");
    await expect(count).toHaveText("0 of 3 chapters");

    // A seek past the second chapter marks nothing
    await page.getByRole("slider", { name: "Seek" }).focus();
    await page.keyboard.press("End");
    await expect.poll(() => time(page)).toBeGreaterThan(70);
    await page.waitForTimeout(500);
    await expect(count).toHaveText("0 of 3 chapters");

    // Watching the first chapter (0 to 25 s) at double speed marks it done
    await page.keyboard.press("Home");
    await page.getByLabel("Playback speed").selectOption("2");
    await page.getByRole("button", { name: "Play", exact: true }).click();
    await expect(count).toHaveText("1 of 3 chapters", { timeout: 30_000 });
    await page.getByRole("button", { name: "Pause", exact: true }).click();
    await page.getByLabel("Playback speed").selectOption("1");

    await page.reload();
    await expect(page.getByTestId("outline-progress")).toHaveText("1 of 3 chapters");
    const videoId = lectureUrl.split("/").pop()!;
    expect(await page.evaluate((id) => localStorage.getItem(`wele.progress.${id}`), videoId)).not.toBeNull();

    // Deleting the lecture removes the progress key
    await page.goto("/");
    const card = page.locator(`[data-testid="video-card"][data-video-id="${videoId}"]`);
    await card.getByRole("button", { name: /^More about/ }).click();
    await card.getByRole("button", { name: "Delete" }).click();
    await page.getByRole("dialog").getByRole("button", { name: "Delete" }).click();
    await expect(card).toHaveCount(0);
    expect(await page.evaluate((id) => localStorage.getItem(`wele.progress.${id}`), videoId)).toBeNull();
    lectureUrl = "";
  });
});
