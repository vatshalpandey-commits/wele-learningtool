import path from "node:path";
import { expect, test } from "@playwright/test";

const LECTURE = path.resolve("e2e/.media/lecture.mp4");

test("upload a video, wait until it is Ready, ask a question, click a citation: the player lands within 1 s", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("Drop lecture videos here or paste a YouTube link")).toBeVisible();

  // 1. upload
  await page.getByRole("button", { name: "Add lectures" }).first().click();
  await page.getByTestId("file-input").setInputFiles(LECTURE);
  await expect(page.getByTestId("upload-row")).toHaveAttribute("data-state", /done|finishing/, { timeout: 60_000 });
  await page.keyboard.press("Escape");

  // 2. wait until it is Ready (the card updates over SSE, with no reload)
  const card = page.getByTestId("video-card");
  await expect(card).toHaveCount(1);
  await expect(card).toHaveAttribute("data-status", "ready", { timeout: 120_000 });
  await card.getByRole("link").first().click(); // the title opens the lecture
  await expect(page).toHaveURL(/\/videos\/[0-9a-f-]{36}$/);

  // 3. ask
  const video = page.getByTestId("video");
  await expect(video).toBeVisible();
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThanOrEqual(1);
  await page.getByLabel("Your question").fill("What is explained at 0:40?");
  await page.getByLabel("Your question").press("Enter");
  const answer = page.getByTestId("answer-final");
  await expect(answer).toBeVisible({ timeout: 60_000 });

  // 4. click a citation
  const chip = answer.locator("button[data-citation]").first();
  const start = Number(await chip.getAttribute("data-start"));
  expect(start).toBeGreaterThan(20);
  await chip.click();

  // 5. the player is within 1 s of the citation
  await expect
    .poll(() => video.evaluate((v: HTMLVideoElement) => v.currentTime), { message: "player time after the click", timeout: 5000 })
    .toBeGreaterThanOrEqual(start - 1);
  const time = await video.evaluate((v: HTMLVideoElement) => v.currentTime);
  expect(Math.abs(time - start)).toBeLessThanOrEqual(1);
});

test("the library shows the video, the transcript follows playback, and a segment click seeks", async ({ page }) => {
  await page.goto("/");
  const card = page.getByTestId("video-card").first();
  await expect(card).toHaveAttribute("data-status", "ready");
  await card.getByRole("link").first().click(); // the title opens the lecture
  const video = page.getByTestId("video");
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThanOrEqual(1);
  await page.getByRole("tab", { name: "Transcript" }).click(); // Outline is the tab selected by default (F1)
  const rows = page.getByTestId("segment");
  await expect(rows.first()).toBeVisible();
  await rows.nth(6).getByRole("button").first().click(); // the seventh segment starts at 30 s
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeGreaterThan(29);
  expect(await video.evaluate((v: HTMLVideoElement) => v.currentTime)).toBeLessThan(32);
  await expect(page.getByTestId("seekbar").locator("[data-frame]")).toHaveCount(3); // three kept frames: the bands (decoration since H5)
});
