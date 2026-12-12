import fs from "node:fs";
import path from "node:path";
import { expect, test, type Page } from "@playwright/test";
import { deleteAllNotes } from "./notes";

// Every control on every screen, clicked against the seeded backend (STUDENT_EXPERIENCE_PLAN P-1). One test per row group
// of the control table in docs/audit/CONTROL_TABLE.md. They run after flow.spec.ts, which uploads the lecture; when run
// alone, the first test uploads it.
const LECTURE = path.resolve("e2e/.media/lecture.mp4");

let lectureUrl = "";

async function openLecture(page: Page): Promise<void> {
  if (lectureUrl) {
    await page.goto(lectureUrl);
  } else {
    await page.goto("/");
    const card = page.getByTestId("video-card");
    await expect(page.getByRole("heading", { name: /Your lectures|Your first lecture/ })).toBeVisible();
    if ((await card.count()) === 0) {
      await page.getByRole("button", { name: "Add lectures" }).first().click();
      await page.getByTestId("file-input").setInputFiles(LECTURE);
      await expect(page.getByTestId("upload-row")).toHaveAttribute("data-state", /done|finishing/, { timeout: 60_000 });
      await page.keyboard.press("Escape");
    }
    await expect(card.first()).toHaveAttribute("data-status", "ready", { timeout: 120_000 });
    await card.first().getByRole("link").first().click(); // the title opens the lecture
    await expect(page).toHaveURL(/\/videos\/[0-9a-f-]{36}$/);
    lectureUrl = new URL(page.url()).pathname;
  }
  const video = page.getByTestId("video");
  await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState)).toBeGreaterThanOrEqual(1);
}

const time = (page: Page) => page.getByTestId("video").evaluate((v: HTMLVideoElement) => v.currentTime);
const paused = (page: Page) => page.getByTestId("video").evaluate((v: HTMLVideoElement) => v.paused);

test.describe("controls", () => {
  test("upload: a rejected file type and a duplicate are explained", async ({ page }, info) => {
    await openLecture(page);
    await page.goto("/");
    await page.getByRole("button", { name: "Add lectures" }).first().click();
    const text = info.outputPath("notes.txt");
    fs.writeFileSync(text, "not a video");
    await page.getByTestId("file-input").setInputFiles([text]);
    await expect(page.getByTestId("upload-row").filter({ hasText: "notes.txt" })).toHaveAttribute("data-state", "rejected");
    await page.getByTestId("file-input").setInputFiles(LECTURE);
    await expect(page.getByTestId("upload-row").filter({ hasText: "lecture.mp4" }).last()).toHaveAttribute("data-state", "duplicate", { timeout: 60_000 });
  });

  test("YouTube link: a playlist and a non-YouTube link are refused with a reason", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("button", { name: "Add lectures" }).first().click();
    await page.getByLabel("YouTube link").fill("https://example.com/video");
    await page.getByRole("button", { name: "Add", exact: true }).click();
    await expect(page.getByText("That is not a YouTube link.")).toBeVisible();
    await page.getByLabel("YouTube link").fill("https://www.youtube.com/playlist?list=PL0123456789");
    await page.getByRole("button", { name: "Add", exact: true }).click();
    await expect(page.getByText(/playlist/i).first()).toBeVisible();
  });

  test("lecture row: rename from the open row", async ({ page }) => {
    await openLecture(page);
    await page.goto("/");
    const card = page.getByTestId("video-card").first();
    await card.getByRole("button", { name: /^More about/ }).click();
    await card.getByRole("button", { name: "Rename" }).click();
    const dialog = page.getByRole("dialog");
    await dialog.getByLabel("Title").fill("Gradient descent");
    await dialog.getByRole("button", { name: "Rename" }).click();
    await expect(card.getByRole("link", { name: "Gradient descent" })).toBeVisible();
  });

  test("player: play, pause, seek by click and keys, speed, mute, full screen button", async ({ page }) => {
    await openLecture(page);
    await page.getByRole("button", { name: "Play", exact: true }).click();
    await expect.poll(() => paused(page)).toBe(false);
    await page.getByRole("button", { name: "Pause", exact: true }).click();
    await expect.poll(() => paused(page)).toBe(true);

    const seek = page.getByRole("slider", { name: "Seek" });
    const box = (await seek.boundingBox())!;
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
    await expect.poll(() => time(page)).toBeGreaterThan(30);
    await seek.focus();
    await page.keyboard.press("Home");
    await expect.poll(() => time(page)).toBeLessThan(1);
    await page.keyboard.press("ArrowRight");
    await expect.poll(() => time(page)).toBeGreaterThan(4);
    await page.keyboard.press("End");
    await expect.poll(() => time(page)).toBeGreaterThan(70);
    await page.keyboard.press("Home");

    await page.getByLabel("Playback speed").selectOption("1.5");
    expect(await page.getByTestId("video").evaluate((v: HTMLVideoElement) => v.playbackRate)).toBe(1.5);
    await page.reload();
    await expect(page.getByLabel("Playback speed")).toHaveValue("1.5");
    await page.getByLabel("Playback speed").selectOption("1");

    await page.getByRole("button", { name: "Mute" }).click();
    expect(await page.getByTestId("video").evaluate((v: HTMLVideoElement) => v.muted)).toBe(true);
    await page.getByRole("button", { name: "Unmute" }).click();
    expect(await page.getByTestId("video").evaluate((v: HTMLVideoElement) => v.muted)).toBe(false);
    await expect(page.getByRole("button", { name: "Full screen" })).toBeEnabled();
  });

  test("player: captions in all five views", async ({ page }) => {
    await openLecture(page);
    for (const label of ["Original", "English", "हिन्दी", "தமிழ்", "മലയാളം"]) {
      await page.getByRole("button", { name: /^Captions:/ }).click();
      await page.getByRole("menuitemradio", { name: label }).click();
      await expect(page.getByRole("button", { name: `Captions: ${label}` })).toBeVisible();
      // Every view has its own <track>; choosing one only switches which is showing.
      const track = page.getByTestId("video").locator("track[data-active]");
      await expect(track).toHaveCount(1);
      const view = await track.getAttribute("data-view");
      // A translated view is made on first use (409 until then): the page says so, then shows it without a reload.
      const src = (await track.getAttribute("src"))!;
      await expect.poll(async () => (await page.request.get(src)).status(), { message: `captions ${label}`, timeout: 90_000 }).toBe(200);
      expect(await (await page.request.get(src)).text()).toContain("WEBVTT");
      await expect(page.getByText(/^Preparing captions in/)).toHaveCount(0, { timeout: 30_000 });
      await expect.poll(() => page.getByTestId("video").evaluate((v: HTMLVideoElement) =>
        [...v.textTracks].filter((t) => t.mode === "showing").map((t) => t.label).join()), { timeout: 10_000 }).toBe(view);
    }
    await page.getByRole("button", { name: /^Captions:/ }).click();
    await page.getByRole("menuitemradio", { name: "Off" }).click();
    await expect(page.getByTestId("video").locator("track[data-active]")).toHaveCount(0);
  });

  test("player: letter shortcuts follow the setting (on, only with Alt, off)", async ({ page }) => {
    await openLecture(page);
    await page.locator("body").click({ position: { x: 5, y: 300 } });
    await page.keyboard.press("l");
    await expect.poll(() => time(page)).toBeGreaterThan(9);
    await page.keyboard.press("j");
    await expect.poll(() => time(page)).toBeLessThan(1);
    await page.keyboard.press("n");
    await expect(page.getByRole("tab", { name: /Notes/ })).toHaveAttribute("aria-selected", "true");
    await page.keyboard.press("Escape");
    await page.locator("body").click({ position: { x: 5, y: 300 } });
    await page.keyboard.press("t");
    await expect(page.getByRole("tab", { name: "Transcript" })).toHaveAttribute("aria-selected", "true");

    await page.goto("/settings");
    await page.getByRole("group", { name: "Letter shortcuts" }).getByLabel("Only with Alt").check();
    await page.goto(`${lectureUrl}?t=0`);
    await page.locator("body").click({ position: { x: 5, y: 300 } });
    await page.keyboard.press("l");
    await page.waitForTimeout(300);
    expect(await time(page)).toBeLessThan(1);
    await page.keyboard.press("Alt+l");
    await expect.poll(() => time(page)).toBeGreaterThan(9);

    await page.goto("/settings");
    await page.getByRole("group", { name: "Letter shortcuts" }).getByLabel("Off").check();
    await page.goto(`${lectureUrl}?t=0`);
    await page.locator("body").click({ position: { x: 5, y: 300 } });
    const before = await time(page);
    await page.keyboard.press("Alt+l");
    await page.keyboard.press("l");
    await page.waitForTimeout(300);
    expect(await time(page)).toBe(before);
    await page.keyboard.press(" "); // space is not a letter: it always works
    await expect.poll(() => paused(page)).toBe(false);
    await page.keyboard.press(" ");

    await page.goto("/settings");
    await page.getByRole("group", { name: "Letter shortcuts" }).getByLabel("On", { exact: true }).check();
  });

  test("resume: continue where left off, Start over, ?t= wins", async ({ page }) => {
    await openLecture(page);
    await page.getByRole("slider", { name: "Seek" }).focus();
    for (let i = 0; i < 6; i += 1) await page.keyboard.press("ArrowRight");
    await expect.poll(() => time(page)).toBeGreaterThan(29);
    await page.goto("/");
    await page.goto(lectureUrl);
    await expect(page.getByText(/Continuing from 00:3/)).toBeVisible();
    await expect.poll(() => time(page)).toBeGreaterThan(29);
    await page.getByRole("button", { name: "Start over" }).click();
    await expect.poll(() => time(page)).toBeLessThan(1);
    await page.goto(`${lectureUrl}?t=50`);
    await expect.poll(() => time(page)).toBeGreaterThan(49);
  });

  test("transcript: edit a line, switch view, download both caption files", async ({ page }) => {
    await openLecture(page);
    await page.getByRole("tab", { name: "Transcript" }).click(); // Outline is the tab selected by default (F1)
    const row = page.getByTestId("segment").nth(1);
    await row.hover();
    await row.getByRole("button", { name: /^Edit the text at/ }).click();
    await page.getByLabel("Corrected text").fill("Today we discuss gradient descent carefully.");
    await page.getByRole("button", { name: "Save", exact: true }).click();
    await expect(page.getByText(/Saved/).first()).toBeVisible();
    await expect(page.getByTestId("segment").nth(1)).toContainText("carefully");

    await page.getByLabel("Transcript view").selectOption("en");
    await expect(page.getByTestId("segment").first()).toBeVisible();
    for (const ext of ["vtt", "srt"]) {
      const link = page.getByRole("link", { name: `.${ext}` });
      const response = await page.request.get((await link.getAttribute("href"))!);
      expect(response.status(), ext).toBe(200);
    }
    await page.getByLabel("Transcript view").selectOption("orig");
  });

  test("slides: next, previous, pin, zoom, Look closer", async ({ page }) => {
    await openLecture(page);
    await page.getByRole("tab", { name: "Slide" }).click();
    const strip = page.getByTestId("slide-strip").getByRole("option"); // a listbox since H5
    await strip.first().click();
    await expect(strip.first()).toHaveAttribute("aria-selected", "true");
    await page.getByRole("button", { name: "Next" }).click();
    await expect(strip.nth(1)).toHaveAttribute("aria-selected", "true");
    await page.getByRole("button", { name: "Previous" }).click();
    await expect(strip.first()).toHaveAttribute("aria-selected", "true");
    await page.getByRole("button", { name: "Pin" }).click();
    await expect(page.getByRole("button", { name: "Unpin" })).toHaveAttribute("aria-pressed", "true");
    await page.getByRole("button", { name: "Unpin" }).click();
    await page.getByRole("button", { name: "Zoom in" }).click();
    await expect(page.getByRole("button", { name: "Zoom out" })).toBeVisible();
    await page.getByRole("button", { name: "Zoom out" }).click();
    await page.getByRole("tabpanel").getByRole("button", { name: "Look closer", exact: true }).click();
    await expect(page.getByTestId("turn").first()).toBeVisible();
    await expect(page.getByTestId("turn").first()).toHaveAttribute("data-status", /completed|failed/, { timeout: 60_000 });
  });

  test("outline: a chapter's title seeks", async ({ page }) => {
    await openLecture(page);
    await page.getByRole("tab", { name: /^Outline/ }).click();
    const chapter = page.getByRole("button", { name: /play from/ }).filter({ hasText: "Summary" });
    await chapter.click();
    await expect.poll(() => time(page)).toBeGreaterThan(55);
  });

  test("notes: add, Ctrl+Enter, count, seek, download, delete", async ({ page }) => {
    await deleteAllNotes(page.request);
    await openLecture(page);
    await page.getByRole("tab", { name: "Notes" }).click();
    const box = page.getByPlaceholder("Write what you want to remember about this moment...");
    await box.fill("Slope means gradient");
    await page.getByRole("button", { name: "Save note" }).click();
    await box.fill("Learning rate matters");
    await box.press("Control+Enter");
    await expect(page.getByTestId("note")).toHaveCount(2);
    await expect(page.getByRole("tab", { name: /Notes/ })).toContainText("2");
    const download = page.waitForEvent("download");
    await page.getByRole("button", { name: "Download notes" }).click();
    expect((await download).suggestedFilename()).toMatch(/\.md$/);
    await page.getByTestId("note").first().getByRole("button", { name: /^Play from/ }).click();
    await page.getByTestId("note").first().getByRole("button", { name: /^Delete the note/ }).click();
    await expect(page.getByTestId("note")).toHaveCount(1);
  });

  test("questions: a starter question, scope switch and deep mode", async ({ page }) => {
    await openLecture(page);
    // Starter questions show while the lecture has no question history.
    const starter = page.getByTestId("starter").filter({ hasText: "Key ideas" });
    if (await starter.count()) {
      await starter.click();
      await expect(page.getByTestId("turn").last()).toHaveAttribute("data-status", "completed", { timeout: 60_000 });
    }
    await page.getByRole("button", { name: /^Options/ }).click(); // the options sit folded under the composer (M13)
    await page.getByRole("switch", { name: "Deep mode" }).click();
    await expect(page.getByRole("switch", { name: "Deep mode" })).toHaveAttribute("aria-checked", "true");
    await page.getByRole("switch", { name: "Deep mode" }).click();
    await page.getByLabel("Scope").selectOption("library");
    await page.getByLabel("Your question").fill("What is gradient descent?");
    await page.getByLabel("Your question").press("Enter");
    await expect(page.getByTestId("turn").last()).toHaveAttribute("data-status", "completed", { timeout: 60_000 });
  });

  test("lecture layout: one page scroll, nothing below the end; the questions panel goes away and comes back (ADR-0031)", async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    await openLecture(page);
    const panel = page.getByTestId("ask-panel");
    await expect(panel).toBeVisible();
    // The page ends where the lecture ends: no empty space to scroll into, and no scrolling column inside it.
    const sizes = await page.evaluate(() => {
      const content = document.querySelector("[data-testid=player] .page") as HTMLElement;
      const inner = [...document.querySelectorAll("[data-testid=player] *")].filter((e) => {
        const s = getComputedStyle(e);
        return /(auto|scroll)/.test(s.overflowY) && e.scrollHeight > e.clientHeight + 1 && !e.closest("[data-testid=ask-panel]") && !e.closest("[role=tabpanel]"); // the transcript follows the video in its own box
      }).length;
      return { doc: document.documentElement.scrollHeight, end: Math.ceil(content.getBoundingClientRect().bottom + window.scrollY), inner };
    });
    expect(sizes.doc - sizes.end).toBeLessThanOrEqual(1);
    expect(sizes.inner).toBe(0);
    await page.getByRole("button", { name: "Put the questions away" }).click();
    await expect(panel).toHaveCount(0);
    await expect(page.getByTestId("ask-strip")).toBeVisible();
    await page.reload();
    await expect(page.getByTestId("ask-strip")).toBeVisible(); // remembered
    await page.getByRole("button", { name: "Bring the questions back" }).click();
    await expect(panel).toBeVisible();
    await expect(page.getByRole("textbox", { name: /question/i })).toBeFocused();
  });

  test("activity: the lecture row and its details", async ({ page }) => {
    await openLecture(page);
    await page.goto("/jobs");
    const row = page.getByTestId("job-row").first();
    await expect(row).toBeVisible();
    await row.getByRole("button", { expanded: false }).first().click();
    await expect(row.getByRole("button", { expanded: true })).toBeVisible();
    await expect(row.getByRole("table")).toBeVisible();
  });

  test("storage: freeing speech audio asks first and runs", async ({ page }) => {
    await openLecture(page);
    await page.goto("/storage");
    const row = page.getByTestId("reclaim-row").first();
    await row.getByRole("button", { name: /^Details of/ }).click();
    await row.getByRole("button", { name: /^(Free|Move) \d/ }).click();
    await expect(page.getByRole("dialog")).toContainText("Removes:");
    await page.getByRole("dialog").getByRole("button", { name: /Free up|Move them/ }).click();
    await expect(page.getByText(/Freeing up space/)).toBeVisible();
  });

  test("share: export, download, delete", async ({ page }) => {
    await openLecture(page);
    await page.goto("/bundles");
    await page.getByRole("button", { name: /Send lectures/ }).click();
    await page.getByTestId("export-picker").getByRole("checkbox").first().check();
    await page.getByRole("button", { name: "Next", exact: true }).click();
    await page.getByRole("button", { name: /^Make the share file for 1 lecture/ }).click();
    const item = page.getByTestId("export-history").locator("li").first();
    await expect(item).toHaveAttribute("data-status", "ready", { timeout: 60_000 });
    const href = await item.getByRole("link", { name: /Download/ }).getAttribute("href");
    const response = await page.request.get(href!);
    expect(response.status()).toBe(200);
    await item.getByRole("button", { name: "Delete this share file" }).click();
    await expect(page.getByTestId("export-history")).toHaveCount(0);
  });

  test("settings: a change survives a reload; the theme applies at once", async ({ page }) => {
    await page.goto("/settings");
    const letters = page.getByRole("group", { name: "Letter shortcuts" });
    await letters.getByLabel("Only with Alt").check();
    await page.reload();
    await expect(letters.getByLabel("Only with Alt")).toBeChecked();
    await letters.getByLabel("On", { exact: true }).check();
    const dark = () => page.evaluate(() => document.documentElement.classList.contains("dark"));
    const theme = page.getByRole("group", { name: "Theme" });
    await theme.getByLabel(await dark() ? "Light" : "Dark").check();
    const after = await dark();
    await page.reload();
    await expect.poll(dark).toBe(after);
    await theme.getByLabel("System").check();
  });

  test("shell: navigation, skip link, route announcement, page not found", async ({ page }) => {
    await page.goto("/");
    const nav = page.getByRole("navigation", { name: "Main" });
    for (const [name, url] of [["Activity", "/jobs"], ["Share", "/bundles"], ["Storage", "/storage"], ["Settings", "/settings"], ["Learn", "/"]] as const) {
      await nav.getByRole("link", { name }).click();
      await expect(page).toHaveURL(new RegExp(`${url}$`));
      await expect(page.getByTestId("route-announcer")).not.toBeEmpty();
    }
    await page.goto("/settings");
    await page.keyboard.press("Tab");
    await expect(page.getByRole("link", { name: /Skip to/ })).toBeFocused();
    await page.goto("/no-such-page");
    await expect(page.getByRole("heading", { level: 1, name: "There is nothing at this address." })).toBeVisible();
  });

  test("lecture row: delete asks first, then removes the lecture", async ({ page }) => {
    await openLecture(page);
    await page.goto("/");
    const card = page.getByTestId("video-card").first();
    await card.getByRole("button", { name: /^More about/ }).click();
    await card.getByRole("button", { name: "Delete" }).click();
    await page.getByRole("button", { name: "Keep it" }).click();
    await expect(card).toBeVisible();
    await card.getByRole("button", { name: "Delete" }).click();
    await page.getByRole("dialog").getByRole("button", { name: "Delete" }).click();
    await expect(page.getByTestId("video-card")).toHaveCount(0);
    lectureUrl = "";
  });
});
