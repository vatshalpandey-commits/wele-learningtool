import path from "node:path";
import { expect, test, type Page } from "@playwright/test";

// Runs after flow.spec.ts (file order), which needs an empty library. Phase D step 6, with a keyboard only and with the accessibility tree a screen reader reads (Chromium's, through
// Playwright's ARIA snapshot). Every screen, the lecture in Watch and in Read.
const LECTURE = path.resolve("e2e/.media/lecture.mp4");

async function lectureUrl(page: Page): Promise<string> {
  await page.goto("/");
  const card = page.getByTestId("video-card");
  await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  if ((await card.count()) === 0) {
    await page.getByRole("button", { name: "Add lectures" }).first().click();
    await page.getByTestId("file-input").setInputFiles(LECTURE);
    await expect(page.getByTestId("upload-row").last()).toHaveAttribute("data-state", /done|finishing/, { timeout: 60_000 });
    await page.keyboard.press("Escape");
  }
  await expect(card.first()).toHaveAttribute("data-status", "ready", { timeout: 120_000 });
  return `/videos/${await card.first().getAttribute("data-video-id")}`;
}

const ROLES = "button|link|textbox|searchbox|combobox|checkbox|radio|switch|slider|tab|menuitem|menuitemradio|option|spinbutton";

async function screens(page: Page) {
  const lecture = await lectureUrl(page);
  return [
    { name: "Learn", url: "/" }, { name: "Lecture, Watch", url: lecture }, { name: "Lecture, Read", url: lecture, read: true },
    { name: "Activity", url: "/jobs" }, { name: "Share", url: "/bundles" }, { name: "Storage", url: "/storage" },
    { name: "Settings", url: "/settings" }, { name: "Set up", url: "/setup" }, { name: "Not found", url: "/no-such-page" },
  ];
}

async function open(page: Page, s: { url: string; read?: boolean }) {
  await page.goto("/");
  await page.evaluate((read) => localStorage.setItem("wele.layout", JSON.stringify(read ? "read" : "watch")), !!s.read);
  await page.goto(s.url);
  await page.waitForLoadState("networkidle");
  await expect(page.getByRole("heading", { level: 1 })).toHaveCount(1);
}

test.describe("accessibility", () => {
  test("every control in the accessibility tree has a name; counts are read with a space", async ({ page }) => {
    test.setTimeout(300_000);
    for (const s of await screens(page)) {
      await open(page, s);
      const tree = await page.locator("body").ariaSnapshot();
      const unnamed = tree.split("\n").filter((line) => new RegExp(`^\\s*- (${ROLES})(\\s*\\[[^\\]]*\\])*\\s*:?\\s*$`).test(line));
      expect(unnamed, `${s.name}: controls without a name\n${tree}`).toEqual([]);
      // TextTab counts (note 6): "All 1", never "All1"
      const glued = tree.split("\n").filter((line) => /- tab "[^"]*[A-Za-z]\d/.test(line));
      expect(glued, `${s.name}: a tab name runs its count into the label`).toEqual([]);
    }
  });

  test("keyboard only: every stop is visible, shows the focus ring, and Tab never gets stuck", async ({ page }) => {
    test.setTimeout(300_000);
    for (const s of await screens(page)) {
      await open(page, s);
      await page.locator("body").click({ position: { x: 2, y: 2 } }); // start from the page, as after a click on nothing
      const seen: string[] = [];
      const problems: string[] = [];
      let wrapped = false;
      for (let i = 0; i < 120; i += 1) {
        await page.keyboard.press("Tab");
        const stop = await page.evaluate(() => {
          const el = document.activeElement as HTMLElement | null;
          if (!el || el === document.body) return null;
          el.scrollIntoView({ block: "nearest" });
          const r = el.getBoundingClientRect();
          const style = getComputedStyle(el);
          const name = (el.getAttribute("aria-label") ?? el.textContent ?? "").trim().replace(/\s+/g, " ").slice(0, 40);
          return {
            id: `${el.tagName.toLowerCase()}[${el.getAttribute("role") ?? ""}] "${name}"`,
            visible: r.width > 0 && r.height > 0 && style.visibility !== "hidden",
            ring: style.outlineStyle !== "none" && parseFloat(style.outlineWidth) >= 2,
            key: el.dataset.a11yKey ?? (el.dataset.a11yKey = String(Math.random())),
          };
        });
        if (stop === null) { wrapped = true; break; } // past the last stop: back to the page
        if (seen.includes(stop.key)) { wrapped = true; break; } // back at an earlier stop: a full cycle
        seen.push(stop.key);
        if (!stop.visible) problems.push(`hidden stop: ${stop.id}`);
        if (!stop.ring) problems.push(`no focus ring: ${stop.id}`);
      }
      console.log(`${s.name}: ${seen.length} tab stops`);
      expect(problems, s.name).toEqual([]);
      expect(wrapped, `${s.name}: Tab did not come round in 120 presses`).toBe(true);
    }
  });
});
