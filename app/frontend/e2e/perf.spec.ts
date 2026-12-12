import fs from "node:fs";
import { expect, test } from "@playwright/test";

// The home screen with 200 lectures must be interactive in under one second (ADR-0018 P-8). Runs only on request, against a
// seeded library:
//   WELE_PERF=1 WELE_E2E_SEED_LECTURES=200 npx playwright test e2e/perf.spec.ts
// WELE_PERF_OUT names a file to append the measured numbers to.
test.skip(!process.env.WELE_PERF, "set WELE_PERF=1 (and WELE_E2E_SEED_LECTURES=200) to measure");

test("the home screen with 200 lectures is interactive in under one second", async ({ page }) => {
  const runs: { interactive: number; lcp: number; cls: number; dom: number }[] = [];
  for (let i = 0; i < 5; i += 1) {
    await page.goto("/", { waitUntil: "commit" });
    // Interactive: the lecture list has rendered its cards and the ask box accepts typing.
    await expect(page.getByRole("tab", { name: /^All ?\d+/ })).toBeVisible(); // "All 100+" while pages load (M1)
    await expect(page.getByTestId("video-card").first()).toBeVisible();
    await expect(page.locator("#library-ask")).toBeEnabled();
    await page.waitForTimeout(300); // let layout shifts and LCP settle before reading them
    const m = await page.evaluate(async () => {
      const nav = performance.getEntriesByType("navigation")[0] as PerformanceNavigationTiming;
      const lcp = await new Promise<number>((resolve) => {
        new PerformanceObserver((list) => { const e = list.getEntries(); resolve(e[e.length - 1]?.startTime ?? 0); }).observe({ type: "largest-contentful-paint", buffered: true });
        setTimeout(() => resolve(0), 500);
      });
      const cls = await new Promise<number>((resolve) => {
        let sum = 0;
        new PerformanceObserver((list) => { for (const e of list.getEntries() as (PerformanceEntry & { value: number; hadRecentInput: boolean })[]) if (!e.hadRecentInput) sum += e.value; })
          .observe({ type: "layout-shift", buffered: true });
        setTimeout(() => resolve(sum), 300);
      });
      return { interactive: performance.now(), dom: nav.domContentLoadedEventEnd, lcp, cls };
    });
    runs.push({ interactive: m.interactive - 300, lcp: m.lcp, cls: m.cls, dom: m.dom });
    expect(await page.getByTestId("video-card").count()).toBeLessThan(80); // beyond 60 lectures only visible rows render
  }
  const median = (xs: number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];
  const result = {
    interactive_ms: Math.round(median(runs.map((r) => r.interactive))), dom_content_loaded_ms: Math.round(median(runs.map((r) => r.dom))),
    lcp_ms: Math.round(median(runs.map((r) => r.lcp))), cls: Number(median(runs.map((r) => r.cls)).toFixed(4)),
  };
  console.log("PERF", JSON.stringify(result));
  if (process.env.WELE_PERF_OUT) fs.appendFileSync(process.env.WELE_PERF_OUT, `${new Date().toISOString()} ${JSON.stringify(result)}\n`);
  expect(result.interactive_ms).toBeLessThan(1000);
  expect(result.cls).toBeLessThan(0.1);
});
