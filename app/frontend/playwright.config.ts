import { defineConfig } from "@playwright/test";

// The end-to-end test runs against a seeded backend (app/backend/tests/e2e_server.py): the real API and worker, the real
// FFmpeg and indexing stages and a real Qdrant, with fake models. It serves the built frontend, so run `npm run build` first.
// It drives the Chrome that is installed on this PC, so no browser is downloaded.
const PORT = 8123;
// The API answers only to its session token (ADR-0017). The seeded backend uses this fixed one, and the browser sends it
// on every request, which stands in for the cookie a real browser gets from the tray icon's sign-in link.
const TOKEN = "e2e-token-0123456789abcdefghijklmnopqrstuv";

export default defineConfig({
  testDir: "./e2e",
  timeout: 180_000,
  expect: { timeout: 15_000 },
  workers: 1,
  retries: 0,
  reporter: [["list"]],
  use: { baseURL: `http://127.0.0.1:${PORT}`, channel: "chrome", headless: true, trace: "retain-on-failure", viewport: { width: 1440, height: 900 },
    extraHTTPHeaders: { "X-WeLe-Token": TOKEN },
    // No sound card in the loop: with Windows' default output unavailable (2026-12-02, e.g. Bluetooth headphones away), an
    // unmuted video stays at 0.04 s while saying it plays, and every test that plays a lecture fails.
    launchOptions: { args: ["--disable-audio-output"] } },
  webServer: {
    command: `uv run --project ../backend python ../backend/tests/e2e_server.py ${PORT} e2e/.media`,
    url: `http://127.0.0.1:${PORT}/favicon.svg`, // an open path: the health route needs the token
    reuseExistingServer: false,
    timeout: 180_000,
    stdout: "pipe",
    stderr: "pipe",
  },
});
