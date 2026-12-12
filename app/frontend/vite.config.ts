/// <reference types="vitest/config" />
import { fileURLToPath, URL } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the Vite server (port 5173) proxies the API and the media to the backend (port 8000).
// In production FastAPI serves the output of `npm run build` from the same origin as the API (AD-06).
const backend = "http://127.0.0.1:8000";

// The API only accepts its own Host and Origin (DNS-rebinding guard, REST_API "Conventions"). The proxy therefore
// addresses it as itself: changeOrigin sets Host to 127.0.0.1:8000, and the Origin the browser sent for port 5173 is
// replaced by the backend's own.
const toBackend = {
  target: backend,
  changeOrigin: true,
  configure: (proxy: { on: (event: string, handler: (req: { setHeader: (k: string, v: string) => void; getHeader: (k: string) => unknown }) => void) => void }) => {
    proxy.on("proxyReq", (req) => {
      if (req.getHeader("origin")) req.setHeader("origin", backend);
    });
  },
};

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": toBackend,
      "/media": toBackend,
      "/auth": toBackend, // the sign-in link (ADR-0017): the cookie it sets is for `localhost`, whatever the port
    },
  },
  build: { outDir: "dist", sourcemap: false, chunkSizeWarningLimit: 900 },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
    css: false,
  },
});
