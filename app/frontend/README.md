# WeLe frontend

Vite + React + TypeScript + Tailwind, with shadcn/ui-style components (Radix primitives). The screens are specified in
`specs/ux/`; the API in `specs/api/`.

```text
npm install          # once
npm run dev          # the Vite server on http://127.0.0.1:5173; /api and /media are proxied to the API on port 8000
npm run build        # type-checks, then writes dist/, which `wele-api` serves from its own origin (AD-06)
npm test             # component and logic tests (Vitest)
npm run e2e          # the Playwright flow against a seeded backend (run `npm run build` first)
```

* **Contract types** in `src/contracts/_generated/` are generated from the JSON Schemas by `uv run wele contracts generate`
  (from `app/backend`). Never edit them; `wele contracts check` fails when they are stale.
* **Fonts** (Inter, Noto Sans Devanagari, Tamil, Malayalam and Mono) come from `@fontsource` packages and are bundled: nothing is
  loaded from a CDN.
* **Server state** is TanStack Query. One `EventSource` per page (`src/api/events.ts`) feeds `applyEvent`
  (`src/api/sseCache.ts`), which patches the cache; nothing polls while a stream is connected.
* **localStorage** holds UI preferences (theme, language pin, panel width) and the IDs of unfinished uploads. Never answers or
  transcripts.
* **The end-to-end test** drives the Chrome installed on this PC (`channel: "chrome"`), so no browser is downloaded. Its backend
  is `app/backend/tests/e2e_server.py`: the real API, worker, FFmpeg stages and Qdrant, with fake models.
