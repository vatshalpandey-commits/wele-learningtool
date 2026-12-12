import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

const toast = vi.hoisted(() => Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }));
vi.mock("sonner", () => ({ toast }));
// jsdom has no layout: render every row.
vi.mock("@tanstack/react-virtual", () => ({
  useVirtualizer: ({ count }: { count: number }) => ({
    getVirtualItems: () => Array.from({ length: count }, (_, index) => ({ index, key: index, start: index * 44 })),
    getTotalSize: () => count * 44, scrollToIndex: () => undefined, measureElement: () => undefined,
  }),
}));

import { ERROR_MESSAGES } from "@/lib/messages";
import { createTimeStore } from "./player/timeStore";
import { TranscriptTab } from "./TranscriptTab";

afterEach(() => vi.unstubAllGlobals());

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json" } });
}

describe("M9: an edit that was not saved", () => {
  it("says so in a sentence, not with the server's raw message", async () => {
    vi.stubGlobal("fetch", vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === "PUT") return json({ error: { code: "E_INTERNAL", message: "sqlite3.OperationalError: database is locked", details: {} } }, 500);
      return json({ video_id: "v1", view: "orig", status: "ready", job_id: null, segments: [
        { segment_id: "s_00001", start: 1, end: 4, text: "The slope tells us where to go", language: "en", confidence: 0.9, corrected: false },
      ] });
    }));
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(<QueryClientProvider client={client}>
      <TranscriptTab videoId="v1" player={{ store: createTimeStore() }} onSeek={vi.fn()} view="orig" onView={vi.fn()} highlight={[]} />
    </QueryClientProvider>);
    await userEvent.click(await screen.findByRole("button", { name: "Edit the text at 00:01" }));
    await userEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(toast.error).toHaveBeenCalled());
    expect(toast.error).toHaveBeenCalledWith(ERROR_MESSAGES.E_INTERNAL);
    expect(screen.getByText("sqlite3.OperationalError: database is locked").closest("details")).not.toBeNull();
  });
});
