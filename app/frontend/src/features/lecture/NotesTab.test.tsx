import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("sonner", () => ({ toast: Object.assign(vi.fn(), { success: vi.fn(), error: vi.fn() }) }));

import { NotesTab } from "./NotesTab";
import { createTimeStore } from "./player/timeStore";

beforeEach(() => window.localStorage.clear());
afterEach(() => vi.restoreAllMocks());

describe("C2: the browser's storage is full", () => {
  it("keeps the note in the box and says it was not saved", async () => {
    const store = createTimeStore(754);
    render(<NotesTab videoId="v1" title="Lecture 4" player={{ store, getTime: store.get }} onSeek={() => undefined} />);
    const box = screen.getByRole("textbox");
    await userEvent.type(box, "The chain rule, layer by layer");
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new DOMException("full", "QuotaExceededError"); });
    await userEvent.click(screen.getByRole("button", { name: "Save note" }));

    expect(box).toHaveValue("The chain rule, layer by layer");
    expect(screen.getByRole("alert")).toHaveTextContent("This note was not saved: the browser's storage is full. Download your notes, then delete some.");
    expect(screen.getByLabelText(/Note at 12:34/)).toBe(box); // the note still belongs to its moment
  });
});
