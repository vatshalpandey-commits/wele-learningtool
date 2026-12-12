import { beforeEach, describe, expect, it, vi } from "vitest";
import { NOTES_EVENT, addNote, deleteNote, notesMarkdown, readNotes } from "./notes";
import { forgetVideo } from "./resume";

beforeEach(() => window.localStorage.clear());

describe("notes", () => {
  it("keeps notes in time order and exports them as Markdown", () => {
    addNote("v1", 754.9, "  Backpropagation is the chain rule  ", 2);
    addNote("v1", 61, "Definition of a\nloss function", 3);
    addNote("v1", 10, "   ", 4); // empty: not saved
    const notes = readNotes("v1");
    expect(notes.map((n) => [n.t, n.text])).toEqual([[61, "Definition of a\nloss function"], [754, "Backpropagation is the chain rule"]]);
    expect(notesMarkdown("Lecture 4", notes)).toBe("# Notes: Lecture 4\n\n- **01:01** Definition of a loss function\n- **12:34** Backpropagation is the chain rule\n");
    expect(deleteNote("v1", notes[0].id).notes.map((n) => n.t)).toEqual([754]);
    expect(readNotes("other")).toEqual([]);
  });
});

describe("quotes and thumbnails (ADR-0018)", () => {
  beforeEach(() => window.localStorage.clear());
  it("keeps quotes and thumbnails on notes, and says so", () => {
    const on = vi.fn();
    window.addEventListener("wele-notes", on);
    addNote("v1", 30, "", Date.now(), { quote: "the slope", thumb: "/t/1" });
    expect(readNotes("v1")[0]).toMatchObject({ quote: "the slope", thumb: "/t/1", text: "" });
    expect(on).toHaveBeenCalled();
  });
});

describe("C2: a note that cannot be stored", () => {
  beforeEach(() => window.localStorage.clear());

  it("reports that it was not saved, and tells no one it changed", () => {
    const setItem = vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => { throw new DOMException("full", "QuotaExceededError"); });
    const on = vi.fn();
    window.addEventListener(NOTES_EVENT, on);
    const result = addNote("v1", 30, "Keep this");
    setItem.mockRestore();
    window.removeEventListener(NOTES_EVENT, on);
    expect(result.ok).toBe(false);
    expect(result.notes).toEqual([]);
    expect(on).not.toHaveBeenCalled();
  });

  it("forgetting a lecture removes its notes key, not only its notes", () => {
    addNote("v1", 30, "A note");
    forgetVideo("v1");
    expect(window.localStorage.getItem("wele.notes.v1")).toBeNull();
  });
});
