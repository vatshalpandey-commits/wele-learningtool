import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SHORTCUTS } from "@/lib/shortcuts";
import { ShortcutLists } from "./ShortcutsDialog";

/** F5: the dialog lists exactly the rows of the one keyboard map; the lecture's handler is checked against the same rows in LecturePage.test.tsx. */
describe("F5: the shortcuts dialog", () => {
  it("lists every row of the map once, in its group", () => {
    render(<ShortcutLists mode="on" />);
    const listed = (scope: string) => [...screen.getByTestId(`shortcuts-${scope}`).querySelectorAll<HTMLElement>("[data-shortcut]")].map((r) => r.dataset.shortcut);
    expect(listed("global")).toEqual(SHORTCUTS.filter((s) => s.scope === "global").map((s) => s.id));
    expect(listed("lecture")).toEqual(SHORTCUTS.filter((s) => s.scope === "lecture").map((s) => s.id));
  });

  it("shows Alt + the key when letters need Alt, and greys the letter rows when they are off", () => {
    const { rerender } = render(<ShortcutLists mode="with_alt" />);
    expect(screen.getByText("Alt + J / L")).toBeInTheDocument();
    expect(screen.getByText("Space")).toBeInTheDocument(); // not a letter: no Alt
    rerender(<ShortcutLists mode="off" />);
    const row = (id: string) => document.querySelector(`[data-shortcut="${id}"]`)!;
    expect(row("seek10")).toHaveClass("opacity-40");
    expect(row("play")).not.toHaveClass("opacity-40");
  });
});
