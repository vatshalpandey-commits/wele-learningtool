/** The slide-strip listbox pattern (fix H5): one tab stop that follows the selected slide; Left, Right, Home, End move focus. */
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ROVING_ITEM, useRovingFocus } from "@/design";

function Strip({ selected = 0, onOpen = () => {} }: { selected?: number; onOpen?: (i: number) => void }) {
  const { ref, onKeyDown, onFocus } = useRovingFocus<HTMLDivElement>({ orientation: "horizontal" });
  return (
    <div ref={ref} role="listbox" aria-label="Slides" aria-orientation="horizontal" onKeyDown={onKeyDown} onFocus={onFocus}>
      {Array.from({ length: 60 }, (_, i) => (
        <div
          key={i} role="option" aria-selected={i === selected} {...{ [ROVING_ITEM]: "" }}
          onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onOpen(i); } }}
        >
          Slide {i + 1}
        </div>
      ))}
    </div>
  );
}

describe("useRovingFocus (listbox)", () => {
  it("puts exactly one option in the tab order: the selected one", () => {
    render(<Strip selected={4} />);
    const stops = screen.getAllByRole("option").filter((o) => o.getAttribute("tabindex") === "0");
    expect(stops).toHaveLength(1);
    expect(stops[0]).toHaveTextContent("Slide 5");
  });

  it("follows the selection when it changes", () => {
    const { rerender } = render(<Strip selected={0} />);
    rerender(<Strip selected={9} />);
    expect(screen.getByRole("option", { name: "Slide 10" })).toHaveAttribute("tabindex", "0");
    expect(screen.getByRole("option", { name: "Slide 1" })).toHaveAttribute("tabindex", "-1");
  });

  it("moves with ArrowRight, ArrowLeft, Home and End, and opens with Enter", async () => {
    const onOpen = vi.fn();
    render(<Strip onOpen={onOpen} />);
    const first = screen.getByRole("option", { name: "Slide 1" });
    first.focus();
    await userEvent.keyboard("{ArrowRight}");
    const second = screen.getByRole("option", { name: "Slide 2" });
    expect(second).toHaveFocus();
    expect(second).toHaveAttribute("tabindex", "0");
    expect(first).toHaveAttribute("tabindex", "-1");
    await userEvent.keyboard("{End}");
    expect(screen.getByRole("option", { name: "Slide 60" })).toHaveFocus();
    await userEvent.keyboard("{ArrowLeft}{Enter}");
    expect(onOpen).toHaveBeenCalledWith(58);
    await userEvent.keyboard("{Home}");
    expect(first).toHaveFocus();
  });
});
