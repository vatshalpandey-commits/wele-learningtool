import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { AccordionList, AccordionRow, IconButton } from "@/design";

describe("AccordionRow", () => {
  it("opens and closes its body with the trigger; the body stays mounted", async () => {
    render(
      <AccordionList>
        <AccordionRow label="Backpropagation" title="Backpropagation" meta="08:15" body={<p>The chain rule.</p>} />
      </AccordionList>,
    );
    const trigger = screen.getByRole("button", { name: "Backpropagation" });
    expect(trigger).toHaveAttribute("aria-expanded", "false");
    const body = document.getElementById(trigger.getAttribute("aria-controls")!)!;
    expect(body).not.toBeVisible();
    expect(body).toHaveTextContent("The chain rule.");
    await userEvent.click(trigger);
    expect(trigger).toHaveAttribute("aria-expanded", "true");
    expect(body).toBeVisible();
    await userEvent.click(trigger);
    expect(body).not.toBeVisible();
  });

  it("mounts a lazy body only when open, and can be controlled", async () => {
    const onOpenChange = vi.fn();
    const { rerender } = render(
      <AccordionList><AccordionRow label="Row" title="Row" body={<p>Late</p>} lazy open={false} onOpenChange={onOpenChange} /></AccordionList>,
    );
    expect(screen.queryByText("Late")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Row" }));
    expect(onOpenChange).toHaveBeenCalledWith(true);
    rerender(<AccordionList><AccordionRow label="Row" title="Row" body={<p>Late</p>} lazy open onOpenChange={onOpenChange} /></AccordionList>);
    expect(screen.getByText("Late")).toBeVisible();
  });

  it("is a heading without a main action, a button or a link with one", () => {
    render(
      <MemoryRouter>
        <AccordionList>
          <AccordionRow label="A" title="Plain" />
          <AccordionRow label="B" title="Seek" onTitle={() => {}} />
          <AccordionRow label="C" title="Open" to="/videos/c" trailing={<IconButton icon="arrow-right" label="Open C" />} />
        </AccordionList>
      </MemoryRouter>,
    );
    expect(screen.getByRole("heading", { level: 3, name: "Plain" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Seek" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Open" })).toHaveAttribute("href", "/videos/c");
    expect(screen.getByRole("button", { name: "Open C" })).toBeInTheDocument();
  });

  it("passes attributes to the list item", () => {
    render(<AccordionList><AccordionRow label="X" title="X" liProps={{ "data-testid": "video-card", "data-status": "ready" }} /></AccordionList>);
    expect(screen.getByTestId("video-card")).toHaveAttribute("data-status", "ready");
  });
});

describe("AccordionList with roving focus", () => {
  function Outline({ onSeek = () => {} }: { onSeek?: (t: string) => void }) {
    return (
      <>
        <button type="button">before</button>
        <AccordionList roving ordered aria-label="Outline">
          {["Introduction", "Backpropagation", "Gradient descent"].map((t) => (
            <AccordionRow key={t} label={t} title={t} onTitle={() => onSeek(t)} body={<button type="button">Ask about {t}</button>} />
          ))}
        </AccordionList>
        <button type="button">after</button>
      </>
    );
  }

  it("is one tab stop, and Up, Down, Home and End move between row heads", async () => {
    render(<Outline />);
    // the titles carry the roving item; the plus buttons are out of the tab order
    const titles = screen.getAllByRole("button").filter((el) => el.hasAttribute("data-roving-item"));
    expect(titles).toHaveLength(3);
    expect(titles.map((el) => el.getAttribute("tabindex"))).toEqual(["0", "-1", "-1"]);

    screen.getByRole("button", { name: "before" }).focus();
    await userEvent.tab();
    expect(titles[0]).toHaveFocus();
    await userEvent.tab();
    expect(screen.getByRole("button", { name: "after" })).toHaveFocus();

    titles[0].focus();
    await userEvent.keyboard("{ArrowDown}");
    expect(titles[1]).toHaveFocus();
    expect(titles[1]).toHaveAttribute("tabindex", "0");
    expect(titles[0]).toHaveAttribute("tabindex", "-1");
    await userEvent.keyboard("{End}");
    expect(titles[2]).toHaveFocus();
    await userEvent.keyboard("{ArrowDown}");
    expect(titles[2]).toHaveFocus();
    await userEvent.keyboard("{Home}");
    expect(titles[0]).toHaveFocus();
    await userEvent.keyboard("{ArrowUp}");
    expect(titles[0]).toHaveFocus();
  });

  it("Enter runs the title's action; Space or Right opens; Left closes", async () => {
    const onSeek = vi.fn();
    render(<Outline onSeek={onSeek} />);
    const title = screen.getAllByRole("button", { name: "Backpropagation" }).find((el) => el.hasAttribute("data-roving-item"))!;
    const trigger = screen.getAllByRole("button", { name: "Backpropagation" }).find((el) => el.hasAttribute("aria-expanded"))!;
    expect(trigger).toHaveAttribute("tabindex", "-1");

    title.focus();
    await userEvent.keyboard("{Enter}");
    expect(onSeek).toHaveBeenCalledWith("Backpropagation");
    expect(trigger).toHaveAttribute("aria-expanded", "false");

    await userEvent.keyboard(" ");
    expect(trigger).toHaveAttribute("aria-expanded", "true");
    expect(onSeek).toHaveBeenCalledOnce();

    await userEvent.keyboard("{ArrowLeft}");
    expect(trigger).toHaveAttribute("aria-expanded", "false");
    await userEvent.keyboard("{ArrowRight}");
    expect(trigger).toHaveAttribute("aria-expanded", "true");

    // Up and Down inside an open body do not move between rows
    const inner = screen.getByRole("button", { name: "Ask about Backpropagation" });
    inner.focus();
    await userEvent.keyboard("{ArrowDown}");
    expect(inner).toHaveFocus();
  });

  it("uses the trigger as the row head when the title is not a control", async () => {
    render(
      <AccordionList roving>
        <AccordionRow label="One" title="One" body={<p>1</p>} />
        <AccordionRow label="Two" title="Two" body={<p>2</p>} />
      </AccordionList>,
    );
    const [one, two] = screen.getAllByRole("button");
    expect(one).toHaveAttribute("tabindex", "0");
    expect(two).toHaveAttribute("tabindex", "-1");
    one.focus();
    await userEvent.keyboard(" ");
    expect(one).toHaveAttribute("aria-expanded", "true");
    await userEvent.keyboard(" ");
    expect(one).toHaveAttribute("aria-expanded", "true"); // Space opens; Left closes
    await userEvent.keyboard("{ArrowLeft}{ArrowDown}");
    expect(one).toHaveAttribute("aria-expanded", "false");
    expect(two).toHaveFocus();
  });
});
