import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { TextTab, TextTabs, TextTabsContent, TextTabsList } from "@/design";

function Tabs() {
  return (
    <TextTabs defaultValue="outline">
      <TextTabsList aria-label="Lecture">
        <TextTab value="outline">Outline</TextTab>
        <TextTab value="transcript">Transcript</TextTab>
        <TextTab value="notes" count={3}>Notes</TextTab>
      </TextTabsList>
      <TextTabsContent value="outline">outline panel</TextTabsContent>
      <TextTabsContent value="transcript">transcript panel</TextTabsContent>
      <TextTabsContent value="notes">notes panel</TextTabsContent>
    </TextTabs>
  );
}

describe("TextTabs", () => {
  it("selects with the arrow keys and moves focus with the selection", async () => {
    render(<Tabs />);
    const outline = screen.getByRole("tab", { name: "Outline" });
    expect(outline).toHaveAttribute("aria-selected", "true");
    outline.focus();
    await userEvent.keyboard("{ArrowRight}");
    const transcript = screen.getByRole("tab", { name: "Transcript" });
    expect(transcript).toHaveFocus();
    expect(transcript).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tabpanel")).toHaveTextContent("transcript panel");
    await userEvent.keyboard("{End}");
    expect(screen.getByRole("tab", { name: /Notes/ })).toHaveFocus();
  });

  it("is one tab stop: Tab lands on the selected tab, the next Tab leaves the list", async () => {
    render(<><button type="button">before</button><Tabs /></>);
    screen.getByRole("button", { name: "before" }).focus();
    await userEvent.tab();
    expect(screen.getByRole("tab", { name: "Outline" })).toHaveFocus();
    await userEvent.tab();
    expect(screen.getByRole("tabpanel")).toHaveFocus();
  });

  it("shows a count as plain text after the label", () => {
    render(<Tabs />);
    const notes = screen.getByRole("tab", { name: /^Notes/ });
    expect(notes).toHaveTextContent("Notes 3");
    expect(notes.querySelector("span")).toHaveClass("font-normal", "text-body");
  });
});
