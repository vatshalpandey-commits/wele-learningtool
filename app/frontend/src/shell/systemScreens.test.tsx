import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { NotFound } from "./NotFound";
import { ScreenBoundary } from "./ScreenBoundary";
import { SignedOut } from "./SignedOut";

/** AUDIT_AND_UI_BLUEPRINT 6.9: each system screen has one h1, its eyebrow, and one primary action. */
describe("system screens (6.9)", () => {
  it("signed out: a display heading with its key phrase, and one button", () => {
    render(<SignedOut />);
    const h1 = screen.getByRole("heading", { level: 1 });
    expect(h1).toHaveTextContent("This browser is not signed in.");
    expect(h1).toHaveClass("t-display");
    expect(h1.querySelector("em")).toHaveTextContent("not signed in.");
    expect(screen.getByText("Signed out")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveAttribute("data-testid", "signed-out");
    expect(screen.getAllByRole("button")).toHaveLength(1);
  });

  it("not found: one heading and the way back", () => {
    render(<MemoryRouter><NotFound /></MemoryRouter>);
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("There is nothing at this address.");
    expect(screen.getByText("Not found")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Back to your lectures" })).toHaveAttribute("href", "/");
  });

  it("a screen that broke: says the learner's work is safe and offers Reload", () => {
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    function Broken(): never { throw new Error("boom"); }
    render(<ScreenBoundary resetKey="/x"><Broken /></ScreenBoundary>);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("This screen stopped working.");
    expect(screen.getByText("Something broke")).toBeInTheDocument();
    expect(screen.getByText("Your lectures, uploads and notes are safe. Reload the page to carry on.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reload" })).toBeInTheDocument();
    vi.restoreAllMocks();
  });
});
