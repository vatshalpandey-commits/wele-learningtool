import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { Footer } from "@/shell/Footer";
import { TopBar } from "@/shell/TopBar";

function bar(path = "/", props: Partial<React.ComponentProps<typeof TopBar>> = {}) {
  const onAdd = vi.fn();
  render(<MemoryRouter initialEntries={[path]}><TopBar active={0} onAdd={onAdd} {...props} /></MemoryRouter>);
  return { onAdd };
}

describe("TopBar", () => {
  it("has the wordmark and five text links in nav Main, the current one marked", () => {
    bar("/storage");
    expect(screen.getByRole("link", { name: "WeLe" })).toHaveAttribute("href", "/");
    const nav = screen.getByRole("navigation", { name: "Main" });
    const links = within(nav).getAllByRole("link");
    expect(links.map((l) => l.textContent)).toEqual(["Learn", "Activity", "Share", "Storage", "Settings"]);
    expect(within(nav).getByRole("link", { name: "Storage" })).toHaveAttribute("aria-current", "page");
    expect(within(nav).getByRole("link", { name: "Learn" })).not.toHaveAttribute("aria-current");
    expect(within(nav).getAllByTestId("nav-current-dot")).toHaveLength(1);
    expect(nav.querySelector("svg")).toBeNull(); // no icon beside a nav link (5.5)
  });

  it("shows the work in progress after Activity", () => {
    bar("/", { active: 2 });
    const activity = within(screen.getByRole("navigation", { name: "Main" })).getByRole("link", { name: "Activity, 2 in progress" });
    expect(activity).toHaveTextContent("Activity2");
  });

  it("opens Add lectures", async () => {
    const { onAdd } = bar();
    await userEvent.click(screen.getByRole("button", { name: "Add lectures" }));
    expect(onAdd).toHaveBeenCalledOnce();
  });

  it("opens the links in a sheet from Menu, as hairline rows", async () => {
    bar("/jobs", { active: 1 });
    await userEvent.click(screen.getByRole("button", { name: "Menu" }));
    const sheet = screen.getByRole("dialog", { name: "Menu" });
    const links = within(sheet).getAllByRole("link");
    expect(links).toHaveLength(5);
    expect(within(sheet).getByRole("link", { name: "Activity, 1 in progress" })).toHaveAttribute("aria-current", "page");
    await userEvent.click(within(sheet).getByRole("link", { name: "Share" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("shows only the wordmark on Set up", () => {
    bar("/setup", { minimal: true });
    expect(screen.getByRole("link", { name: "WeLe" })).toBeInTheDocument();
    expect(screen.queryByRole("navigation")).not.toBeInTheDocument();
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });
});

describe("Footer", () => {
  it("says where the data stays and opens the shortcuts", async () => {
    const onShortcuts = vi.fn();
    render(<Footer onShortcuts={onShortcuts} />);
    expect(screen.getByRole("contentinfo")).toHaveTextContent("Your lectures, questions and notes stay on this computer.");
    await userEvent.click(screen.getByRole("button", { name: "Keyboard shortcuts" }));
    expect(onShortcuts).toHaveBeenCalledOnce();
  });
});
