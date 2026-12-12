import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import type { VideoSummary } from "@/contracts/_generated";
import { AskBox } from "./AskBox";

const videos = [{ video_id: "v1", title: "Gradient descent", status: "ready", chapters_ready: false }] as VideoSummary[];

function renderBox() {
  return render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter><AskBox videos={videos} anyReady onAsk={vi.fn()} onHistory={vi.fn()} /><button type="button">Elsewhere</button></MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("M12: the ask box's suggestions", () => {
  it("aria-controls names a list that exists, open or closed", () => {
    renderBox();
    const box = screen.getByRole("combobox");
    const list = document.getElementById(box.getAttribute("aria-controls") ?? "");
    expect(list).not.toBeNull();
    expect(list).toHaveAttribute("role", "listbox");
    expect(list).not.toBeVisible();
  });

  it("stays open while focus moves inside the form, and closes at once when it leaves", async () => {
    renderBox();
    const box = screen.getByRole("combobox");
    await userEvent.type(box, "grad");
    expect(screen.getByRole("listbox")).toBeVisible();
    fireEvent.blur(box, { relatedTarget: screen.getByRole("button", { name: "Ask" }) });
    expect(screen.getByRole("listbox")).toBeVisible();
    fireEvent.blur(box, { relatedTarget: screen.getByRole("button", { name: "Elsewhere" }) });
    expect(screen.getByRole("listbox", { hidden: true })).not.toBeVisible();
  });
});

describe("Layout shift on Learn (ADR-0018 P-8 budget)", () => {
  const box = (props: { anyReady: boolean; loading?: boolean }) => render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter><AskBox videos={[]} onAsk={vi.fn()} onHistory={vi.fn()} {...props} /></MemoryRouter>
    </QueryClientProvider>,
  );

  it("does not show the no-lectures hint while the lectures are still loading", () => {
    box({ anyReady: false, loading: true });
    expect(screen.queryByText("Add a lecture first, then ask it anything")).toBeNull();
  });

  it("shows it once the library has loaded with nothing ready", () => {
    box({ anyReady: false, loading: false });
    expect(screen.getByText("Add a lecture first, then ask it anything")).toBeInTheDocument();
  });
});
