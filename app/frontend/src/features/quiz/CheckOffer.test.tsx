import { act, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { setCheckWriting } from "./checks";
import { CheckOffer, OFFER_MS } from "./CheckOffer";

afterEach(() => { setCheckWriting(null); vi.useRealTimers(); });

describe("F3: the check offer", () => {
  it("allows one check at a time: Check is disabled while another is being written", () => {
    render(<CheckOffer title="Dropout" onCheck={vi.fn()} onDismiss={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Check" })).toBeEnabled();
    act(() => setCheckWriting("a:0"));
    expect(screen.getByRole("button", { name: "Check" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Check" })).toHaveAttribute("title", "A check is already being written");
  });

  it("goes away by itself after 60 seconds", () => {
    vi.useFakeTimers();
    const onDismiss = vi.fn();
    render(<CheckOffer title="Dropout" onCheck={vi.fn()} onDismiss={onDismiss} />);
    act(() => { vi.advanceTimersByTime(OFFER_MS - 1); });
    expect(onDismiss).not.toHaveBeenCalled();
    act(() => { vi.advanceTimersByTime(1); });
    expect(onDismiss).toHaveBeenCalledTimes(1);
  });
});
