import { render } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useLectureKeys } from "./useLectureKeys";

function Harness({ handle }: { handle: (key: string) => boolean }) {
  useLectureKeys({ leave: (key) => handle(key) });
  return null;
}

afterEach(() => document.body.querySelectorAll("[data-test-dialog]").forEach((el) => el.remove()));

describe("M17: a dialog on top of the lecture", () => {
  it("keeps the lecture's keys away while it is open", () => {
    const handle = vi.fn(() => true);
    render(<Harness handle={handle} />);
    const dialog = Object.assign(document.createElement("div"), { role: "dialog" });
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("data-state", "open");
    dialog.setAttribute("data-test-dialog", "");
    document.body.append(dialog);
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    expect(handle).not.toHaveBeenCalled();

    dialog.setAttribute("data-state", "closed");
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    expect(handle).toHaveBeenCalledWith("Escape");
  });
});
