import { describe, expect, it } from "vitest";
import { shortcutAllowed } from "./prefs";

describe("the shortcut setting (WCAG 2.1.4)", () => {
  const key = (init: KeyboardEventInit) => new KeyboardEvent("keydown", { key: "m", ...init });

  it("lets single keys through only in the mode the user chose", () => {
    expect(shortcutAllowed(key({}), "on")).toBe(true);
    expect(shortcutAllowed(key({ altKey: true }), "on")).toBe(false);
    expect(shortcutAllowed(key({}), "with_alt")).toBe(false);
    expect(shortcutAllowed(key({ altKey: true }), "with_alt")).toBe(true);
    expect(shortcutAllowed(key({}), "off")).toBe(false);
    expect(shortcutAllowed(key({ ctrlKey: true }), "on")).toBe(false);
  });
});
