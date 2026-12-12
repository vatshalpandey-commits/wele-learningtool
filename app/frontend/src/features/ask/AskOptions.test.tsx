import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it } from "vitest";
import type { LanguagePin } from "@/lib/prefs";
import { AskOptions, type AskScope } from "./AskOptions";

function Harness() {
  const [scope, setScope] = useState<AskScope>("video");
  const [pin, setPin] = useState<LanguagePin>("auto");
  const [deep, setDeep] = useState(false);
  return <AskOptions showScope scope={scope} defaultScope="video" onScope={setScope} pin={pin} onPin={setPin} deep={deep} onDeep={setDeep} />;
}

describe("M13: the question's options are behind one button", () => {
  it("is closed by default, opens in place, and says how many differ from their default", async () => {
    render(<Harness />);
    const options = screen.getByRole("button", { name: "Options" });
    expect(options).toHaveAttribute("aria-expanded", "false");
    expect(screen.getByTestId("ask-options")).not.toBeVisible();

    await userEvent.click(options);
    expect(options).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("combobox", { name: "Scope" })).toBeVisible();

    await userEvent.click(screen.getByRole("switch", { name: "Deep mode" }));
    expect(screen.getByRole("button", { name: "Options · 1 changed" })).toBeInTheDocument();
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Scope" }), "library");
    expect(screen.getByRole("button", { name: "Options · 2 changed" })).toBeInTheDocument();
  });
});
