import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, SIGNED_OUT_EVENT, api } from "@/api/client";
import { SignedOut } from "./SignedOut";

afterEach(() => vi.unstubAllGlobals());

describe("signed out (ADR-0017)", () => {
  it("tells the shell when the API answers 401, and still raises the error", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ error: { code: "E_UNAUTHORIZED", message: "Not signed in", details: {} } }), { status: 401, headers: { "content-type": "application/json" } })));
    const heard = vi.fn();
    window.addEventListener(SIGNED_OUT_EVENT, heard);
    await expect(api.get("/videos")).rejects.toMatchObject({ status: 401, code: "E_UNAUTHORIZED" } satisfies Partial<ApiError>);
    expect(heard).toHaveBeenCalledTimes(1);
    window.removeEventListener(SIGNED_OUT_EVENT, heard);
  });

  it("does not fire for other errors", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ error: { code: "E_NOT_FOUND", message: "No video", details: {} } }), { status: 404, headers: { "content-type": "application/json" } })));
    const heard = vi.fn();
    window.addEventListener(SIGNED_OUT_EVENT, heard);
    await expect(api.get("/videos/x")).rejects.toMatchObject({ status: 404 });
    expect(heard).not.toHaveBeenCalled();
    window.removeEventListener(SIGNED_OUT_EVENT, heard);
  });

  it("says how to sign in, with no password field", () => {
    const { container } = render(<SignedOut />);
    expect(screen.getByRole("heading", { level: 1, name: "This browser is not signed in." })).toBeInTheDocument();
    expect(screen.getByText("Open WeLe")).toBeInTheDocument();
    expect(screen.getByText("wele open")).toBeInTheDocument();
    expect(container.querySelector("input")).toBeNull();
  });
});
