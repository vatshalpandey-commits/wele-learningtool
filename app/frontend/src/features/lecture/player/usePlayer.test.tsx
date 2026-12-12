import { act, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { usePlayer } from "./usePlayer";

describe("H1: the player does not change on every time tick", () => {
  it("returns the same object across ticks", () => {
    const seen = new Set<unknown>();
    function Harness() {
      const player = usePlayer(100, null);
      seen.add(player);
      return <video ref={player.videoRef} data-testid="v" />;
    }
    render(<Harness />);
    const video = screen.getByTestId("v") as HTMLVideoElement;
    let time = 0;
    Object.defineProperty(video, "currentTime", { get: () => time, set: (v: number) => { time = v; }, configurable: true });
    const before = seen.size;
    for (let i = 1; i <= 3; i++) act(() => { time = i; video.dispatchEvent(new Event("timeupdate")); });
    expect(seen.size).toBe(before);
  });
});
