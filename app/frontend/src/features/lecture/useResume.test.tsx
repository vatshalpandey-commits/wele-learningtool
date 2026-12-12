import { act, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { isDone, readProgress } from "@/lib/store/progress";
import { usePlayer } from "./player/usePlayer";
import { useResume } from "./useResume";

function Harness({ show }: { show: boolean }) {
  const player = usePlayer(120, null);
  useResume("v1", player, true);
  return show ? <video ref={player.videoRef} data-testid="v" /> : null;
}

/** A <video> whose time we set, playing, with a duration of 120 s. */
function rig() {
  const { rerender, unmount } = render(<Harness show />);
  const video = screen.getByTestId("v") as HTMLVideoElement;
  let time = 0;
  Object.defineProperty(video, "currentTime", { get: () => time, set: (v: number) => { time = v; }, configurable: true });
  Object.defineProperty(video, "duration", { get: () => 120, configurable: true });
  act(() => { video.dispatchEvent(new Event("loadedmetadata")); video.dispatchEvent(new Event("play")); });
  const tick = (t: number) => act(() => { time = t; video.dispatchEvent(new Event("timeupdate")); });
  return { tick, rerender, unmount };
}

beforeEach(() => window.localStorage.clear());

describe("F2: watching marks chapters, a seek does not", () => {
  const chapter = { start: 0, end: 60 };

  it("marks a chapter done after 90 % of it is watched, and keeps it after a reload", () => {
    const { tick, unmount } = rig();
    for (let t = 0.25; t <= 55; t += 0.25) tick(t);
    unmount(); // leaving the lecture writes what was watched
    const stored = readProgress("v1", 120);
    expect(isDone(stored, chapter)).toBe(true);
    expect(isDone(stored, { start: 60, end: 120 })).toBe(false);
  });

  it("does not count a jump as watching", () => {
    const { tick, unmount } = rig();
    tick(1);
    tick(58); // a seek to the end of the chapter
    for (let t = 58.25; t <= 60; t += 0.25) tick(t);
    unmount();
    expect(isDone(readProgress("v1", 120), chapter)).toBe(false);
  });
});
