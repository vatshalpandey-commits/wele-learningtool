import { useCallback, useEffect, useMemo, useRef, useSyncExternalStore } from "react";
import { readPlaybackRate, writePref } from "@/lib/prefs";
import { clampTime } from "./sync";
import { createStore, createTimeStore, type Store, type TimeStore } from "./timeStore";

/** What the transport shows. It changes on play, pause, volume and speed, never on a time tick. */
export interface PlayerState {
  duration: number;
  playing: boolean;
  volume: number;
  muted: boolean;
  /** Playback speed (1 is normal). Remembered between lectures. */
  rate: number;
}

/**
 * The commands of the native `<video>` (H1). The object is the same for the whole lecture: nothing that holds it re-renders
 * when the time moves. Read the time with `usePlayerTime` or `usePlayerTimeSelector`, the state with `usePlayerState`, and
 * `getTime()` in event handlers.
 */
export interface PlayerApi {
  videoRef: React.RefObject<HTMLVideoElement | null>;
  store: TimeStore;
  state: Store<PlayerState>;
  /** Seek to `t` seconds (clamped into the video). The playing or paused state is kept (PLAYER_WORKSPACE rule 3). */
  seek: (t: number) => void;
  toggle: () => void;
  skip: (delta: number) => void;
  setRate: (rate: number) => void;
  setVolume: (v: number) => void;
  toggleMute: () => void;
  fullscreen: () => void;
  getTime: () => number;
}

export function usePlayer(initialDuration: number | null, startAt: number | null, mounted = true): PlayerApi {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const store = useMemo(() => createTimeStore(startAt ?? 0), []); // eslint-disable-line react-hooks/exhaustive-deps
  const state = useMemo(() => createStore<PlayerState>({ duration: initialDuration ?? 0, playing: false, volume: 1, muted: false, rate: readPlaybackRate() }), []); // eslint-disable-line react-hooks/exhaustive-deps
  const pending = useRef<number | null>(startAt);
  const patch = useCallback((next: Partial<PlayerState>) => {
    const old = state.get();
    if ((Object.keys(next) as (keyof PlayerState)[]).some((k) => next[k] !== old[k])) state.set({ ...old, ...next });
  }, [state]);

  // The API knows the duration before the media has loaded (it arrives with the video's details).
  useEffect(() => {
    if (initialDuration && !state.get().duration) patch({ duration: initialDuration });
  }, [initialDuration, patch, state]);

  // The <video> only exists once the video is Ready, so the listeners are attached when `mounted` turns true.
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !mounted) return;
    const onTime = () => store.set(video.currentTime);
    const onMeta = () => {
      if (Number.isFinite(video.duration)) patch({ duration: video.duration });
      video.playbackRate = readPlaybackRate(); // the browser resets the speed whenever a video loads
      if (pending.current !== null) { // deep link: ?t= takes effect when the page loads
        video.currentTime = clampTime(pending.current, video.duration);
        store.set(video.currentTime);
        pending.current = null;
      }
    };
    const onPlay = () => patch({ playing: true });
    const onPause = () => patch({ playing: false });
    const onVolume = () => patch({ volume: video.volume, muted: video.muted });
    video.addEventListener("timeupdate", onTime);
    video.addEventListener("seeked", onTime);
    video.addEventListener("loadedmetadata", onMeta);
    video.addEventListener("durationchange", onMeta);
    video.addEventListener("play", onPlay);
    video.addEventListener("pause", onPause);
    video.addEventListener("volumechange", onVolume);
    if (video.readyState >= 1) onMeta();
    return () => {
      video.removeEventListener("timeupdate", onTime);
      video.removeEventListener("seeked", onTime);
      video.removeEventListener("loadedmetadata", onMeta);
      video.removeEventListener("durationchange", onMeta);
      video.removeEventListener("play", onPlay);
      video.removeEventListener("pause", onPause);
      video.removeEventListener("volumechange", onVolume);
    };
  }, [mounted, patch, store]);

  const seek = useCallback((t: number) => {
    const video = videoRef.current;
    const target = clampTime(t, state.get().duration || null);
    if (video) video.currentTime = target;
    store.set(target);
  }, [state, store]);

  const toggle = useCallback(() => {
    const video = videoRef.current;
    if (!video) return;
    if (video.paused) void video.play().catch(() => undefined);
    else video.pause();
  }, []);

  const skip = useCallback((delta: number) => seek((videoRef.current?.currentTime ?? store.get()) + delta), [seek, store]);
  const setRate = useCallback((value: number) => {
    if (videoRef.current) videoRef.current.playbackRate = value;
    patch({ rate: value });
    writePref("playback_rate", value);
  }, [patch]);
  const setVolume = useCallback((v: number) => { if (videoRef.current) { videoRef.current.volume = v; videoRef.current.muted = v === 0; } }, []);
  const toggleMute = useCallback(() => { if (videoRef.current) videoRef.current.muted = !videoRef.current.muted; }, []);
  const fullscreen = useCallback(() => {
    const el = videoRef.current?.closest<HTMLElement>("[data-stage]") ?? videoRef.current?.parentElement; // M8: the stage, with its controls
    if (document.fullscreenElement) void document.exitFullscreen();
    else void el?.requestFullscreen?.();
  }, []);
  const getTime = useCallback(() => videoRef.current?.currentTime ?? store.get(), [store]);

  return useMemo<PlayerApi>(
    () => ({ videoRef, store, state, seek, toggle, skip, setRate, setVolume, toggleMute, fullscreen, getTime }),
    [store, state, seek, toggle, skip, setRate, setVolume, toggleMute, fullscreen, getTime],
  );
}

/** The time, re-rendering on every tick: for the clock and the seek bar only. */
export function usePlayerTime(player: Pick<PlayerApi, "store">): number {
  return useSyncExternalStore(player.store.subscribe, player.store.get);
}

/** Something derived from the time (the active segment, chapter or slide), re-rendering only when it changes (`Object.is`). */
export function usePlayerTimeSelector<T>(player: Pick<PlayerApi, "store">, select: (t: number) => T): T {
  const selectRef = useRef(select);
  selectRef.current = select;
  const cache = useRef<{ t: number; value: T } | null>(null);
  const read = useCallback(() => {
    const t = player.store.get();
    const value = selectRef.current(t);
    if (cache.current && Object.is(cache.current.value, value)) return cache.current.value;
    cache.current = { t, value };
    return value;
  }, [player.store]);
  return useSyncExternalStore(player.store.subscribe, read);
}

/** Duration, playing, volume, muted and speed: for the transport. */
export function usePlayerState(player: Pick<PlayerApi, "state">): PlayerState {
  return useSyncExternalStore(player.state.subscribe, player.state.get);
}
