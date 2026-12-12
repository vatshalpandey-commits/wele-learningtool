/**
 * A tiny external store (H1): the playback time and the player's state live here, outside React state, so a time tick
 * re-renders only the components that subscribe to it (`usePlayerTime`, `usePlayerTimeSelector`, `usePlayerState`).
 */
export interface Store<T> {
  get(): T;
  set(value: T): void;
  subscribe(listener: () => void): () => void;
}

export function createStore<T>(initial: T): Store<T> {
  let value = initial;
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set(next) {
      if (Object.is(next, value)) return;
      value = next;
      for (const listener of [...listeners]) listener();
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}

/** The current playback time, in seconds. */
export type TimeStore = Store<number>;

export function createTimeStore(initial = 0): TimeStore {
  return createStore(initial);
}
