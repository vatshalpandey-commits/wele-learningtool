/**
 * Questions handed to the question panel from elsewhere on the screen: the home screen's ask box, "Explain this" on
 * selected transcript text, "Look closer" on a slide (H2). A request is taken out of the queue when the panel asks it, so
 * a panel that unmounts and mounts again (the sheet closed and opened, a tab switched) never asks it a second time.
 */
export type AskRequest =
  | { kind: "text"; text: string; atS?: number }
  | { kind: "look"; frameId: string; atS: number };

export interface AskRequests {
  push(request: AskRequest): void;
  /** The oldest request not asked yet, removed from the queue. */
  take(): AskRequest | undefined;
  subscribe(listener: () => void): () => void;
}

export function createAskRequests(): AskRequests {
  const queue: AskRequest[] = [];
  const listeners = new Set<() => void>();
  return {
    push(request) {
      queue.push(request);
      for (const listener of [...listeners]) listener();
    },
    take: () => queue.shift(),
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}
