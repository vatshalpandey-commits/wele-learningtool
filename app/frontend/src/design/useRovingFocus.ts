/**
 * Roving focus: a list is one tab stop and the arrow keys move inside it (AUDIT_AND_UI_BLUEPRINT 1.3 rule 5). Used by
 * `AccordionList` (vertical) and the slide strip's listbox (horizontal, fix H5).
 *
 * The items are the elements under the container that match `selector`. Exactly one of them has `tabindex="0"`: the
 * focused one, else the selected one (`aria-selected="true"`), else the last one that had it, else the first. Items must
 * not set `tabIndex` themselves; the hook writes it.
 */
import { useCallback, useEffect, useLayoutEffect, useRef, type FocusEvent, type KeyboardEvent } from "react";

export const ROVING_ITEM = "data-roving-item";

export function useRovingFocus<T extends HTMLElement>({ orientation, selector = `[${ROVING_ITEM}]` }: {
  orientation: "vertical" | "horizontal";
  selector?: string;
}) {
  const ref = useRef<T>(null);

  const items = useCallback((): HTMLElement[] => Array.from(ref.current?.querySelectorAll<HTMLElement>(selector) ?? []), [selector]);

  const sync = useCallback((preferred?: HTMLElement) => {
    const all = items();
    if (!all.length) return;
    const focused = all.find((el) => el === document.activeElement);
    const current = (preferred && all.includes(preferred) ? preferred : undefined)
      ?? focused
      ?? all.find((el) => el.getAttribute("aria-selected") === "true")
      ?? all.find((el) => el.getAttribute("tabindex") === "0")
      ?? all[0];
    for (const el of all) {
      const value = el === current ? "0" : "-1";
      if (el.getAttribute("tabindex") !== value) el.setAttribute("tabindex", value);
    }
  }, [items]);

  // Keep exactly one tab stop after every render, and when rows are added or removed without a render of the container.
  useLayoutEffect(() => sync());
  useEffect(() => {
    const root = ref.current;
    if (!root || typeof MutationObserver === "undefined") return;
    const observer = new MutationObserver(() => sync());
    observer.observe(root, { childList: true, subtree: true, attributes: true, attributeFilter: ["aria-selected"] });
    return () => observer.disconnect();
  }, [sync]);

  const onKeyDown = useCallback((event: KeyboardEvent<T>) => {
    const all = items();
    const index = all.indexOf(event.target as HTMLElement);
    if (index < 0) return; // a key inside an open row's body, not on an item
    const [back, forward] = orientation === "vertical" ? ["ArrowUp", "ArrowDown"] : ["ArrowLeft", "ArrowRight"];
    let next: number | null = null;
    if (event.key === back) next = Math.max(0, index - 1);
    else if (event.key === forward) next = Math.min(all.length - 1, index + 1);
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = all.length - 1;
    if (next == null) return;
    event.preventDefault();
    const target = all[next];
    sync(target);
    target.focus();
    target.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  }, [items, orientation, sync]);

  const onFocus = useCallback((event: FocusEvent<T>) => {
    if (items().includes(event.target as HTMLElement)) sync(event.target as HTMLElement);
  }, [items, sync]);

  return { ref, onKeyDown, onFocus };
}
