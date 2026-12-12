import { Button } from "@/design";
import { tx } from "@/i18n";


/** The selected text, the moment it starts at, and the segments it covers. */
export interface Picked { text: string; t: number; ids: string[]; x: number; y: number }

/** Explain this, Translate this and Add to notes, above text selected in the transcript (ADR-0018). */
export function SelectionToolbar({ picked, onExplain, onTranslate, onQuote }: {
  picked: Picked;
  onExplain?: () => void;
  onTranslate: () => void;
  onQuote?: () => void;
}) {
  return (
    <div role="toolbar" aria-label={tx("Selected text")} data-testid="selection-popover"
      className="absolute z-20 flex -translate-x-1/2 gap-6 rounded-md border border-ink bg-canvas px-4 py-2" style={{ left: picked.x, top: Math.max(0, picked.y - 52) }}>
      {onExplain ? <Button variant="text" size="sm" onMouseDown={(e) => e.preventDefault()} onClick={onExplain}>{tx("Explain this")}</Button> : null}
      <Button variant="text" size="sm" onMouseDown={(e) => e.preventDefault()} onClick={onTranslate}>{tx("Translate this")}</Button>
      {onQuote ? <Button variant="text" size="sm" onMouseDown={(e) => e.preventDefault()} onClick={onQuote}>{tx("Add to notes")}</Button> : null}
    </div>
  );
}

/** What is selected inside the transcript: its text, the segments it spans and where to put the popover. */
export function pick(container: HTMLElement | null): Picked | null {
  const selection = window.getSelection();
  const text = selection?.toString().replace(/\s+/g, " ").trim() ?? "";
  if (!container || !selection || selection.rangeCount === 0 || text.length < 2) return null;
  const range = selection.getRangeAt(0);
  if (!container.contains(range.commonAncestorContainer)) return null;
  const rows = [...container.querySelectorAll<HTMLElement>("[data-segment-id]")].filter((el) => range.intersectsNode(el));
  if (rows.length === 0) return null;
  const ids = rows.map((el) => el.dataset.segmentId ?? "").filter(Boolean);
  const t = Math.min(...rows.map((el) => Number(el.dataset.start ?? "0")));
  const rect = range.getBoundingClientRect();
  const outer = container.getBoundingClientRect();
  return { text: text.slice(0, 1500), t, ids, x: Math.min(outer.width - 120, Math.max(120, rect.left + rect.width / 2 - outer.left)), y: rect.top - outer.top };
}
