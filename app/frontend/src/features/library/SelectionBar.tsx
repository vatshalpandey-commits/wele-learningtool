import { Button } from "@/design";
import { tx } from "@/i18n";

/**
 * While lectures are being selected (AUDIT_AND_UI_BLUEPRINT 6.1): sticky at the bottom of the window, canvas fill, a 1.5 px
 * rule above it. How many, and what can be done with them.
 */
export function SelectionBar({ count, shareable, sharing, deleting, onShare, onDelete, onStop }: {
  count: number;
  /** How many of the selected lectures are ready, and so can be shared. */
  shareable: number;
  sharing: boolean;
  deleting?: boolean;
  onShare: () => void;
  onDelete: () => void;
  onStop: () => void;
}) {
  return (
    <div className="sticky bottom-0 z-20 border-t-[1.5px] border-rule-strong bg-canvas py-4" role="toolbar" aria-label={tx("Selected lectures")} data-testid="selection-bar">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
        <p className="t-small text-ink" aria-live="polite">{count === 0 ? tx("Choose lectures to share or delete") : tx("{count} selected", { count })}</p>
        <div className="ml-auto flex flex-wrap items-center gap-4">
          <Button variant="secondary" size="sm" busy={sharing} disabled={shareable === 0} onClick={onShare}>{tx("Share")}{shareable ? ` ${shareable}` : ""}</Button>
          <Button variant="danger" size="sm" busy={deleting} disabled={count === 0} onClick={onDelete}>{tx("Delete")}</Button>
          <Button variant="text" size="sm" onClick={onStop}>{tx("Done")}</Button>
        </div>
      </div>
    </div>
  );
}
