/** The page footer (AUDIT_AND_UI_BLUEPRINT 5.6.9): the privacy line and the shortcuts link. Not on the lecture screen. */
import { Button, Rule } from "@/design";
import { tx } from "@/i18n";

export function Footer({ onShortcuts }: { onShortcuts: () => void }) {
  return (
    <footer className="page" data-testid="page-footer">
      <Rule />
      <div className="flex flex-wrap items-center justify-between gap-4 pt-8 pb-12">
        <p className="t-small">{tx("Your lectures, questions and notes stay on this computer.")}</p>
        <Button variant="text" size="sm" onClick={onShortcuts}>{tx("Keyboard shortcuts")}</Button>
      </div>
    </footer>
  );
}
