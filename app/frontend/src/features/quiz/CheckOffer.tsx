import { useEffect } from "react";
import { Button } from "@/design";
import { CHECK_SIZE, useCheckWriting } from "./checks";
import { tx } from "@/i18n";

/** How long the offer stays (F3). */
export const OFFER_MS = 60_000;

/**
 * The offer after a chapter is finished by watching (AUDIT_AND_UI_BLUEPRINT F3): one line under the seek bar. It never
 * pauses the video and never takes focus; it is announced once. "Not now", 60 seconds, or starting the check remove it;
 * the next finished chapter replaces it.
 */
export function CheckOffer({ title, onCheck, onDismiss }: { title: string; onCheck: () => void; onDismiss: () => void }) {
  const writing = useCheckWriting();
  useEffect(() => {
    const id = window.setTimeout(onDismiss, OFFER_MS);
    return () => window.clearTimeout(id);
  }, [title, onDismiss]);
  return (
    <div className="t-small mt-2 flex flex-wrap items-center gap-x-6 gap-y-2" data-testid="check-offer">
      <p role="status" className="text-ink">{tx("Finished \"{title}\". Check yourself with {count} questions.", { title, count: CHECK_SIZE })}</p>
      <Button variant="text" size="sm" onClick={onCheck} disabled={!!writing} title={writing ? tx("A check is already being written") : undefined}>{tx("Check")}</Button>
      <Button variant="text" size="sm" onClick={onDismiss}>{tx("Not now")}</Button>
    </div>
  );
}
