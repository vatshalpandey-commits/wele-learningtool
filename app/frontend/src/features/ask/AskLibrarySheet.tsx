import type { Citation } from "@/contracts/_generated";
import { Eyebrow, Sheet, SheetContent } from "@/design";
import { QuestionPanel } from "./QuestionPanel";
import type { AskRequests } from "./requests";
import { tx } from "@/i18n";

/**
 * "Ask across your lectures" (AUDIT_AND_UI_BLUEPRINT 6.10): a sheet with the library question panel. Its citation chips name
 * their lecture. A question handed over through `requests` (the home screen's hero box) is asked once (H2).
 */
export function AskLibrarySheet({ open, onOpenChange, requests, onCitation }: {
  open: boolean; onOpenChange: (open: boolean) => void; requests: AskRequests; onCitation: (citation: Citation) => void;
}) {
  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent title={tx("Ask across your lectures")} description={tx("Answers name the lecture and the moment.")}>
        <Eyebrow>{tx("Ask your lectures")}</Eyebrow>
        <div className="mt-6 flex min-h-0 flex-1 flex-col">
          <QuestionPanel lockedToLibrary requests={requests} handlers={{ onCitation }} />
        </div>
      </SheetContent>
    </Sheet>
  );
}
