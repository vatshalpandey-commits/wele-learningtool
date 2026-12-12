import { useState } from "react";
import { useQuizCards } from "@/api/hooks";
import type { QuizCard } from "@/contracts/_generated";
import { Button, Rule, Sheet, SheetContent } from "@/design";
import { CardDeck } from "./CardDeck";
import { tx } from "@/i18n";

/**
 * Review (ADR-0019; AUDIT_AND_UI_BLUEPRINT 6.1, 6.10): the cards due today, from every lecture, on Learn. One line with
 * "Start review", which opens the deck in a sheet. Shown only when some cards are due.
 */
export function ReviewSection({ onPlay }: { onPlay: (card: QuizCard) => void }) {
  const due = useQuizCards({ due: true });
  const [open, setOpen] = useState(false);
  const cards = due.data?.items ?? [];
  const [deck, setDeck] = useState<QuizCard[]>([]);
  if (cards.length === 0 && !open) return null;
  return (
    <section aria-labelledby="review" data-testid="review-list">
      <Rule strong />
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2 py-6">
        <h2 id="review" className="t-eyebrow">{tx("Review")}</h2>
        <p className="t-body">{cards.length === 1 ? "1 card is due" : `${cards.length} cards are due`}</p>
        <Button variant="text" className="ml-auto" onClick={() => { setDeck(cards); setOpen(true); }}>{tx("Start review")}</Button>
      </div>
      <Sheet open={open} onOpenChange={setOpen}>
        <SheetContent title={tx("Review")} description={tx("Cards you marked Not yet, and ones due again.")}>
          <CardDeck cards={deck} onPlay={(c) => { setOpen(false); onPlay(c); }} onDone={() => setOpen(false)} />
        </SheetContent>
      </Sheet>
    </section>
  );
}
