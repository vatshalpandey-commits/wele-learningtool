/**
 * Quiz cards (ADR-0019). "Quiz me" writes cards from the lecture (or from the moment an answer cites); the student answers
 * in their head, shows the answer, and marks "Got it" or "Not yet". Not-yet cards come back the next day on the home
 * screen's Review list; known ones after 3 days, then a week, then they are learned. No streaks, no scores to keep up.
 */
import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { useReviewCard } from "@/api/hooks";
import { Button, EmptyState, Rule } from "@/design";
import type { QuizCard } from "@/contracts/_generated";
import { formatTime, langAttr } from "@/lib/format";
import { tx } from "@/i18n";


/** One card at a time: question, then the answer on request, then Got it or Not yet. */
export function CardDeck({ cards, onPlay, onDone }: { cards: QuizCard[]; onPlay: (card: QuizCard) => void; onDone?: () => void }) {
  const review = useReviewCard();
  const [index, setIndex] = useState(0);
  const [shown, setShown] = useState(false);
  const [known, setKnown] = useState(0);
  const card = cards[index];
  // Keyboard users keep their place: the answer's "Got it" after showing it, the next card's "Show the answer" after marking.
  const showButton = useRef<HTMLButtonElement>(null);
  const gotIt = useRef<HTMLButtonElement>(null);
  const moved = useRef(false);
  useEffect(() => {
    if (!moved.current) return;
    (shown ? gotIt.current : showButton.current)?.focus();
  }, [shown, index]);
  if (!card) {
    return (
      <EmptyState title={tx("You knew {known} of {length}", { known, length: cards.length })}
        text={known < cards.length ? tx("The ones marked Not yet come back tomorrow, on the home screen.") : tx("They come back in 3 days, to keep them fresh.")}
        action={onDone ? <Button onClick={onDone}>{tx("Done")}</Button> : undefined} />
    );
  }
  const mark = (result: "got_it" | "not_yet") => {
    // M10: a failed save is said, and does not hold back the next card.
    review.mutate({ cardId: card.card_id, result }, { onError: () => toast.error(tx("That card's result was not saved. It will come back in today's review.")) });
    if (result === "got_it") setKnown((n) => n + 1);
    setShown(false);
    setIndex((i) => i + 1);
  };
  return (
    <div className="flex flex-col gap-6" data-testid="quiz-deck">
      <div className="flex flex-col gap-6" data-testid="quiz-card" data-card={card.card_id}>
        <p className="t-eyebrow tabular" aria-live="polite">{tx("Card {n} of {total}", { n: index + 1, total: cards.length })}</p>
        <p className="t-title" lang={langAttr(card.language)}>{card.question}</p>
        {shown ? (
          <div className="flex flex-col gap-6">
            <Rule />
            <p className="t-body text-ink" lang={langAttr(card.language)} data-testid="quiz-answer">{card.answer}</p>
          </div>
        ) : (
          <Button ref={showButton} variant="secondary" className="self-start" onClick={() => { moved.current = true; setShown(true); }}>{tx("Show the answer")}</Button>
        )}
      </div>
      {shown ? (
        <div className="flex flex-wrap gap-4">
          <Button ref={gotIt} onClick={() => mark("got_it")}>{tx("Got it")}</Button>
          <Button variant="secondary" onClick={() => mark("not_yet")}>{tx("Not yet")}</Button>
        </div>
      ) : null}
      <Button variant="text" size="sm" className="self-start" onClick={() => onPlay(card)}>
        {tx("Play the moment at")}{" "}<span className="tabular">{formatTime(card.citation.start)}</span>
        {card.video_title ? <span lang="en"> · {card.video_title}</span> : null}
      </Button>
    </div>
  );
}
