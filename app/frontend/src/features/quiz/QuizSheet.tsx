import { Loader2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useCreateQuiz, useQuiz } from "@/api/hooks";
import { Details, Notice, Sheet, SheetContent } from "@/design";
import type { QuizCard } from "@/contracts/_generated";
import { formatTime } from "@/lib/format";
import { explain, messageFor } from "@/lib/messages";

import { CardDeck } from "./CardDeck";
import { tx } from "@/i18n";

const QUIZ_SIZE = 5;

/** "Quiz me" on a lecture: writes the cards, waits for them, then shows the deck. */
export function QuizSheet({ videoId, request, onClose, onPlay }: {
  videoId: string; request: { nonce: number; aroundS: number | null } | null; onClose: () => void; onPlay: (card: QuizCard) => void;
}) {
  const create = useCreateQuiz();
  const [quizId, setQuizId] = useState<string | null>(null);
  const quiz = useQuiz(quizId);
  const asked = useRef(0);
  useEffect(() => {
    if (!request || request.nonce === asked.current) return;
    asked.current = request.nonce;
    setQuizId(null);
    create.mutate({ videoId, count: QUIZ_SIZE, aroundS: request.aroundS }, { onSuccess: (q) => setQuizId(q.quiz_id) });
  }, [request]); // eslint-disable-line react-hooks/exhaustive-deps
  const status = quiz.data?.status ?? (create.isPending ? "queued" : undefined);
  const failure = create.error ? explain(create.error) : quiz.data?.status === "failed" ? { message: messageFor(quiz.data.error?.code, quiz.data.error?.message), code: quiz.data.error?.code ?? null } : null;
  return (
    <Sheet open={!!request} onOpenChange={(open) => { if (!open) onClose(); }}>
      <SheetContent title={request?.aroundS != null ? tx("Quiz on the moment at {time}", { time: formatTime(request.aroundS) }) : tx("Quiz on this lecture")}
        description={tx("Answer in your head, then check.")}>
        <div data-testid="quiz-sheet">
          {failure ? (
            <Notice tone="danger">
              <p>{failure.message}</p>
              <Details code={failure.code} />
            </Notice>
          ) : status === "completed" && quiz.data ? (
            <CardDeck cards={quiz.data.cards} onPlay={onPlay} onDone={onClose} />
          ) : status ? (
            <p className="t-small flex items-center gap-2" role="status">
              <Loader2 className="size-4 motion-safe:animate-spin" aria-hidden /> {tx("Writing {count} questions from the lecture. This takes about half a minute.", { count: QUIZ_SIZE })}
            </p>
          ) : null}
        </div>
      </SheetContent>
    </Sheet>
  );
}

