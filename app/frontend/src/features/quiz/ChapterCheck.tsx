import { Loader2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useCreateQuiz, useQuiz } from "@/api/hooks";
import type { QuizCard } from "@/contracts/_generated";
import { Button, Details, Notice } from "@/design";
import { explain, messageFor } from "@/lib/messages";
import { CardDeck } from "./CardDeck";
import { CHECK_SIZE, setCheckWriting } from "./checks";
import { tx } from "@/i18n";

/**
 * "Check yourself" for one chapter (AUDIT_AND_UI_BLUEPRINT F3): two questions about the middle of the chapter, written by
 * the existing quiz endpoint, then the deck inline. While it is written no other check can start. Leaving the lecture
 * loses nothing: the cards exist and come back in Review when they are due.
 */
export function ChapterCheck({ videoId, chapter, onPlay }: {
  videoId: string; chapter: { start: number; end: number }; onPlay: (card: QuizCard) => void;
}) {
  const create = useCreateQuiz();
  const [quizId, setQuizId] = useState<string | null>(null);
  const quiz = useQuiz(quizId);
  const id = `${videoId}:${Math.round(chapter.start)}`;
  const started = useRef(false);
  const start = () => {
    setQuizId(null);
    setCheckWriting(id);
    create.mutate({ videoId, count: CHECK_SIZE, aroundS: (chapter.start + chapter.end) / 2 }, {
      onSuccess: (q) => setQuizId(q.quiz_id),
      onError: () => setCheckWriting(null),
    });
  };
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    start();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const status = quiz.data?.status;
  useEffect(() => {
    if (status === "completed" || status === "failed") setCheckWriting(null);
  }, [status]);
  useEffect(() => () => setCheckWriting(null), []);

  const failure = create.error ? explain(create.error) : status === "failed" ? { message: messageFor(quiz.data?.error?.code, quiz.data?.error?.message), code: quiz.data?.error?.code ?? null } : null;
  if (failure) {
    return (
      <Notice tone="danger" action={<Button variant="text" size="sm" onClick={start}>{tx("Try again")}</Button>}>
        <p>{failure.message}</p>
        <Details code={failure.code} />
      </Notice>
    );
  }
  if (status === "completed" && quiz.data) return <div data-testid="chapter-check"><CardDeck cards={quiz.data.cards} onPlay={onPlay} /></div>;
  return (
    <p className="t-small flex items-center gap-2" role="status" data-testid="chapter-check">
      <Loader2 className="size-4 motion-safe:animate-spin" aria-hidden /> {tx("Writing {count} questions. About half a minute.", { count: CHECK_SIZE })}
    </p>
  );
}
