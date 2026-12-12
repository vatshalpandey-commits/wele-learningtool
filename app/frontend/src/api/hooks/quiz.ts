/** Quiz cards (ADR-0019). */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { Quiz, QuizCard, QuizCardPage, QuizReview } from "@/contracts/_generated";
import { api } from "../client";
import { keys } from "../keys";

export function useCreateQuiz() {
  return useMutation({
    mutationFn: ({ videoId, count, aroundS }: { videoId: string; count: number; aroundS?: number | null }) =>
      api.post<Quiz>(`/videos/${videoId}/quiz`, { count, around_s: aroundS ?? null }),
  });
}

/** One quiz; polled every 2 s while it is being written (no SSE event for quizzes). */
export function useQuiz(quizId: string | null) {
  return useQuery({
    queryKey: keys.quiz(quizId ?? ""), queryFn: () => api.get<Quiz>(`/quizzes/${quizId}`), enabled: !!quizId,
    refetchInterval: (query) => (query.state.data && (query.state.data.status === "completed" || query.state.data.status === "failed") ? false : 2000),
  });
}

export function useQuizCards(filters: { videoId?: string; due?: boolean } = {}) {
  return useQuery({
    queryKey: keys.quizCards(filters),
    queryFn: () => api.get<QuizCardPage>("/quiz/cards", { video_id: filters.videoId, due: filters.due ? "true" : undefined }),
  });
}

export function useReviewCard() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ cardId, result }: { cardId: string; result: QuizReview["result"] }) =>
      api.post<QuizCard>(`/quiz/cards/${cardId}/review`, { result }),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ["quiz-cards"] }),
  });
}

