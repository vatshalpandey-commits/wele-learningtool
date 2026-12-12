/** Questions and answers, voice questions, and stopping an answer (REST_API, ADR-0020). */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { QaTurn, QaTurnCreate, QaTurnPage, SingleLanguage, VoiceQuestionResult } from "@/contracts/_generated";
import { api, request } from "../client";
import { keys } from "../keys";

export function useTurns(scope: "video" | "library", videoId?: string) {
  return useQuery({
    queryKey: [...keys.turns(scope), videoId ?? ""],
    queryFn: () => api.get<QaTurnPage>("/qa/turns", { scope, video_id: videoId, limit: 20 }),
  });
}

export function useAskQuestion() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: QaTurnCreate) => api.post<QaTurn>("/qa/turns", body),
    onSuccess: (turn) => qc.setQueryData(keys.turn(turn.turn_id), turn),
  });
}

export function useTurn(turnId: string | null) {
  return useQuery({
    queryKey: keys.turn(turnId ?? ""), queryFn: () => api.get<QaTurn>(`/qa/turns/${turnId}`), enabled: !!turnId, staleTime: Infinity,
  });
}

/** The detected language's probability comes in a response header (the result schema has no field for it); null when the pin chose. */
export const LANGUAGE_PROBABILITY_HEADER = "x-wele-language-probability";

export async function transcribeVoice(clip: Blob, pin: SingleLanguage | null): Promise<{ result: VoiceQuestionResult; probability: number | null }> {
  const form = new FormData();
  form.append("audio", clip, clip.type.includes("wav") ? "question.wav" : "question.webm");
  if (pin) form.append("language_pin", pin);
  const { data, headers } = await request<VoiceQuestionResult>("POST", "/voice-questions", { raw: form });
  const header = headers.get(LANGUAGE_PROBABILITY_HEADER);
  return { result: data, probability: header === null || header === "" ? null : Number(header) };
}

export function useCancelTurn() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (turnId: string) => api.post<QaTurn>(`/qa/turns/${turnId}/cancel`),
    onSuccess: (turn) => qc.setQueryData(keys.turn(turn.turn_id), turn),
  });
}
