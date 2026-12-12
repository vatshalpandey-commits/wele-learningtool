/** Storage (I12). */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { Job, ReclaimRequest, ReclaimSuggestion, StorageSummary } from "@/contracts/_generated";
import { api } from "../client";
import { keys } from "../keys";

export function useStorage() {
  return useQuery({ queryKey: keys.storage, queryFn: () => api.get<StorageSummary>("/storage") });
}

export function useReclaimSuggestions() {
  return useQuery({ queryKey: keys.reclaimSuggestions, queryFn: () => api.get<ReclaimSuggestion[]>("/storage/reclaim-suggestions") });
}

/** Starts a reclaim job; the SSE hub refreshes the numbers when it finishes. */
export function useReclaim() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: ReclaimRequest) => api.post<Job>("/storage/reclaim", body),
    onSettled: () => void qc.invalidateQueries({ queryKey: keys.jobs }),
  });
}
