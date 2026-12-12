/** The first-run wizard (I21) and the health check. */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { ModelSetupRequest, SetupStatus, Health, Job } from "@/contracts/_generated";
import { api } from "../client";
import { keys } from "../keys";

/** The first-run state. The server caches it for a few seconds; it runs every `wele doctor` check. */
export function useSetupStatus(enabled = true) {
  return useQuery({ queryKey: keys.setupStatus, queryFn: () => api.get<SetupStatus>("/setup/status"), enabled, staleTime: 15_000 });
}

/** Starts the model download. The token goes in this one request body and nowhere else. */
export function useStartModelSetup() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: ModelSetupRequest) => api.post<Job>("/setup/models", body),
    onSettled: () => void qc.invalidateQueries({ queryKey: keys.jobs }),
  });
}

export function useHealth() {
  return useQuery({ queryKey: keys.health, queryFn: () => api.get<Health>("/health"), refetchInterval: 30_000 });
}
