/** Settings, the model list, backups and diagnostics (REST_API, I22, I23). */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { BackupRun, DiagnosticsResult, Job, ModelInfo, Settings, SettingsPatch } from "@/contracts/_generated";
import { api } from "../client";
import { keys } from "../keys";

export function useSettings() {
  return useQuery({ queryKey: keys.settings, queryFn: () => api.get<Settings>("/settings") });
}

/** Changes save at once; the caller shows a toast with Undo (SETTINGS_STORAGE_AND_BUNDLES "Settings"). */
export function usePatchSettings() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (patch: SettingsPatch) => api.patch<Settings>("/settings", patch),
    onMutate: async (patch) => {
      await qc.cancelQueries({ queryKey: keys.settings });
      const previous = qc.getQueryData<Settings>(keys.settings);
      if (previous) qc.setQueryData<Settings>(keys.settings, { ...previous, ...(patch as Partial<Settings>) });
      return { previous };
    },
    onError: (_error, _patch, context) => {
      if (context?.previous) qc.setQueryData(keys.settings, context.previous);
    },
    onSuccess: (settings) => qc.setQueryData(keys.settings, settings),
  });
}

export function useModels() {
  return useQuery({ queryKey: keys.models, queryFn: () => api.get<ModelInfo[]>("/models") });
}

export function useBackups() {
  return useQuery({
    queryKey: keys.backups,
    queryFn: () => api.get<BackupRun[]>("/backups"),
    refetchInterval: (query) => (query.state.data?.some((r) => r.status === "running") ? 3_000 : false),
  });
}

export function useRunBackup() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api.post<Job>("/backups"),
    onSettled: () => {
      void qc.invalidateQueries({ queryKey: keys.backups });
      void qc.invalidateQueries({ queryKey: keys.jobs });
    },
  });
}

export function useCreateDiagnostics() {
  return useMutation({ mutationFn: () => api.post<DiagnosticsResult>("/diagnostics") });
}
