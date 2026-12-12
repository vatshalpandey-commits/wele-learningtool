/** Share files (I11). */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { BundleExport, BundleExportCreate } from "@/contracts/_generated";
import { api } from "../client";
import { keys } from "../keys";

export function useBundleExports() {
  return useQuery({
    queryKey: keys.bundleExports,
    queryFn: () => api.get<BundleExport[]>("/bundles/exports"),
    refetchInterval: (query) => (query.state.data?.some((e) => e.status === "building") ? 3_000 : false),
  });
}

export function useCreateExport() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: BundleExportCreate) => api.post<BundleExport>("/bundles/exports", body),
    onSettled: () => {
      void qc.invalidateQueries({ queryKey: keys.bundleExports });
      void qc.invalidateQueries({ queryKey: keys.jobs });
    },
  });
}

export function useDeleteExport() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (bundleId: string) => api.delete(`/bundles/exports/${bundleId}`),
    onSettled: () => void qc.invalidateQueries({ queryKey: keys.bundleExports }),
  });
}
