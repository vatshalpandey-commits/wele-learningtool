/** Background jobs and the graphics card (REST_API). */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { GpuStatus, Job, JobDetail, JobPage } from "@/contracts/_generated";
import { api } from "../client";
import { keys } from "../keys";

export function useJobs(filters: { status?: string; video_id?: string } = {}) {
  return useQuery({ queryKey: keys.jobList(filters), queryFn: () => api.get<JobPage>("/jobs", { ...filters, limit: 100 }) });
}

export function useJobDetail(jobId: string | null, enabled = true) {
  return useQuery({
    queryKey: keys.job(jobId ?? ""), queryFn: () => api.get<JobDetail>(`/jobs/${jobId}`), enabled: enabled && !!jobId,
  });
}

export function useCancelJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (jobId: string) => api.post<Job>(`/jobs/${jobId}/cancel`),
    onSettled: () => void qc.invalidateQueries({ queryKey: keys.jobs }),
  });
}

export function useGpu(enabled = true) {
  return useQuery({
    queryKey: keys.gpu,
    queryFn: () => api.get<GpuStatus>("/system/gpu"),
    enabled,
    refetchInterval: () => (document.visibilityState === "visible" ? 10_000 : false), // every 10 s while the page is visible
    retry: false,
  });
}
