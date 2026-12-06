import { notifications } from "@mantine/notifications";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { API, api, json } from "./client";
import { keys, useInvalidateProject } from "./hooks";
import type { EpochMetrics, HardwareInfo, Job, TrainingConfig, TrainingRun } from "./types";

const notifyError = (e: Error) => notifications.show({ color: "red", title: "Something went wrong", message: e.message });
export const isActiveRun = (r: TrainingRun) => r.status === "queued" || r.status === "running" || r.status === "stopping";

export const useHardware = () =>
  useQuery({ queryKey: ["hardware"], queryFn: () => api<HardwareInfo>("/system/hardware"), staleTime: 60_000 });

export function useRefreshHardware() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api<HardwareInfo>("/system/hardware?refresh=true"),
    onSuccess: (d) => qc.setQueryData(["hardware"], d),
    onError: notifyError,
  });
}

export const useTrainingRuns = (pid: string) =>
  useQuery({
    queryKey: [...keys.projectAll(pid), "train-runs"],
    queryFn: () => api<TrainingRun[]>(`/projects/${pid}/training-runs`),
    refetchInterval: (q) => (q.state.data?.some(isActiveRun) ? 2000 : false),
  });

export const useRunMetrics = (pid: string, run: TrainingRun | undefined) =>
  useQuery({
    queryKey: [...keys.projectAll(pid), "train-metrics", run?.id, run?.epochs_done],
    queryFn: () => api<EpochMetrics[]>(`/training-runs/${run!.id}/metrics`),
    enabled: !!run,
    placeholderData: (p) => p,
  });

export function useStartTraining(pid: string) {
  const inv = useInvalidateProject(pid);
  return useMutation({
    mutationFn: (b: { dataset_version_id: string; config: TrainingConfig; note: string }) =>
      api<{ run: TrainingRun; job: Job }>(`/projects/${pid}/training-runs`, json("POST", b)),
    onSuccess: (r) => { inv(); notifications.show({ color: "teal", title: `Run #${r.run.number} queued`, message: "It starts as soon as the GPU lane is free." }); },
    onError: notifyError,
  });
}

export function useStopRun(pid: string) {
  const inv = useInvalidateProject(pid);
  return useMutation({
    mutationFn: (b: { id: string; mode: "after_epoch" | "now" }) => api<TrainingRun>(`/training-runs/${b.id}/stop`, json("POST", { mode: b.mode })),
    onSuccess: inv,
    onError: notifyError,
  });
}

export function useResumeRun(pid: string) {
  const inv = useInvalidateProject(pid);
  return useMutation({
    mutationFn: (b: { id: string; epochs?: number }) => api(`/training-runs/${b.id}/resume`, json("POST", { epochs: b.epochs ?? null })),
    onSuccess: inv,
    onError: notifyError,
  });
}

export function useDeleteRun(pid: string) {
  const inv = useInvalidateProject(pid);
  return useMutation({ mutationFn: (id: string) => api(`/training-runs/${id}`, json("DELETE")), onSuccess: inv, onError: notifyError });
}

export const runFileUrl = (id: string, role: string) => `${API}/training-runs/${id}/files/${role}`;
