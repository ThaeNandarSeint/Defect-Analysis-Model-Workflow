import { notifications } from "@mantine/notifications";
import { useMutation, useQuery } from "@tanstack/react-query";
import { API, ApiError, api, json } from "./client";
import { keys, useInvalidateProject } from "./hooks";
import type { Evaluation, Job, ModelVersion, PredictResult } from "./types";

const notifyError = (e: Error) => notifications.show({ color: "red", title: "Something went wrong", message: e.message });

export const useEvaluations = (pid: string) =>
  useQuery({
    queryKey: [...keys.projectAll(pid), "evaluations"],
    queryFn: () => api<Evaluation[]>(`/projects/${pid}/evaluations`),
    refetchInterval: (q) => (q.state.data?.some((e) => e.status === "queued" || e.status === "running") ? 1500 : false),
  });

export function useEvaluateRun(pid: string) {
  const inv = useInvalidateProject(pid);
  return useMutation({
    mutationFn: (b: { runId: string; force?: boolean }) =>
      api<{ evaluation: Evaluation; job: Job | null; reused: boolean }>(`/training-runs/${b.runId}/evaluations`, json("POST", { force: !!b.force })),
    onSuccess: (r) => {
      inv();
      notifications.show(r.reused
        ? { color: "blue", message: "These weights were already evaluated on this test split; showing that result." }
        : { color: "teal", message: `Evaluating on ${r.evaluation.num_images} held-out test images.` });
    },
    onError: notifyError,
  });
}

export const useModels = (pid: string) =>
  useQuery({ queryKey: [...keys.projectAll(pid), "models"], queryFn: () => api<ModelVersion[]>(`/projects/${pid}/models`) });

export function useRegisterModel(pid: string) {
  const inv = useInvalidateProject(pid);
  return useMutation({
    mutationFn: (b: { training_run_id: string; evaluation_id?: string; name?: string; note?: string }) =>
      api<ModelVersion>(`/projects/${pid}/models`, json("POST", b)),
    onSuccess: (m) => { inv(); notifications.show({ color: "teal", title: `Registered as v${m.version}`, message: m.name }); },
    onError: notifyError,
  });
}

export function usePatchModel(pid: string) {
  const inv = useInvalidateProject(pid);
  return useMutation({
    mutationFn: (b: { id: string; stage?: string; name?: string; note?: string }) => api<ModelVersion>(`/models/${b.id}`, json("PATCH", b)),
    onSuccess: inv,
    onError: notifyError,
  });
}

export function useDeleteModel(pid: string) {
  const inv = useInvalidateProject(pid);
  return useMutation({ mutationFn: (id: string) => api(`/models/${id}`, json("DELETE")), onSuccess: inv, onError: notifyError });
}

export async function predictImage(modelId: string, file: Blob, threshold: number): Promise<PredictResult> {
  const form = new FormData();
  form.append("file", file, "image.jpg");
  form.append("threshold", String(threshold));
  const res = await fetch(`${API}/models/${modelId}/predict`, { method: "POST", body: form });
  const body = await res.json().catch(() => null);
  if (!res.ok) throw new ApiError(res.status, body?.detail ?? "Prediction failed");
  return body as PredictResult;
}

export const streamUrl = (modelId: string) => {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${location.host}${API}/models/${modelId}/stream`;
};
export const weightsUrl = (id: string) => `${API}/models/${id}/weights`;
export const cardUrl = (id: string) => `${API}/models/${id}/card`;
