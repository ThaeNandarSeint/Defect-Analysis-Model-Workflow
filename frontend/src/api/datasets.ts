import { notifications } from "@mantine/notifications";
import { keepPreviousData, useMutation, useQuery } from "@tanstack/react-query";
import { API, api, json } from "./client";
import { keys, useInvalidateProject } from "./hooks";
import type { DatasetConfig, DatasetPreview, DatasetVersion, ExportFormat, Job } from "./types";

const notifyError = (e: Error) => notifications.show({ color: "red", title: "Something went wrong", message: e.message });

export const useDatasetPreview = (pid: string, config: DatasetConfig | null) =>
  useQuery({
    queryKey: [...keys.projectAll(pid), "ds-preview", config],
    queryFn: () => api<DatasetPreview>(`/projects/${pid}/dataset-versions/preview`, json("POST", { config })),
    enabled: !!config,
    placeholderData: keepPreviousData,
    retry: false,
  });

export const useDatasetVersions = (pid: string) =>
  useQuery({
    queryKey: [...keys.projectAll(pid), "ds-versions"],
    queryFn: () => api<DatasetVersion[]>(`/projects/${pid}/dataset-versions`),
    refetchInterval: (q) => (q.state.data?.some((v) => v.status === "building") ? 1500 : false),
  });

export function useBuildVersion(pid: string) {
  const inv = useInvalidateProject(pid);
  return useMutation({
    mutationFn: (b: { config: DatasetConfig; note: string }) =>
      api<{ version: DatasetVersion; job: Job | null; reused: boolean }>(`/projects/${pid}/dataset-versions`, json("POST", b)),
    onSuccess: (r) => {
      inv();
      notifications.show(r.reused
        ? { color: "blue", title: `Same data as v${r.version.version}`, message: r.job ? "Reusing it and exporting the missing formats." : "Nothing changed, so no new version was made." }
        : { color: "teal", title: `Dataset v${r.version.version} created`, message: "Exporting in the background." });
    },
    onError: notifyError,
  });
}

export function useAddExports(pid: string) {
  const inv = useInvalidateProject(pid);
  return useMutation({
    mutationFn: (b: { id: string; formats: ExportFormat[] }) => api(`/dataset-versions/${b.id}/exports`, json("POST", { formats: b.formats })),
    onSuccess: inv,
    onError: notifyError,
  });
}

export function useDeleteVersion(pid: string) {
  const inv = useInvalidateProject(pid);
  return useMutation({
    mutationFn: (id: string) => api(`/dataset-versions/${id}`, json("DELETE")),
    onSuccess: () => { inv(); notifications.show({ color: "teal", message: "Dataset version deleted" }); },
    onError: notifyError,
  });
}

export const downloadUrl = (id: string, f: ExportFormat) => `${API}/dataset-versions/${id}/download?format=${f}`;
export const manifestUrl = (id: string) => `${API}/dataset-versions/${id}/manifest`;
