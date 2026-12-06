import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { notifications } from "@mantine/notifications";
import { api, json } from "./client";
import type {
  ClassInput, DashboardSummary, DatasetImage, ExtractionConfig, Job, Page, Project, ProjectClass, ProjectCreate,
  ProjectStats, ProjectSummary, StageStatus, SystemInfo, Video,
} from "./types";

const notifyError = (e: Error) => notifications.show({ color: "red", title: "Something went wrong", message: e.message });

export const keys = {
  projects: ["projects"] as const,
  project: (id: string) => ["project", id] as const,
  projectAll: (id: string) => ["p", id] as const, // prefix for everything project-scoped
};

const live = (active: boolean) => (active ? 1500 : false);

export const useDashboard = () =>
  useQuery({ queryKey: ["dashboard"], queryFn: () => api<DashboardSummary>("/dashboard/summary"), refetchInterval: 5000 });
export const useSystemInfo = () => useQuery({ queryKey: ["system"], queryFn: () => api<SystemInfo>("/system/info") });
export const useProjects = () => useQuery({ queryKey: keys.projects, queryFn: () => api<ProjectSummary[]>("/projects") });
export const useProject = (id: string) =>
  useQuery({ queryKey: keys.project(id), queryFn: () => api<Project>(`/projects/${id}`) });

export const useStats = (id: string, active = false) =>
  useQuery({ queryKey: [...keys.projectAll(id), "stats"], queryFn: () => api<ProjectStats>(`/projects/${id}/stats`), refetchInterval: live(active) });

export const usePipeline = (id: string) =>
  useQuery({
    queryKey: [...keys.projectAll(id), "pipeline"],
    queryFn: () => api<{ stages: StageStatus[] }>(`/projects/${id}/pipeline`).then((r) => r.stages),
    refetchInterval: (q) => live(!!q.state.data?.some((s) => s.active_jobs > 0)),
  });

const isActive = (j: Job) => j.status === "queued" || j.status === "running";

export const useJobs = (id: string) =>
  useQuery({
    queryKey: [...keys.projectAll(id), "jobs"],
    queryFn: () => api<Job[]>(`/projects/${id}/jobs`),
    refetchInterval: (q) => live(!!q.state.data?.some(isActive)),
  });

export const useAllJobs = () =>
  useQuery({ queryKey: ["jobs"], queryFn: () => api<Job[]>("/jobs?limit=20"), refetchInterval: (q) => live(!!q.state.data?.some(isActive)) || 5000 });

export const useVideos = (id: string) =>
  useQuery({
    queryKey: [...keys.projectAll(id), "videos"],
    queryFn: () => api<Video[]>(`/projects/${id}/videos`),
    refetchInterval: (q) => live(!!q.state.data?.some((v) => v.status === "queued" || v.status === "extracting")),
  });

export interface ImageFilter { source?: string | null; video_id?: string | null; status?: string | null; page: number; page_size: number }
export const useImages = (id: string, f: ImageFilter, active = false) => {
  const qs = new URLSearchParams(Object.entries(f).filter(([, v]) => v != null && v !== "").map(([k, v]) => [k, String(v)]));
  return useQuery({
    queryKey: [...keys.projectAll(id), "images", f],
    queryFn: () => api<Page<DatasetImage>>(`/projects/${id}/images?${qs}`),
    placeholderData: (prev) => prev,
    refetchInterval: live(active),
  });
};

/** Invalidate everything belonging to a project after a mutation. */
export function useInvalidateProject(id?: string) {
  const qc = useQueryClient();
  return () => {
    qc.invalidateQueries({ queryKey: keys.projects });
    qc.invalidateQueries({ queryKey: ["dashboard"] });
    qc.invalidateQueries({ queryKey: ["jobs"] });
    if (id) {
      qc.invalidateQueries({ queryKey: keys.project(id) });
      qc.invalidateQueries({ queryKey: keys.projectAll(id) });
    }
  };
}

export function useCreateProject() {
  const inv = useInvalidateProject();
  return useMutation({ mutationFn: (b: ProjectCreate) => api<Project>("/projects", json("POST", b)), onSuccess: inv, onError: notifyError });
}
export function useUpdateProject(id: string) {
  const inv = useInvalidateProject(id);
  return useMutation({
    mutationFn: (b: Partial<Project>) => api<Project>(`/projects/${id}`, json("PATCH", b)),
    onSuccess: () => { inv(); notifications.show({ color: "teal", message: "Saved" }); },
    onError: notifyError,
  });
}
export function useDeleteProject(id: string) {
  const inv = useInvalidateProject();
  return useMutation({ mutationFn: () => api<void>(`/projects/${id}`, json("DELETE")), onSuccess: inv, onError: notifyError });
}
export function useClassMutations(id: string) {
  const inv = useInvalidateProject(id);
  const opts = { onSuccess: inv, onError: notifyError };
  return {
    add: useMutation({ mutationFn: (b: ClassInput) => api<ProjectClass>(`/projects/${id}/classes`, json("POST", b)), ...opts }),
    update: useMutation({
      mutationFn: ({ classId, ...b }: Partial<ClassInput> & { classId: string }) =>
        api<ProjectClass>(`/projects/${id}/classes/${classId}`, json("PATCH", b)),
      ...opts,
    }),
    remove: useMutation({ mutationFn: (classId: string) => api<void>(`/projects/${id}/classes/${classId}`, json("DELETE")), ...opts }),
  };
}
export function useJobActions(projectId?: string) {
  const inv = useInvalidateProject(projectId);
  const opts = { onSuccess: inv, onError: notifyError };
  return {
    cancel: useMutation({ mutationFn: (jobId: string) => api<Job>(`/jobs/${jobId}/cancel`, json("POST")), ...opts }),
    retry: useMutation({ mutationFn: (jobId: string) => api<Job>(`/jobs/${jobId}/retry`, json("POST")), ...opts }),
  };
}
export function useExtract(projectId: string) {
  const inv = useInvalidateProject(projectId);
  return useMutation({
    mutationFn: ({ videoId, config, replace }: { videoId: string; config?: ExtractionConfig; replace: boolean }) =>
      api<Job>(`/videos/${videoId}/extract`, json("POST", { config, replace_existing: replace })),
    onSuccess: () => { inv(); notifications.show({ color: "blue", message: "Frame extraction queued" }); },
    onError: notifyError,
  });
}
export function useSetImageStatus(projectId: string) {
  const inv = useInvalidateProject(projectId);
  return useMutation({
    mutationFn: ({ imageId, status }: { imageId: string; status: "active" | "excluded" }) =>
      api<DatasetImage>(`/images/${imageId}`, json("PATCH", { status })),
    onSuccess: inv,
    onError: notifyError,
  });
}
