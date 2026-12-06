import { notifications } from "@mantine/notifications";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, json } from "./client";
import { keys, useInvalidateProject } from "./hooks";
import type {
  AnnotationConfig, AnnotationConfigResponse, AnnotationRun, AnnotationStatus, AnnotationSummary, ImageAnnotations, Job, Page,
  ProviderResponse, ReviewFilter, ReviewImage,
} from "./types";

const notifyError = (e: Error) => notifications.show({ color: "red", title: "Something went wrong", message: e.message });

export const useAnnotationConfig = (pid: string) =>
  useQuery({ queryKey: [...keys.projectAll(pid), "ann-config"], queryFn: () => api<AnnotationConfigResponse>(`/projects/${pid}/annotation-config`) });

export const useAnnotationSummary = (pid: string, live = false) =>
  useQuery({ queryKey: [...keys.projectAll(pid), "ann-summary"], queryFn: () => api<AnnotationSummary>(`/projects/${pid}/annotation-summary`),
    refetchInterval: live ? 2000 : false });

export const useAnnotationRuns = (pid: string, live = false) =>
  useQuery({ queryKey: [...keys.projectAll(pid), "ann-runs"], queryFn: () => api<AnnotationRun[]>(`/projects/${pid}/annotation-runs`),
    refetchInterval: live ? 2000 : false });

export const useReviewQueue = (pid: string, filter: ReviewFilter, classId: string | null, page: number) =>
  useQuery({
    queryKey: [...keys.projectAll(pid), "review-queue", filter, classId, page],
    queryFn: () => api<Page<ReviewImage>>(`/projects/${pid}/review-queue?${new URLSearchParams({
      filter, page: String(page), page_size: "50", ...(classId ? { class_id: classId } : {}) })}`),
    placeholderData: (p) => p,
  });

const imageKey = (imageId: string) => ["image-annotations", imageId] as const;
export const useImageAnnotations = (imageId: string | null) =>
  useQuery({ queryKey: imageKey(imageId ?? ""), queryFn: () => api<ImageAnnotations>(`/images/${imageId}/annotations`), enabled: !!imageId });

export const useProviderResponse = (id: string | null) =>
  useQuery({ queryKey: ["provider-response", id], queryFn: () => api<ProviderResponse>(`/provider-responses/${id}`), enabled: !!id });

export function useSaveAnnotationConfig(pid: string) {
  const inv = useInvalidateProject(pid);
  return useMutation({
    mutationFn: (c: AnnotationConfig) => api<AnnotationConfigResponse>(`/projects/${pid}/annotation-config`, json("PUT", c)),
    onSuccess: () => { inv(); notifications.show({ color: "teal", message: "Annotation settings saved" }); },
    onError: notifyError,
  });
}

export function useStartRun(pid: string) {
  const inv = useInvalidateProject(pid);
  return useMutation({
    mutationFn: (b: { scope: string; image_ids?: string[]; replace_existing?: boolean }) =>
      api<{ run: AnnotationRun; job: Job }>(`/projects/${pid}/annotation-runs`, json("POST", b)),
    onSuccess: (r) => { inv(); notifications.show({ color: "blue", message: r.job.title }); },
    onError: notifyError,
  });
}

/** Mutations on one image's annotations: responses return the image's full state, written straight into the cache. */
export function useImageMutations(pid: string, imageId: string | null) {
  const qc = useQueryClient();
  const inv = useInvalidateProject(pid);
  const onSuccess = (data: ImageAnnotations) => {
    qc.setQueryData(imageKey(data.image.id), data);
    inv();
  };
  return {
    patch: useMutation({
      mutationFn: ({ id, ...b }: { id: string; class_id?: string; bbox?: number[]; status?: AnnotationStatus }) =>
        api<ImageAnnotations>(`/annotations/${id}`, json("PATCH", b)),
      onSuccess, onError: notifyError,
    }),
    add: useMutation({
      mutationFn: (b: { class_id: string; bbox: number[] }) => api<ImageAnnotations>(`/images/${imageId}/annotations`, json("POST", b)),
      onSuccess, onError: notifyError,
    }),
    review: useMutation({
      mutationFn: (reviewed: boolean) => api<ImageAnnotations>(`/images/${imageId}/review`, json("PUT", { reviewed })),
      onSuccess, onError: notifyError,
    }),
  };
}

export function useBulkAction(pid: string) {
  const qc = useQueryClient();
  const inv = useInvalidateProject(pid);
  return useMutation({
    mutationFn: (b: { action: "approve" | "reject"; annotation_ids?: string[]; statuses?: AnnotationStatus[]; min_judge_confidence?: number; class_id?: string | null }) =>
      api<{ updated: number }>(`/projects/${pid}/annotations/bulk`, json("POST", b)),
    onSuccess: (r, v) => {
      inv();
      qc.invalidateQueries({ queryKey: ["image-annotations"] });
      notifications.show({ color: "teal", message: `${r.updated} annotation(s) ${v.action === "approve" ? "approved" : "rejected"}` });
    },
    onError: notifyError,
  });
}
