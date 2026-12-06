// Mirrors backend/app/schemas. Keep in sync when schemas change.
export type UUID = string;

export interface ExtractionConfig {
  interval_seconds: number;
  max_frames: number | null;
  dedup_hamming_threshold: number;
  dedup_window: number;
  min_sharpness: number;
  jpeg_quality: number;
  start_seconds: number;
  end_seconds: number | null;
}
export type ExportFormat = "coco" | "yolo" | "rfdetr";
export type SplitName = "train" | "val" | "test";
export interface DatasetConfig {
  splits: Record<SplitName, number>;
  seed: number;
  split_strategy: "balanced" | "stable";
  export_formats: ExportFormat[];
  min_box_size_px: number;
  include_negative_images: boolean;
  negatives_require_review: boolean;
  require_image_review: boolean;
  include_masks: boolean;
}
export interface TrainingConfig {
  epochs: number;
  batch_size: number;
  grad_accum_steps: number;
  learning_rate: number;
  image_size: number;
  device: "auto" | "mps" | "cuda" | "cpu";
  early_stopping_patience: number | null;
  precision: "auto" | "fp32";
  use_ema: boolean;
  num_workers: number;
  seed: number | null;
  keep_resume_checkpoint: boolean;
}

export interface ProjectClass {
  id: UUID;
  name: string;
  index: number;
  description: string;
  prompt_aliases: string[];
  color: string;
}
export interface ClassInput {
  name: string;
  description?: string;
  prompt_aliases?: string[];
  color?: string | null;
}

export interface ProjectSummary {
  id: UUID;
  name: string;
  description: string;
  task_type: string;
  model_type: string;
  archived: boolean;
  created_at: string;
  updated_at: string;
  class_count: number;
  image_count: number;
  video_count: number;
}
export interface Project extends ProjectSummary {
  classes: ProjectClass[];
  dataset_config: DatasetConfig;
  training_config: TrainingConfig;
  extraction_config: ExtractionConfig;
  default_dataset_id: UUID | null;
}
export interface ProjectCreate {
  name: string;
  description?: string;
  model_type?: string;
  classes?: ClassInput[];
  dataset_config?: Partial<DatasetConfig>;
  training_config?: Partial<TrainingConfig>;
  extraction_config?: Partial<ExtractionConfig>;
}

export type ImageSource = "upload" | "zip" | "video_frame";
export interface DatasetImage {
  id: UUID;
  project_id: UUID;
  video_id: UUID | null;
  source: ImageSource;
  status: "active" | "excluded";
  original_filename: string | null;
  width: number;
  height: number;
  file_size: number;
  sharpness: number | null;
  frame_index: number | null;
  frame_time_s: number | null;
  split_group: string;
  created_at: string;
}
export interface Page<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
}

export type VideoStatus = "uploaded" | "queued" | "extracting" | "extracted" | "failed";
export interface Video {
  id: UUID;
  project_id: UUID;
  original_filename: string;
  file_size: number;
  duration_s: number | null;
  fps: number | null;
  frame_count: number | null;
  width: number | null;
  height: number | null;
  codec: string | null;
  status: VideoStatus;
  extraction_config: Partial<ExtractionConfig>;
  frames_extracted: number;
  frames_skipped_duplicate: number;
  frames_skipped_blurry: number;
  error: string | null;
  created_at: string;
}

export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";
export interface Job {
  id: UUID;
  project_id: UUID | null;
  type: string;
  stage: string;
  status: JobStatus;
  title: string;
  result: Record<string, unknown>;
  total_items: number;
  processed_items: number;
  succeeded_items: number;
  failed_items: number;
  skipped_items: number;
  attempts: number;
  max_attempts: number;
  cancel_requested: boolean;
  error: string | null;
  log: { ts: string; msg: string }[];
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  progress: number;
  duration_s: number | null;
}

export interface UploadReport {
  images_added: number;
  duplicates: number;
  rejected: { filename: string; reason: string }[];
  videos: Video[];
  jobs: Job[];
}

export interface LabelCount { label: string; count: number }
export interface ProjectStats {
  image_count: number;
  active_image_count: number;
  excluded_image_count: number;
  video_count: number;
  total_bytes: number;
  by_source: LabelCount[];
  resolutions: LabelCount[];
  frames_per_video: LabelCount[];
  duplicates_skipped: number;
  blurry_skipped: number;
  class_count: number;
}

export type StageState = "not_started" | "queued" | "running" | "succeeded" | "failed" | "partial" | "needs_review" | "locked";
export interface StageStatus {
  stage: string;
  label: string;
  status: StageState;
  phase: number;
  available: boolean;
  total_items: number;
  processed_items: number;
  succeeded_items: number;
  failed_items: number;
  duration_s: number | null;
  active_jobs: number;
  last_job_id: UUID | null;
}

export interface SystemInfo {
  platform: { system: string; release: string; machine: string; python: string; cpu: string; cpu_count: number; apple_silicon: boolean };
  memory_bytes: number | null;
  storage: { backend: string; root: string; total_bytes: number; free_bytes: number };
  opencv: string;
  ffmpeg: { ffmpeg: string | null; ffprobe: string | null };
  torch: { installed: boolean; version?: string; cuda?: boolean; mps?: boolean };
  recommended_device: string;
  warnings: string[];
}

export interface DashboardSummary {
  projects: number;
  images: number;
  videos: number;
  jobs_active: number;
  jobs_failed: number;
}

// ---- Phase 2: annotation -------------------------------------------------
export type AnnotationStatus = "pending" | "approved" | "rejected" | "needs_review";

export type AnnotationProvider = "qwen" | "vlmrun" | "sam3";
export interface AnnotationConfig {
  provider: AnnotationProvider;
  model: string;
  vlmrun_method: "od" | "detect";
  sam_backend: "vlmrun" | "remote";
  sam_score_threshold: number;
  sam_use_aliases: boolean;
  store_masks: boolean;
  cross_class_iou: number;
  coord_mode: "auto" | "rel1000" | "abs_resized";
  max_image_side: number;
  temperature: number;
  concurrency: number;
  judge_enabled: boolean;
  judge_provider: "qwen" | "vlmrun";
  judge_model: string;
  min_box_size_px: number;
  max_box_area_frac: number;
  clip_tolerance_frac: number;
  duplicate_iou: number;
  auto_approve_confidence: number;
  auto_reject_confidence: number;
  auto_approve_enabled: boolean;
}
export interface ProviderStatus { configured: boolean; base_url: string; env: string; anonymous?: boolean }
export interface AnnotationConfigResponse { config: AnnotationConfig; providers: Record<string, ProviderStatus> }

export interface AnnotationRun {
  id: UUID;
  job_id: UUID | null;
  provider: string;
  model: string;
  judge_provider: string | null;
  judge_model: string | null;
  scope: string;
  stats: Record<string, number>;
  created_at: string;
}
export interface AnnotationSummary {
  annotations: Record<AnnotationStatus, number>;
  images: { unannotated: number; annotated: number; failed: number };
  images_reviewed: number;
  images_with_missed_objects: number;
  per_class: ({ class_id: string; name: string; color?: string } & Partial<Record<AnnotationStatus, number>>)[];
  providers: Record<string, ProviderStatus>;
}
export interface Validation {
  id: UUID;
  annotation_id: UUID | null;
  kind: "geometric" | "judge" | "judge_image";
  verdict: "pass" | "fail" | "uncertain";
  confidence: number | null;
  checks: Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  provider_response_id: UUID | null;
  created_at: string;
}
export interface Annotation {
  id: UUID;
  image_id: UUID;
  class_id: UUID;
  run_id: UUID | null;
  provider_response_id: UUID | null;
  source: "ai" | "manual";
  provider: string | null;
  model: string | null;
  x1: number; y1: number; x2: number; y2: number;
  raw_label: string | null;
  score: number | null;
  mask_rle: { size: [number, number]; counts: number[] } | null;
  judge_confidence: number | null;
  status: AnnotationStatus;
  status_reason: string | null;
  original: { class_id?: string; bbox?: number[]; mask_rle?: unknown } | null;
  edited_at: string | null;
  reviewed_at: string | null;
  created_at: string;
  validations: Validation[];
}
export interface ReviewImage extends DatasetImage {
  annotation_state: "unannotated" | "annotated" | "failed";
  annotation_error: string | null;
  review_state: "unreviewed" | "reviewed";
  counts: Partial<Record<AnnotationStatus | "missed", number>>;
}
export interface ImageAnnotations { image: ReviewImage; annotations: Annotation[]; image_findings: Validation[] }
export interface ProviderResponse {
  id: UUID; kind: string; provider: string; model: string; request: Record<string, unknown>;
  response: Record<string, unknown> | null; parsed: Record<string, unknown> | null; error: string | null;
  latency_ms: number | null; usage: Record<string, unknown> | null; created_at: string;
}
export type ReviewFilter = "needs_review" | "missed" | "unreviewed" | "pending" | "approved" | "rejected" | "failed" | "no_objects" | "reviewed" | "all";

// ---- Phase 3: dataset versions ------------------------------------------------
export interface DatasetWarning { level: "error" | "warning" | "info"; code: string; message: string }
export interface SplitStats { images: number; negatives: number; boxes: number; groups: number; target: number; fraction: number }
export interface ClassBalance { index: number; name: string; color: string; boxes: Record<SplitName, number>; images: Record<SplitName, number>; total: number }
export interface DatasetReport {
  images: { pool: number; included: number; excluded: Record<string, { count: number; label: string; examples: string[] }> };
  boxes: { included: number; filtered_small: number; open: number; edited_by_human: number };
  splits: Record<SplitName, SplitStats>;
  classes: ClassBalance[];
  imbalance_ratio: number | null;
  groups: { total: number; spanning_splits: number };
  lineage: { source: string; boxes: number }[];
  warnings: DatasetWarning[];
}
export interface DatasetPreview {
  manifest_hash: string;
  report: DatasetReport;
  counts: Record<string, number>;
  buildable: boolean;
  existing_version: number | null;
  existing_version_id: UUID | null;
}
export interface DatasetVersion {
  id: UUID;
  project_id: UUID;
  version: number;
  note: string;
  status: "building" | "ready" | "failed";
  manifest_hash: string;
  config: DatasetConfig;
  counts: { images: number; boxes: number; train_images: number; val_images: number; test_images: number };
  report: DatasetReport;
  exports: Partial<Record<ExportFormat, { files: number; bytes: number; path: string; created_at: string }>>;
  error: string | null;
  job_id: UUID | null;
  job: Job | null;
  created_at: string;
}

// ---- Phase 4: training -----------------------------------------------------------
export interface HardwareCheck { key: string; ok: boolean; level: "ok" | "info" | "warning" | "error"; message: string }
export interface HardwareInfo {
  device: "mps" | "cuda" | "cpu";
  cpu: string;
  memory_bytes: number | null;
  disk_free_bytes: number;
  torch: { version: string; mps: boolean; cuda: boolean } | null;
  packages: Record<string, string | null>;
  trainer: "rfdetr" | "fake";
  model_cache_dir: string;
  weights_cached: boolean;
  recommended: { device: string; batch_size: number; grad_accum_steps: number };
  checks: HardwareCheck[];
  ready: boolean;
}
export type TrainingStatus = "queued" | "running" | "stopping" | "stopped" | "succeeded" | "failed";
export interface TrainingRun {
  id: UUID;
  project_id: UUID;
  dataset_version_id: UUID;
  dataset_version: number | null;
  job_id: UUID | null;
  number: number;
  note: string;
  model_type: string;
  status: TrainingStatus;
  config: TrainingConfig;
  device: string | null;
  hardware: { device?: string; cpu?: string; torch?: string | null; rfdetr?: string | null };
  class_names: string[];
  epochs_total: number;
  epochs_done: number;
  best_metric: number | null;
  best_epoch: number | null;
  live: { phase?: string; epoch?: number; batch?: number; batches?: number; epoch_seconds?: number; eta_seconds?: number; resumed_from?: number | null };
  files: Record<string, { name: string; bytes: number }>;
  stop_mode: "after_epoch" | "now" | null;
  resumes: number;
  train_seconds: number;
  log_tail: string[];
  error: string | null;
  early_stopped: boolean;
  resumable: boolean;
  started_at: string | null;
  finished_at: string | null;
  created_at: string;
  job: Job | null;
}
export interface EpochMetrics {
  epoch: number;
  map50_95?: number; map50_95_ema?: number; map50?: number; map50_ema?: number;
  train_loss?: number; val_loss?: number; best_map50_95?: number;
  raw: Record<string, number>;
}

// ---- Phase 5: evaluation, registry, inference ----------------------------------------
export interface CocoSummary { map50_95: number; map50: number; map75: number; map_small: number; map_medium: number; map_large: number; ar1: number; ar10: number; ar100: number }
export interface EvalMetrics {
  summary: CocoSummary;
  per_class: { index: number; name: string; gt: number; ap50_95: number; ap50: number }[];
  pr_curves: { index: number; name: string; points: { recall: number; precision: number }[] }[];
  sweep: { threshold: number; precision: number; recall: number; f1: number }[];
  recommended_threshold: number;
  at_threshold: { threshold: number; precision: number; recall: number; f1: number };
  per_class_at_threshold: { index: number; name: string; tp: number; fp: number; fn: number; precision: number | null; recall: number | null }[];
  confusion: { labels: string[]; matrix: number[][]; threshold: number; iou: number };
  latency_ms: { mean: number; p95: number } | null;
  images: number;
  boxes: number;
}
export interface Evaluation {
  id: UUID;
  project_id: UUID;
  training_run_id: UUID;
  dataset_version_id: UUID;
  run_number: number | null;
  dataset_version: number | null;
  split: string;
  status: "queued" | "running" | "succeeded" | "failed";
  model_kind: "rfdetr" | "synthetic";
  num_images: number;
  map50_95: number | null;
  map50: number | null;
  metrics: Partial<EvalMetrics>;
  error: string | null;
  created_at: string;
  finished_at: string | null;
  job: Job | null;
}
export interface ModelVersion {
  id: UUID;
  project_id: UUID;
  version: number;
  name: string;
  note: string;
  training_run_id: UUID;
  evaluation_id: UUID | null;
  model_type: string;
  kind: "rfdetr" | "synthetic";
  stage: "candidate" | "production" | "archived";
  weights_sha256: string;
  weights_bytes: number;
  class_names: string[];
  test_map50_95: number | null;
  test_map50: number | null;
  recommended_threshold: number | null;
  card: Record<string, unknown> & { training?: { run?: number }; dataset?: { version?: number; manifest_hash?: string } };
  created_at: string;
  promoted_at: string | null;
}
export interface Detection { c: number; class_name: string; score: number; bbox: [number, number, number, number] }
export interface PredictResult {
  detections: Detection[];
  width: number;
  height: number;
  inference_ms: number;
  total_ms: number;
  load_ms: number | null;
  model: { id: UUID; version: number; kind: string };
  error?: string;
}
