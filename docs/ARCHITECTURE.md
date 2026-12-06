# CV Model Factory: Architecture & Implementation Plan

Status: Phases 1–4 are complete. Phase 4 has been verified with the synthetic trainer only; the real RF-DETR install is pending free disk. Phase 5 (evaluation, registry, inference) is planned.

## 1. Environment findings (inspected 2026-12-05)

| Item | Finding | Consequence |
|---|---|---|
| Hardware | Apple M4, 16 GB unified memory, arm64 | MPS is the training/inference device; 16 GB caps batch size and rules out running a local VLM and training at the same time |
| **Disk** | **~1.1 GB free (100% used)** | **Blocker for Phase 2+ local models.** PyTorch (~0.5 GB), RF-DETR weights, SAM 3.1 (~3.4 GB) and a local Qwen-VL (5–8 GB) won't fit. Free 20–30 GB before Phase 4 |
| Python | default `python3` = 3.15; `python3.12` available | Backend venv uses **3.12**; PyTorch/RF-DETR don't publish 3.15 wheels |
| Node | 22.14, pnpm 10 (warm store) | Frontend is fine |
| PostgreSQL | 17.5 via Homebrew, not running | Use it natively or via Docker Compose |
| Docker | Installed, daemon stopped | Compose is optional for local dev |
| FFmpeg | **Not installed** | Frame extraction uses OpenCV (bundled FFmpeg decoders); system `ffprobe` is used when present. `brew install ffmpeg` is recommended but not required |

## 2. Model integration constraints

1. **SAM 3.1** (Meta, Mar 2026, `facebook/sam3.1` on HF): the weights are gated (you must accept the license on Hugging Face) and covered by the SAM License, not Apache. The reference code targets CUDA. On Mac, the options are the community CoreML ports (unofficial) or a hosted endpoint. **Plan: the SAM provider adapter supports `local` (CUDA box or Linux GPU server) and `remote_http` modes. Choose per environment.**
2. **VLM Run** is a hosted API that needs `VLMRUN_API_KEY`. The docs show two SDK styles (`client.agent.completions.create` with a JSON schema, and `client.run("image.object-detection", grounding=True)`). Boxes are normalized (0–1, xywh in the plugin docs). **Plan: the adapter pins a `vlmrun` version and stores the raw response. Verify the field names and coordinate convention when we implement Phase 2.**
3. **Qwen VL**: the coordinate convention differs by generation. **Qwen2.5-VL returns absolute pixels relative to its *resized* input**, while **Qwen3-VL returns coordinates normalized to 0–1000**. The adapter must know which model it's talking to. Access is through DashScope / OpenAI-compatible API, or locally through Ollama/MLX (disk permitting).
4. **RF-DETR Small** (`rfdetr` pip package): it trains from a COCO layout (`train/ valid/ test/` each with `_annotations.coco.json`). MPS has op gaps (some upsampling ops fall back to CPU), so it needs `PYTORCH_ENABLE_MPS_FALLBACK=1`. Expect slow MPS training. A CUDA host is supported via the same worker. Check the license per variant (N/S/M are Apache-2.0; verify at install time).
5. **Docker on macOS cannot see MPS.** The training and inference workers must run natively on the Mac. Docker Compose is for Postgres, the API, and CUDA Linux hosts.
6. **16 GB unified memory**: VLM annotation (if local) and training must not run concurrently. Worker queues are per resource class (`cpu`, `gpu`), so only one GPU job runs at a time.

## 3. Architecture

```
React (Vite, Mantine, Tailwind, React Query, Recharts)
        │  REST /api/v1
FastAPI ── routers → services → repositories → SQLAlchemy → PostgreSQL
        │                 │
        │                 └─ storage backend (local FS | S3-compatible later)
        │
  jobs table (Postgres-backed queue, SELECT … FOR UPDATE SKIP LOCKED)
        │
Worker process(es)  ── handler registry: frame_extraction, zip_ingest,
   (native on Mac        [P2] annotation, validation, [P3] dataset_build,
    for MPS)             [P4] training, [P5] evaluation
        │
  providers/  (interfaces + adapters: SAM, VLM Run, Qwen, judge, trainers)
```

Design decisions:

- **Postgres-backed job queue instead of Celery/Redis.** There's one less service to run locally. Jobs are durable, so they survive restarts, and every pipeline stage reads progress, counters, errors and retries from the same table. Stale `RUNNING` jobs, detected by heartbeat, are re-queued on worker start. Handlers are idempotent so retries resume instead of restarting. For example, frames are keyed by `(video_id, frame_index)`.
- **Provider interfaces.** Each provider returns a normalized `Detection` (absolute pixel xyxy, class, score, optional RLE mask, raw response kept), so every AI model is hidden behind an adapter.
- **Content addressing.** Images are deduplicated by `sha256` per project. Video frames are deduplicated by a 64-bit dHash against a sliding window of recently kept frames. Every image gets a `split_group` (its video id, or its own id) so Phase 3 never puts frames from the same video in different splits.
- **Typed JSON configs.** The project's `dataset_config`, `training_config` and `extraction_config` are Pydantic models stored as JSON, so they're validated on the way in and versioned with the project.
- **Storage keys, not paths.** The DB stores keys relative to the storage root. The local and S3 backends implement the same interface.

## 4. Folder structure

```
backend/
  app/
    core/          config, logging, db session
    models/        SQLAlchemy entities
    schemas/       Pydantic request/response + typed configs
    repositories/  DB access
    services/      business logic (projects, ingest, video, stats, pipeline)
    routers/       FastAPI routers (thin)
    storage/       storage backends
    jobs/          queue, worker loop, handler registry, handlers
    providers/     [P2+] annotation / judge / trainer adapters
    main.py        app factory
    worker.py      worker entrypoint
  alembic/         migrations (one per phase)
  tests/
frontend/
  src/ api/ components/ pages/ lib/
data/              (gitignored) storage root
  projects/<project_id>/
    raw/images/  raw/videos/  frames/<video_id>/  thumbnails/
    annotations/  datasets/  checkpoints/  exports/
docker-compose.yml  .env.example  Makefile
```

## 5. Data model

The model grows by phase:

- **P1:** `users`, `projects`, `project_classes`, `datasets`, `videos`, `dataset_images`, `jobs`
- **P2:** `annotations` (bbox xyxy px, mask RLE, class, score, provider, model, raw_response_id, status PENDING/APPROVED/REJECTED/NEEDS_REVIEW, superseded_by), `annotation_jobs`, `provider_responses` (raw JSON), `validation_results` (geometric checks and judge verdict)
- **P3:** `dataset_versions` (immutable manifest: image ids and annotation ids per split, seed, config hash, provider/judge lineage), with exports in COCO, YOLO and RF-DETR layouts
- **P4:** `training_jobs`, `training_metrics` (per epoch), checkpoints
- **P5:** `models`, `model_versions` (weights key, metrics, `is_production`), `evaluation_results`, `inference_sessions`

All tables use UUID primary keys, `created_at`/`updated_at`, foreign keys with explicit `ON DELETE`, and indexes on `project_id` and status columns.

## 6. Phased plan

| Phase | Scope | Exit criteria |
|---|---|---|
| **1 (done)** | Projects, classes, typed configs, image/ZIP/video upload, frame extraction (interval, near-dup and blur filters), thumbnails, stats, job queue + worker, pipeline view, Dashboard/Projects/Project/Dataset/Jobs/Settings UI | Upload a video, see frames extracted with dedup counts, stats charts, and retry or cancel the job |
| **2 (done)** | Provider interface; Qwen (API) + VLM Run + SAM 3.1 (remote) adapters; annotation jobs (incremental: unannotated images only); geometric validation; VLM judge; review UI (box edit, bulk approve) | Annotations visible in the review UI; every annotation traceable to its raw response |
| **3 (done)** | Dataset versions; grouped splits; COCO/YOLO/RF-DETR export; class balance report | Rebuilding with the same seed and config produces the same manifest hash |
| **4 (done, real-model run pending)** | Hardware detection; RF-DETR Small trainer in the worker (gpu queue); metrics streaming; stop/resume from checkpoint | Barbell dataset trains on MPS; you can stop and resume it |
| 5 | Test-split evaluation (pycocotools), model registry, inference API, image/video/webcam UI | mAP is reported on the test split only; webcam overlays boxes and FPS |

## 7. Running locally

See the README.

## 8. Phase 2 implementation notes (Qwen via DashScope)

### Annotation flow, per image
1. **Detect.** `QwenDetector` sends the image, pre-resized to Qwen's 28-px grid within the 1280·28² pixel budget so the server doesn't resize it again. The prompt lists each class name, description and aliases. Coordinates are converted back to original-image pixels: `rel1000` for Qwen3, `abs_resized` for Qwen2.5, chosen from the model name or set explicitly per project.
2. **Geometry.** Deterministic checks run before any AI judgement: finite coordinates, non-degenerate boxes, out-of-bounds (slight overruns are clipped and flagged; larger ones are rejected), minimum size, boxes covering nearly the whole image, label-to-class matching, and duplicates (same class, IoU ≥ threshold, keeping the higher-scored box).
3. **Judge.** `QwenJudge`, running on a *different* model (enforced by config validation), sees the image with numbered boxes drawn on it. It returns, per box: object present, correct class (with a suggestion if not), box quality (good/loose/partial/wrong), confidence and a reason. It also lists missed objects for the image.
4. **Decide.** The `decide()` function applies the thresholds. Anything uncertain goes to `NEEDS_REVIEW`; auto-approval requires a "good" verdict at or above the configured confidence.

### Guarantees
- **Nothing is silently discarded.** Labels that don't match a class, and missed-object reports, are stored as `validation_results`. Re-annotation marks earlier open AI proposals as `REJECTED` with "superseded by run X" rather than deleting them. Human edits keep the AI's original box in `annotations.original`. A class that has annotations can't be deleted.
- **Raw responses are stored.** Every exchange is saved in `provider_responses` with its prompt, parameters, raw response, parsed result, latency and token usage. Image bytes and the API key are never stored.
- **Incremental and resumable.** Runs only take unannotated or failed images (or a selection you choose). Each image is committed on its own, and a retried job skips images that run already finished.
- **Failures are per image.** A provider error marks that image `FAILED`, with the error shown in the Review queue, and the run continues. HTTP 408/409/429/5xx responses and transport errors are retried with exponential backoff.
- **Bulk approve won't override geometry.** Bulk approval never approves a box that failed geometric validation.

### Constraint to confirm with a live key
The DashScope model aliases (`qwen-vl-max`, `qwen3-vl-plus`) and their coordinate conventions depend on the region and change over time. The detector logs a warning in the stored response whenever coordinates fall outside the expected range for the chosen mode. Check the first live run in **Review → raw response**.

## 9. Phase 2b notes (VLM Run and SAM 3.1)

### VLM Run gateway, as observed and documented
- The gateway is OpenAI-compatible: `POST https://gateway.vlm.run/openai/chat/completions`. It takes an extra `method` field and authenticates with `Bearer VLMRUN_API_KEY`. Requests without a key are rate limited to about 10 per minute, so the factory refuses to run without a key unless `CVF_VLMRUN_ALLOW_ANONYMOUS=true`. On 429/503 it sends `Retry-After`, which our backoff honors.
- `od` / `detect` return `{"object":"img.detect.bboxes","items":[{"bbox_xywh":[x,y,w,h normalized 0–1],"label":...}]}`. Their vocabulary is fixed (COCO-like), so project classes are matched by name and alias. Labels that don't match are stored as validation results, not dropped.
- `facebook/sam3.1` with `method: "segment"` takes the text part as the concept prompt. It returns items (`bbox_xywh`, `label`, `score`, `area`, `instance_id`) plus **one PNG label map** at `content.mask.data`, as a data URI. Each pixel holds an instance id, and 0 is background.
- The docs don't say how to send several concepts in one request, so the backend sends **one request per prompt** (the class name, plus each alias when `sam_use_aliases` is on).
- The chat VQA models (e.g. `qwen/qwen3.8-27b`) work as the judge. Config validation prevents SAM from being the judge and prevents the judge from being the same model as the annotator.

### SAM pipeline
1. The image is downscaled only (`resize_max_side`). SAM never gets the 28-px Qwen grid.
2. The label map is decoded, resized to the original image size with nearest-neighbour sampling, and split per instance. Each instance becomes COCO uncompressed RLE (column-major, starting with a zero-run).
3. **The box is derived from the mask.** If it disagrees with the provider box (IoU < 0.7), the detector adds a note to validation. Instances below `sam_score_threshold` are counted in the stored parsed result, not silently dropped. Duplicates from different aliases of the same class are merged by IoU, and the merge is recorded.
4. Mask PNGs aren't stored inline in the database. They're written to `projects/{pid}/annotations/provider/{response_id}/mask_N.png`, and the stored response references them as `storage:<key>`.
5. Geometry adds a **cross-class overlap** warning (IoU ≥ `cross_class_iou`, default 0.85). This catches one object that was labelled as two classes.

### Self-hosted SAM (`tools/sam3_server`)
This is a standalone FastAPI app for a CUDA host. It implements `POST /v1/segment` → `{instances:[{prompt, box_xyxy, score, mask_rle}]}` using the official `sam3` package (`build_sam3_image_model`, `Sam3Processor`). It has an optional bearer token and a GPU lock. **It has not been tested against real weights.** The official output tensor formats aren't documented, so `_normalize()` accepts several layouts. Check the first real run. SAM 3 needs Python 3.12+, PyTorch 2.7+, and CUDA 12.6+. The weights are gated under the SAM License.

### Verification so far
- The unit tests (33) cover label-map decoding, RLE round trips, boxes derived from masks, alias merging, the threshold, the VLM Run envelope variants, the judge on VLM Run, and the server's output normalization.
- End-to-end runs on Postgres used a fake VLM Run gateway, including a run where every image failed followed by a retry of the "failed" scope. The Review UI showed masks overlaid correctly.
- **None of this has been checked against the live services yet.**

## 10. Phase 3 notes (dataset versions)

### What goes into a version
- **Only APPROVED boxes.** An image with any box still PENDING or NEEDS_REVIEW is left out entirely, because keeping it with some boxes missing would teach the model those objects are background.
- **Negatives.** An image with no approved boxes is used as a negative only if a human marked it reviewed (`negatives_require_review`, on by default). An AI finding nothing is not trusted as proof the image is empty.
- **Small boxes.** Boxes below `min_box_size_px` are dropped and counted. An image whose boxes were all too small is left out rather than turned into a false negative.
- **Nothing disappears silently.** Every left-out image is counted by reason, with example ids, in `report.images.excluded`. Boxes are clipped to the image and rounded to 0.01 px.

### Splits (`services/splits.py`)
- **Whole groups.** Splits assign whole `split_group`s (a video, or a single image). Group order comes from `sha256(seed:group)`, never from database order. The report recomputes `groups.spanning_splits` from the result (it should always be 0).
- **`balanced` (default).**
  1. If there are enough groups, each non-train split first gets the group closest to its target size.
  2. The remaining groups go largest-first to the split with the largest relative shortfall *after* placement.
  3. Ratios are only as good as group sizes allow. The report warns when a split is more than 10 points off target, or empty.
- **`stable`.** Each group's split is a pure function of (seed, group), so adding data never moves an existing image, for example from test into train, between versions. The ratios are approximate.

### Manifest and reproducibility
- **Manifest.** `datasets/<version_id>/manifest.json` holds the classes (contiguous export indices) plus, per split, every image (id, sha256, storage key, size, group) and its boxes (id, class, xyxy, mask, source, model).
- **Hash.** `manifest_hash = sha256(canonical JSON of schema + classes + splits)`. Config and timestamps are not hashed, so two configs that select identical data are the same version.
- **Idempotent rebuilds.** `(project_id, manifest_hash)` is unique, so rebuilding returns the existing version and exports only the formats it lacks. This meets the Phase 3 exit criterion.
- **Exports read the manifest, not the live tables.** Exports check the manifest hash before writing, and a tampered manifest fails the export. Later edits to annotations never change an existing version.

### Exports (`services/exporters.py`, job type `dataset_build`)
- **Disk.** Images are hard-linked from raw storage (copied only across filesystems), so a 3-format export costs almost no extra disk.
- **Atomic and resumable.** Each format is written to `<fmt>.partial` and renamed when complete. A retried job skips the formats already finished.
- **COCO.** `images/<split>/`, `annotations/instances_<split>.json`. Category ids are 1..N. When `include_masks` is on, SAM masks are written as uncompressed RLE with `iscrowd: 0`; `pycocotools` decodes them exactly.
- **RF-DETR.** `train/ valid/ test/` each hold `_annotations.coco.json` next to the images, in Roboflow style:
  - an unused root category 0, and the classes 1..N under it (RF-DETR's `filter_parent_categories` drops the root);
  - `segmentation: []`;
  - images without boxes are kept as background.

  This was checked against `src/rfdetr/datasets/coco.py` on the `develop` branch. How RF-DETR derives `num_classes` from the file was not read; Phase 4 confirms it with a real training run.
- **YOLO.** `images/<split>/`, `labels/<split>/<id>.txt` (normalized `cls cx cy w h`; an empty file marks a negative), and `data.yaml` with `names`.
- **Download.** `GET /dataset-versions/{id}/download?format=` streams a ZIP (stored, not recompressed) built on the fly, with `manifest.json` and `report.json` included, so it needs no temp file.

### Verified
- **Tests.** 43 pass. The 10 new ones cover split determinism and grouping, stable-split invariance, exclusion reasons, idempotent rebuilds, export contents, ZIP integrity, deletion, and tamper detection.
- **Live stack (Postgres, worker, UI).** 3 real videos were uploaded and extracted to 18 frames, alongside 12 photos. The build exported all three formats; a rebuild returned the same hash; and no video was split across splits.
- **COCO files.** All COCO and RF-DETR JSON files load in `pycocotools`.

## 11. Phase 4 notes (training)

### RF-DETR 1.13 facts that shaped the design
Checked against the `1.13.0` tag source, not the docs; the docs still describe older versions.
- **Training runs on PyTorch Lightning.**
- **`train(**kwargs)` validates its arguments strictly**, so a misspelled option raises an error instead of being ignored.
- **Resolution for Small** must be a multiple of `patch_size × num_windows` = 32.
- **No public epoch callback.** Metrics appear in Lightning's `trainer.callback_metrics` (`val/mAP_50_95`, `val/ema_mAP_50_95`, `val/loss`, …).
- **Checkpoints:**
  - `last.ckpt`: full resume state, written every epoch when `checkpoint_interval != 1`;
  - `checkpoint_best_{regular,ema,total}.pth`;
  - `checkpoint_<epoch>.ckpt` every `checkpoint_interval` epochs.
- **Resuming.** `resume=` restores the epoch and optimizer from `last.ckpt`, and `epochs` counts the total, not extra epochs.
- **Mixed precision.** It's on by default on MPS (`16-mixed`). `amp_dtype=None` forces fp32.

### Process model
- **Subprocess.** The `training` job (queue `gpu`) launches `python -m app.training.runner spec.json`. A crash, an out-of-memory error or a hard kill can't take the worker down, and GPU memory goes back to the OS when the run ends.
- **Reporting.** The runner adds a reporter callback to RF-DETR's Lightning `Trainer` by wrapping `pytorch_lightning.Trainer.__init__`. It reports through tagged JSON lines on stdout: `start`, `progress` (throttled to 2 s), `epoch` (every scalar metric), `stopping`, `done`, `error`. Every other line goes to `train.log` and the log tail in the UI.
- **Checkpoint settings.** `checkpoint_interval = epochs + 1` gives a resume point every epoch without periodic checkpoints piling up on a small disk.
- **Lanes.** The worker runs one thread per lane (`worker_lanes`, default `[["cpu","api"],["gpu"]]`). Only one training run uses the GPU at a time, and annotation and exports keep running beside it.

### Stop / resume / crash
- **After this epoch.** The worker creates a `STOP` file. The reporter sets `trainer.should_stop` at the end of the epoch, so that epoch's `last.ckpt` is still written. If the epoch hasn't finished within `CVF_TRAINING_STOP_GRACE_SECONDS`, the stop escalates to a hard stop.
- **Now.** The worker sends SIGTERM to the trainer's process group, then SIGKILL after 20 s. The run is resumable from the last finished epoch.
- **Cancel from the Jobs page.** This is treated as *now*.
- **Resume.** A new job on the same run continues from `last.ckpt`. Metrics are keyed by `(run, epoch)`, so re-run epochs replace earlier rows rather than duplicating them. A run with no checkpoint yet restarts. A finished run can train longer if its resume checkpoint was kept.
- **Worker crash.**
  - The trainer watches its parent process ID and stops by itself when the worker disappears, so it never keeps the GPU busy.
  - On restart, stale-job recovery fails the job and marks the run *failed, resumable*.
  - Verified live: worker `kill -9` at epoch 2, no orphan process, then resume finished epochs 3–8.
- **Disk.** After success only `checkpoint_best_total.pth` (plus the log and config) is kept, unless `keep_resume_checkpoint` is on.

### Lineage
- **Dataset version.** A run references its dataset version with `ON DELETE RESTRICT`, so a model's training data can't be deleted. Versions built without the RF-DETR format are exported on the fly (hard links).
- **Stored with the run.** The config, resolved device, torch/rfdetr versions, class names (from `training_config.json`) and per-epoch raw metrics are kept with the run.

### Verified
- **Tests.** 51 pass. The 8 new ones run the real subprocess protocol with the synthetic trainer and cover:
  - a full run;
  - stop after the epoch and stop now, each followed by a gap-free resume;
  - a failure, then resume;
  - extending a finished run;
  - cancel and retry from the Jobs page;
  - queue isolation.
- **Live stack (Postgres, two worker lanes, UI).** A second run queued behind the first; stop and resume gave epochs 1–5 and then 6–12; the crash recovery above.

### Not verified yet: needs `pip install -e ".[ml]"` and about 3 GB free
- An actual RF-DETR Small run on MPS, and that `train()` accepts our keyword arguments in 1.13.
- That `on_train_epoch_end` sees validation metrics.
- MPS speed and memory at batch 4 × accumulation 4.

The hardware card reports the readiness state.

## 12. Phase 5 notes (evaluation, registry, inference)

### Evaluation (`services/evaluation.py`, `services/metrics.py`, job type `evaluation`)
- **Test split only.** The job reads the dataset version's verified manifest and scores only `splits.test`; train and val images never enter it, and a test asserts this from the stored predictions. A version without a test split is refused (422).
- **Same weights, same result.** An evaluation is keyed by the weights' SHA-256 and the dataset version, so asking again returns the stored result unless `force` is set.
- **Metrics.**
  - COCO bbox mAP and AR from pycocotools, per-class AP 50:95 and AP 50, and PR curves at IoU 0.5 (from `eval["precision"]`).
  - A threshold sweep (0.05 to 0.95) of precision, recall and F1 at IoU 0.5 with matching class.
  - The recommended threshold is the best F1, with ties going to the higher threshold. If F1 is 0 everywhere, the lowest threshold is used so the confusion matrix isn't empty.
  - A confusion matrix at that threshold with class-agnostic matching and a background row and column.
  - Mean and p95 per-image latency.
- **Predictions are kept.** They are stored as JSONL next to the evaluation for audit.
- **Runs in a subprocess.** Evaluation runs a batch-mode inference host on the `gpu` lane, so it never shares the GPU with a training run.

### Registry (`services/registry.py`)
- **Frozen weights.** Registering hard-links the run's best weights into `projects/<id>/models/<model>/` (copying if a link isn't possible) and refuses duplicate weights (409).
- **Model card.** The card records model kind, hashes, classes, the training config and hardware, the dataset version, manifest hash, split config and annotation lineage, and the test metrics.
- **Stages.** Models are candidate, production or archived.
  - Promotion requires test-split metrics, and promoting a model demotes the previous production one.
  - A production model can't be deleted.
  - A training run with registered models can't be deleted (RESTRICT).
- **Pipeline stages.** The Evaluation and Deployment stages read from the registry.

### Inference (`app/inference/`)
- **Host process (`host.py`).** It loads one model and answers JSON lines over stdin and stdout (serve mode) or writes predictions for a list of images (batch mode). Torch never loads into the API process.
- **Manager (`manager.py`).**
  - Keeps at most one warm host (LRU 1, because of 16 GB unified memory) and serialises requests to it.
  - Restarts the host if it dies; the request that discovers the crash fails and the next one starts a fresh host.
  - Timeouts are 600 s for loading and 120 s per request.
- **Endpoints.**
  - `POST /models/{id}/predict` takes a multipart image.
  - `WS /models/{id}/stream` carries binary JPEG frames, with text `{"threshold": x}` to change the threshold. The browser sends the next frame only after the previous reply, so frames never queue behind a slow model.
  - The frontend downsizes frames to ≤ 640 px. Overlays are drawn in source pixels mapped through `object-fit: contain`.
- **Class colours.** Each class keeps one colour across all charts and overlays, from the validated 8-slot categorical palette; classes beyond 8 share grey.

### The synthetic model
`CVF_TRAINER=fake` now writes a tiny JSON "checkpoint" with per-class hue prototypes learned from the training boxes. `SyntheticPredictor` labels saturated colour blobs by nearest hue, so evaluation and inference produce real, checkable numbers on coloured test scenes. It is labelled *synthetic* everywhere it appears: evaluation, model card, registry and inference. Its scores say nothing about RF-DETR.

### Verified
- **Tests.** 55 pass, 4 of them new. They cover:
  - metric unit tests (perfect, swapped-class and empty predictions; the threshold cutting a low-score false positive);
  - the synthetic predictor;
  - the full chain from evaluation through register, promote, predict, WebSocket streaming and a killed host being replaced;
  - the guards: promotion without test metrics, deleting a production model, and evaluating without a test split.
- **Live stack (scratch Postgres, worker lanes, Vite, headless Chrome).**
  - Two projects went through upload, annotation, dataset, training, evaluation, registry and promotion.
  - The "hard" project has round plates, colour jitter and unlabelled distractors. It gave a non-trivial threshold sweep (recommended 0.65: P 0.93, R 1.0) and false alarms in the background row.
  - In the browser, image inference drew aligned boxes. Video and webcam (Chrome's fake camera) streamed at about 30 FPS with overlays and per-class counts.

### Not verified yet: needs `pip install -e ".[ml]"` and about 3 GB free
- `RfDetrPredictor` loading `checkpoint_best_total.pth` via rfdetr 1.13 and its class-id mapping. RF-DETR's Roboflow-style export adds a root category 0, and the predictor must map back to our class indices; check this on the first real evaluation.
- Real latency and FPS on MPS.
