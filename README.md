# CV Model Factory

This is a local-first platform that turns raw images and videos into trained object detectors. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design, the model-integration constraints, and the phased plan.

## Status

- **Phase 1 is complete.** It covers projects, classes, and typed settings; image, ZIP, and video uploads; frame extraction with near-duplicate and blur filtering; dataset stats; and the background job queue with cancel, retry, and crash recovery.
- **Phase 2 is complete.** Auto-annotation runs through three providers: Qwen via DashScope, VLM Run detection, and SAM 3.1, either through the VLM Run gateway or a self-hosted server. It also covers geometric validation, an independent VLM judge, storage of raw provider responses, and the Annotate and Review UI (box editor, mask overlay, approve/reject, bulk approve).
- **Phase 3 is complete.** The **Datasets** tab builds immutable dataset versions from approved boxes. It covers grouped train/val/test splits (a video never straddles splits), a class-balance report, and COCO, YOLO and RF-DETR exports, downloadable as ZIPs. Building again with the same data returns the same version, matched by manifest hash.
- **Phase 4 is complete, but not yet run with the real model.** The **Training** tab:
  - checks the hardware (MPS, CUDA or CPU) and whether the machine is ready to train;
  - trains RF-DETR Small in the background on its own worker lane, with live epoch and batch progress, mAP and loss charts, and an ETA;
  - can stop a run after the current epoch or immediately, resume it from its last checkpoint, and train a finished run longer.

  It has only been verified with the built-in synthetic trainer, because the real one needs `rfdetr[train]` and PyTorch (about 1 GB installed, plus checkpoints) and there wasn't enough free disk (see *Training* below).
- **Phase 5 is complete, but verified only with the synthetic model.**
  - **Evaluation** runs a training run's best weights over the *test split* of its frozen dataset version only. It reports COCO mAP (pycocotools), per-class AP, precision/recall curves, a precision/recall/F1 sweep with a recommended confidence threshold, a confusion matrix and latency.
  - **Models** is the registry. Weights are frozen with a model card (run, dataset hash, test metrics). Only a test-evaluated model can be promoted, and there is one production model per project.
  - **Inference** tries a model on an image, a video file or the webcam, with box overlays, a confidence slider, FPS and timings.

  RF-DETR inference uses the same code path but hasn't been run yet, for the same reason as training.

## Prerequisites

- Python 3.12. Don't use the system default 3.15, because PyTorch and RF-DETR don't support it.
- Node 22 and pnpm.
- PostgreSQL 17, from Homebrew or `docker compose up -d db`.
- Optional: `brew install ffmpeg`. Without it, the backend uses OpenCV's bundled decoders and gets video metadata from OpenCV.
- **Free disk space:** about 2 GB is enough for Phase 1. Phases 2 to 5 need about 20–30 GB.

## AI provider keys

Pick a provider per project in **Annotate → Settings**. Only the keys for the providers you use are needed. Put them in `.env` in the repository root.

| Provider | Annotator | Judge | Environment variables |
|---|---|---|---|
| Qwen (DashScope) | `qwen3-vl-plus` and others | `qwen-vl-max` | `DASHSCOPE_API_KEY` |
| VLM Run | `od` / `detect` (fixed COCO-style vocabulary) | chat VQA models, e.g. `qwen/qwen3.8-27b` | `VLMRUN_API_KEY` |
| SAM 3.1 via VLM Run | `facebook/sam3.1`, open vocabulary, with masks | not allowed (SAM can't judge) | `VLMRUN_API_KEY` |
| SAM 3 / 3.1 self-hosted | your CUDA server, see [tools/sam3_server](tools/sam3_server/README.md) | not allowed | `SAM_REMOTE_URL`, optional `SAM_REMOTE_TOKEN` |

The Annotate page lists any variables that are missing for the current settings, and a run can't start without them. The SAM detector derives boxes from the masks it returns. It can store the masks as COCO RLE and shows them in Review (**Masks** toggle).

DashScope setup:

```bash
DASHSCOPE_API_KEY=sk-...
# Region (default is Singapore/international):
# CVF_DASHSCOPE_BASE_URL=https://dashscope-intl.aliyuncs.com/compatible-mode/v1   # Singapore
# CVF_DASHSCOPE_BASE_URL=https://dashscope-us.aliyuncs.com/compatible-mode/v1     # Virginia
# CVF_DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1        # Beijing
```

Restart the API and the worker after changing it. The key is read from the environment only: it's never stored in the database, included in saved provider requests, or returned by the API.

Default models are `qwen3-vl-plus` (annotator) and `qwen-vl-max` (judge). You can change them per project in **Annotate → Settings**. The judge must be a different model from the annotator. Model availability differs by region, so check your DashScope console.

## Training

Training needs about 3 GB of free disk on top of the base install: ~1 GB for the libraries, ~0.1 GB for pretrained weights, and up to ~1 GB of checkpoints while a run is going.

```bash
cd backend && .venv/bin/pip install --no-cache-dir -e ".[ml]"   # PyTorch + rfdetr[train]
```

Then open **Training** and click the refresh icon on the hardware card. On Apple Silicon the device shows as MPS.

- **Weights.** Pretrained weights download on the first run into `data/models/`; change this with `CVF_MODEL_CACHE_DIR`.
- **Checkpoints.** They live under `data/projects/<id>/checkpoints/<run>/`. After a successful run only the best weights are kept, unless you tick *Keep resume checkpoint when done*.
- **Trying it without PyTorch.** `CVF_TRAINER=fake` (with `CVF_FAKE_EPOCH_SECONDS`) runs a synthetic trainer through the whole pipeline. No model is trained, and the UI says so.

## Evaluation, registry and inference

- **Evaluate.** In **Evaluation**, pick a finished run and click *Evaluate on test split*. The metrics use only images from the version's test split; a version built with a 0 % test split can't be evaluated. The same weights on the same split return the stored result.
- **Register and promote.** *Register model* copies the best weights into the registry with a model card. In **Models**, *Promote* makes a model the production one; the previous one goes back to candidate.
- **Try it.** **Inference** defaults to the production model. Video and webcam frames are downscaled to 640 px and sent one at a time over a WebSocket; the next frame goes only after the previous result is back, so the frame rate follows the model's speed. Frames go only to the local API.
- **Model process.** Each model runs in its own process (`app.inference.host`), started on first use and kept warm, one at a time. It is restarted automatically if it crashes. `POST /api/v1/inference/unload` frees its memory.

## First-time setup

```bash
cp .env.example .env

# Database (pick one)
brew services start postgresql@17 && createuser -s cvfactory && createdb -O cvfactory cvfactory
# or: docker compose up -d db

# Backend
cd backend
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/alembic upgrade head   # also upgrades an existing Phase 1 database
.venv/bin/pytest -q              # runs on SQLite with mocked providers; no keys or Postgres needed

# Frontend
cd ../frontend && pnpm install
```

## Running

Run each of these in its own terminal:

```bash
cd backend  && .venv/bin/uvicorn app.main:app --reload --port 8000   # API docs: http://localhost:8000/docs
cd backend  && .venv/bin/python -m app.worker                        # background jobs
cd frontend && pnpm dev --port 5174                                  # UI: http://localhost:5174
```

- The UI uses port 5174 because 5173 is used by another local project on this machine. The dev server proxies `/api` to `localhost:8000`; set `VITE_API_URL` to point it somewhere else.
- The worker must run natively, not in Docker, so training can use Apple MPS.
- **Lanes.** By default one worker process runs two lanes, as threads: `cpu+api` (uploads, frame extraction, annotation, exports) and `gpu` (training, one run at a time). A long training run never blocks the rest. `--queues gpu` runs a single lane.
- **More workers.** You can run more than one worker; jobs are claimed with `SELECT … FOR UPDATE SKIP LOCKED`.

## Schema changes

Each phase adds an Alembic migration. To create one:

```bash
.venv/bin/alembic revision --autogenerate -m "<message>"
```
