"""Phase 4: training runs. A run trains one model on one frozen dataset version; it can be stopped after an epoch (or
immediately) and resumed from its last checkpoint, any number of times."""
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.jobs.queue import TERMINAL, enqueue, request_cancel
from app.models import (
    DatasetVersion, DatasetVersionStatus, Job, JobStatus, JobType, PipelineStage, Project, TrainingMetric, TrainingRun,
    TrainingStatus as T,
)
from app.models.base import utcnow
from app.schemas.configs import TrainingConfig
from app.services.errors import Conflict, Invalid, NotFound
from app.services.hardware import hardware
from app.storage import StorageBackend
from app.storage.base import project_prefix

ACTIVE = (T.QUEUED, T.RUNNING, T.STOPPING)
RESUME_FILE = "last.ckpt"
BEST_FILE = "checkpoint_best_total.pth"

# Trainers log metrics under different names (and versions rename them); normalise to a few stable keys.
METRIC_KEYS = {
    "map50_95": ("val/mAP_50_95", "val/map", "val_mAP_50_95", "metrics/mAP50-95"),
    "map50_95_ema": ("val/ema_mAP_50_95", "val/ema_map"),
    "map50": ("val/mAP_50", "val/map_50", "val_mAP_50", "metrics/mAP50"),
    "map50_ema": ("val/ema_mAP_50", "val/ema_map_50"),
    "train_loss": ("train/loss", "train/loss_epoch", "train_loss", "loss"),
    "val_loss": ("val/loss", "val_loss"),
}


def normalise_metrics(raw: dict) -> dict:
    out = {}
    for k, cands in METRIC_KEYS.items():
        for c in cands:
            if c in raw:
                out[k] = raw[c]
                break
    best = [out[k] for k in ("map50_95", "map50_95_ema") if k in out]
    if best:
        out["best_map50_95"] = max(best)  # RF-DETR keeps whichever of regular / EMA weights scores higher
    return out


def effective_config(project: Project) -> TrainingConfig:
    return TrainingConfig.model_validate(project.training_config or {})


def get_run(db: Session, owner_id, run_id: uuid.UUID) -> TrainingRun:
    r = db.execute(select(TrainingRun).join(Project, Project.id == TrainingRun.project_id).where(
        TrainingRun.id == run_id, Project.owner_id == owner_id)).scalar_one_or_none()
    if r is None:
        raise NotFound("training run not found")
    return r


def _enqueue(db: Session, r: TrainingRun, title: str) -> Job:
    job = enqueue(db, type=JobType.TRAINING.value, stage=PipelineStage.MODEL_TRAINING, project_id=r.project_id,
                  title=title, payload={"run_id": str(r.id)}, queue="gpu", total_items=r.epochs_total, max_attempts=1)
    r.job_id = job.id
    r.status, r.stop_mode, r.error = T.QUEUED, None, None
    r.live = {"phase": "queued"}
    return job


def start_run(db: Session, project: Project, version_id: uuid.UUID, cfg: TrainingConfig, note: str) -> tuple[TrainingRun, Job]:
    v = db.get(DatasetVersion, version_id)
    if v is None or v.project_id != project.id:
        raise NotFound("dataset version not found in this project")
    if v.status != DatasetVersionStatus.READY:
        raise Conflict(f"dataset v{v.version} is {v.status.value}; wait for its export to finish")
    hw = hardware()
    if not hw["ready"]:
        raise Invalid("Training isn't ready on this machine: " + "; ".join(c["message"] for c in hw["checks"] if c["level"] == "error"))
    project.training_config = cfg.model_dump()  # what you trained with becomes the project default
    n = (db.execute(select(func.max(TrainingRun.number)).where(TrainingRun.project_id == project.id)).scalar() or 0) + 1
    rid = uuid.uuid4()
    r = TrainingRun(id=rid, project_id=project.id, dataset_version_id=v.id, number=n, note=note, model_type=project.model_type,
                    config=cfg.model_dump(), epochs_total=cfg.epochs, output_prefix=f"{project_prefix(project.id)}/checkpoints/{rid}",
                    class_names=[c["name"] for c in v.class_snapshot])
    db.add(r)
    db.flush()
    job = _enqueue(db, r, f"Train run #{n} on dataset v{v.version} ({cfg.epochs} epochs)")
    db.commit()
    return r, job


def stop_run(db: Session, r: TrainingRun, mode: str) -> TrainingRun:
    if mode not in ("after_epoch", "now"):
        raise Invalid("mode must be after_epoch or now")
    job = db.get(Job, r.job_id) if r.job_id else None
    if r.status == T.QUEUED:
        if job and job.status not in TERMINAL:
            request_cancel(db, job)
        r.status, r.live = T.STOPPED, {}
        r.finished_at = utcnow()
    elif r.status in (T.RUNNING, T.STOPPING):
        r.status, r.stop_mode = T.STOPPING, "now" if mode == "now" or r.stop_mode == "now" else "after_epoch"
    else:
        raise Conflict(f"run is {r.status.value}")
    db.commit()
    return r


def can_resume(storage: StorageBackend, r: TrainingRun) -> bool:
    return storage.exists(f"{r.output_prefix}/{RESUME_FILE}")


def resume_run(db: Session, r: TrainingRun, storage: StorageBackend, epochs: int | None) -> Job:
    if r.status in ACTIVE:
        raise Conflict(f"run is already {r.status.value}")
    if epochs is not None:
        if epochs <= r.epochs_done:
            raise Invalid(f"epochs must be more than the {r.epochs_done} already trained")
        r.epochs_total = epochs
        r.config = {**r.config, "epochs": epochs}
    has_ckpt = can_resume(storage, r)
    if r.status == T.SUCCEEDED and (not has_ckpt or epochs is None):
        raise Conflict("this run finished; to train it longer, keep its resume checkpoint and give a higher epoch count"
                       if not has_ckpt else "give a higher epoch count to continue a finished run")
    if not hardware()["ready"]:
        raise Invalid("Training isn't ready on this machine; see the hardware checks")
    r.resumes += 1
    what = f"resume from epoch {r.epochs_done}" if has_ckpt else "restart (no checkpoint yet)"
    job = _enqueue(db, r, f"Train run #{r.number}: {what} to {r.epochs_total} epochs")
    db.commit()
    return job


def delete_run(db: Session, r: TrainingRun, storage: StorageBackend) -> None:
    if r.status in ACTIVE:
        raise Conflict("stop the run before deleting it")
    from app.models import ModelVersion  # noqa: PLC0415
    if n := db.execute(select(func.count()).select_from(ModelVersion).where(ModelVersion.training_run_id == r.id)).scalar_one():
        raise Conflict(f"{n} registered model(s) came from this run; delete them from the registry first")
    storage.delete_prefix(r.output_prefix)
    db.delete(r)
    db.commit()


def metrics(db: Session, r: TrainingRun) -> list[dict]:
    rows = db.execute(select(TrainingMetric).where(TrainingMetric.run_id == r.id).order_by(TrainingMetric.epoch)).scalars()
    return [{"epoch": m.epoch, **normalise_metrics(m.metrics), "raw": m.metrics} for m in rows]


def sync_from_job(db: Session, job: Job) -> None:
    """Keep the run in step when its job is cancelled or retried from the generic Jobs page."""
    rid = job.payload.get("run_id")
    r = db.get(TrainingRun, uuid.UUID(rid)) if rid else None
    if r is None or r.job_id != job.id:
        return
    if job.status == JobStatus.CANCELLED and r.status == T.QUEUED:
        r.status, r.finished_at = T.STOPPED, utcnow()
    elif job.cancel_requested and r.status == T.RUNNING:
        r.status, r.stop_mode = T.STOPPING, "now"
    elif job.status == JobStatus.FAILED and r.status in ACTIVE:  # e.g. the worker died mid-run
        r.status, r.finished_at, r.live = T.FAILED, utcnow(), {}
        r.error = "The worker stopped while this run was training. Resume continues from the last finished epoch."
    elif job.status == JobStatus.QUEUED and r.status not in ACTIVE:
        r.status, r.stop_mode, r.error = T.QUEUED, None, None
    db.commit()


def version_in_use(db: Session, version_id) -> int:
    return db.execute(select(func.count()).select_from(TrainingRun).where(TrainingRun.dataset_version_id == version_id)).scalar_one()
