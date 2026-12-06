"""Phase 5: evaluate a trained model on its dataset version's held-out TEST split."""
import hashlib
import uuid
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.jobs.queue import enqueue
from app.models import (
    DatasetVersion, Evaluation, EvaluationStatus as E, Job, JobType, PipelineStage, Project, TrainingRun, TrainingStatus,
)
from app.services.errors import Conflict, Invalid, NotFound
from app.services.training import BEST_FILE
from app.storage import StorageBackend


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_kind(p: Path) -> str:
    """Synthetic checkpoints are small JSON files; anything else is an RF-DETR checkpoint."""
    with open(p, "rb") as f:
        return "synthetic" if f.read(1) == b"{" else "rfdetr"


def best_weights(storage: StorageBackend, r: TrainingRun) -> Path:
    if r.status not in (TrainingStatus.SUCCEEDED, TrainingStatus.STOPPED, TrainingStatus.FAILED) or "best" not in r.files:
        raise Conflict(f"run #{r.number} has no finished best checkpoint yet")
    p = storage.local_path(f"{r.output_prefix}/{BEST_FILE}")
    if not p.exists():
        raise Conflict("the best checkpoint file is missing")
    return p


def start(db: Session, storage: StorageBackend, r: TrainingRun, force: bool = False) -> tuple[Evaluation, Job | None, bool]:
    w = best_weights(storage, r)
    v = db.get(DatasetVersion, r.dataset_version_id)
    if not v.counts.get("test_images"):
        raise Invalid(f"dataset v{v.version} has no test split, so there is nothing held out to evaluate on. "
                      "Build a version with a test ratio above 0.")
    sha = sha256_file(w)
    prev = db.execute(select(Evaluation).where(Evaluation.training_run_id == r.id, Evaluation.weights_sha256 == sha,
                                               Evaluation.status.in_((E.QUEUED, E.RUNNING, E.SUCCEEDED)))
                      .order_by(Evaluation.created_at.desc())).scalars().first()
    if prev and not force:
        return prev, None, True  # same weights, same frozen test split: same numbers
    ev = Evaluation(project_id=r.project_id, training_run_id=r.id, dataset_version_id=v.id, split="test",
                    model_kind=weights_kind(w), weights_sha256=sha, num_images=v.counts["test_images"])
    db.add(ev)
    db.flush()
    job = enqueue(db, type=JobType.EVALUATION.value, stage=PipelineStage.EVALUATION, project_id=r.project_id,
                  title=f"Evaluate run #{r.number} on dataset v{v.version} test split ({ev.num_images} images)",
                  payload={"evaluation_id": str(ev.id)}, queue="gpu", total_items=ev.num_images, max_attempts=2)
    ev.job_id = job.id
    db.commit()
    return ev, job, False


def get(db: Session, owner_id, eid: uuid.UUID) -> Evaluation:
    ev = db.execute(select(Evaluation).join(Project, Project.id == Evaluation.project_id).where(
        Evaluation.id == eid, Project.owner_id == owner_id)).scalar_one_or_none()
    if ev is None:
        raise NotFound("evaluation not found")
    return ev
