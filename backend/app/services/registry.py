"""Phase 5: model registry. Registering copies (hard-links) the weights, so a registered model outlives cleanup of
its training run's folder, and writes a model card with the full lineage."""
import uuid

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import (
    DatasetVersion, Evaluation, EvaluationStatus, ModelStage as St, ModelVersion, Project, TrainingRun,
)
from app.models.base import utcnow
from app.services.errors import Conflict, Invalid, NotFound
from app.services.evaluation import best_weights, sha256_file, weights_kind
from app.services.exporters import place
from app.storage import StorageBackend
from app.storage.base import project_prefix


def get(db: Session, owner_id, mid: uuid.UUID) -> ModelVersion:
    m = db.execute(select(ModelVersion).join(Project, Project.id == ModelVersion.project_id).where(
        ModelVersion.id == mid, Project.owner_id == owner_id)).scalar_one_or_none()
    if m is None:
        raise NotFound("model not found")
    return m


def _card(project, r: TrainingRun, v: DatasetVersion, ev: Evaluation | None, kind: str, sha: str, size: int) -> dict:
    return {
        "model": {"type": project.model_type, "kind": kind, "weights_sha256": sha, "weights_bytes": size,
                  "synthetic": kind == "synthetic"},
        "classes": r.class_names,
        "training": {"run": r.number, "config": r.config, "device": r.device, "hardware": r.hardware,
                     "epochs_done": r.epochs_done, "early_stopped": r.early_stopped, "best_val_map50_95": r.best_metric,
                     "best_epoch": r.best_epoch, "train_seconds": round(r.train_seconds, 1), "resumes": r.resumes},
        "dataset": {"version": v.version, "manifest_hash": v.manifest_hash, "counts": v.counts,
                    "split_config": {k: v.config.get(k) for k in ("splits", "seed", "split_strategy")},
                    "annotation_lineage": v.report.get("lineage", []), "boxes_edited_by_human": v.report.get("boxes", {}).get("edited_by_human")},
        "evaluation": None if ev is None else {
            "id": str(ev.id), "split": ev.split, "images": ev.num_images, "summary": ev.metrics.get("summary"),
            "recommended_threshold": ev.metrics.get("recommended_threshold"), "at_threshold": ev.metrics.get("at_threshold")},
    }


def register(db: Session, storage: StorageBackend, r: TrainingRun, evaluation_id: uuid.UUID | None, name: str, note: str) -> ModelVersion:
    src = best_weights(storage, r)
    sha = sha256_file(src)
    dup = db.execute(select(ModelVersion).where(ModelVersion.project_id == r.project_id, ModelVersion.weights_sha256 == sha)).scalars().first()
    if dup:
        raise Conflict(f"these weights are already registered as v{dup.version}")
    ev = None
    q = select(Evaluation).where(Evaluation.training_run_id == r.id, Evaluation.weights_sha256 == sha,
                                 Evaluation.status == EvaluationStatus.SUCCEEDED)
    if evaluation_id:
        ev = db.execute(q.where(Evaluation.id == evaluation_id)).scalar_one_or_none()
        if ev is None:
            raise Invalid("that evaluation isn't a finished evaluation of this run's current best weights")
    else:
        ev = db.execute(q.order_by(Evaluation.created_at.desc())).scalars().first()
    project = db.get(Project, r.project_id)
    v = db.get(DatasetVersion, r.dataset_version_id)
    n = (db.execute(select(func.max(ModelVersion.version)).where(ModelVersion.project_id == r.project_id)).scalar() or 0) + 1
    mid = uuid.uuid4()
    key = f"{project_prefix(r.project_id)}/models/{mid}/weights{src.suffix}"
    size = place(src, storage.local_path(key))
    kind = weights_kind(src)
    m = ModelVersion(id=mid, project_id=r.project_id, version=n, name=name or f"{project.name} v{n}", note=note,
                     training_run_id=r.id, evaluation_id=ev.id if ev else None, model_type=project.model_type, kind=kind,
                     weights_key=key, weights_sha256=sha, weights_bytes=size, class_names=r.class_names,
                     test_map50_95=ev.map50_95 if ev else None, test_map50=ev.map50 if ev else None,
                     recommended_threshold=ev.metrics.get("recommended_threshold") if ev else None,
                     card=_card(project, r, v, ev, kind, sha, size))
    db.add(m)
    try:
        db.commit()
    except IntegrityError as e:
        db.rollback()
        storage.delete_prefix(f"{project_prefix(r.project_id)}/models/{mid}")
        raise Conflict("another registration finished at the same moment; try again") from e
    return m


def promote(db: Session, m: ModelVersion) -> ModelVersion:
    if m.test_map50_95 is None:
        raise Invalid("evaluate this model on the test split before promoting it to production")
    for other in db.execute(select(ModelVersion).where(ModelVersion.project_id == m.project_id,
                                                       ModelVersion.stage == St.PRODUCTION).with_for_update()).scalars():
        other.stage = St.CANDIDATE
    m.stage, m.promoted_at = St.PRODUCTION, utcnow()
    db.commit()
    return m


def set_stage(db: Session, m: ModelVersion, stage: str) -> ModelVersion:
    if stage == "production":
        return promote(db, m)
    m.stage = St(stage)
    db.commit()
    return m


def delete(db: Session, m: ModelVersion, storage: StorageBackend) -> None:
    if m.stage == St.PRODUCTION:
        raise Conflict("this is the production model; promote another one or archive it first")
    storage.delete_prefix(f"{project_prefix(m.project_id)}/models/{m.id}")
    db.delete(m)
    db.commit()


def production(db: Session, project_id) -> ModelVersion | None:
    return db.execute(select(ModelVersion).where(ModelVersion.project_id == project_id, ModelVersion.stage == St.PRODUCTION)).scalar_one_or_none()
