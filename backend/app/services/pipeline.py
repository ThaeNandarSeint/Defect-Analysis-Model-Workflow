import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Annotation, AnnotationStatus, DatasetImage, Job, JobStatus, PipelineStage
from app.schemas.api import PipelineOut, StageStatus

STAGES: list[tuple[PipelineStage, str, int]] = [
    (PipelineStage.DATA_COLLECTION, "Data Collection", 1),
    (PipelineStage.AUTO_ANNOTATION, "Auto Annotation", 2),
    (PipelineStage.AI_VALIDATION, "AI Validation", 2),
    (PipelineStage.DATASET_GENERATION, "Dataset Generation", 3),
    (PipelineStage.MODEL_TRAINING, "Model Training", 4),
    (PipelineStage.EVALUATION, "Evaluation", 5),
    (PipelineStage.DEPLOYMENT, "Deployment", 5),
]
IMPLEMENTED_PHASE = 5


def project_pipeline(db: Session, project_id: uuid.UUID) -> PipelineOut:
    jobs = db.execute(select(Job).where(Job.project_id == project_id).order_by(Job.created_at)).scalars().all()
    n_images = db.execute(select(func.count()).select_from(DatasetImage).where(DatasetImage.project_id == project_id)).scalar_one()
    out: list[StageStatus] = []
    for stage, label, phase in STAGES:
        sj = [j for j in jobs if j.stage == stage]
        st = StageStatus(stage=stage, label=label, phase=phase, available=phase <= IMPLEMENTED_PHASE, status="not_started")
        if not st.available:
            st.status = "locked"
        if sj:
            st.total_items = sum(j.total_items for j in sj)
            st.processed_items = sum(j.processed_items for j in sj)
            st.succeeded_items = sum(j.succeeded_items for j in sj)
            st.failed_items = sum(j.failed_items for j in sj)
            st.active_jobs = sum(j.status in (JobStatus.QUEUED, JobStatus.RUNNING) for j in sj)
            st.last_job_id = sj[-1].id
            durations = [(j.finished_at - j.started_at).total_seconds() for j in sj if j.started_at and j.finished_at]
            st.duration_s = sum(durations) if durations else None
            statuses = {j.status for j in sj}
            if JobStatus.RUNNING in statuses:
                st.status = "running"
            elif JobStatus.QUEUED in statuses:
                st.status = "queued"
            elif JobStatus.FAILED in statuses:
                st.status = "partial" if JobStatus.SUCCEEDED in statuses else "failed"
            else:
                st.status = "succeeded"
        if stage == PipelineStage.DATA_COLLECTION:
            # Direct image uploads don't create jobs; count the pool itself.
            st.succeeded_items = max(st.succeeded_items, n_images)
            st.processed_items = max(st.processed_items, n_images)
            st.total_items = max(st.total_items, st.processed_items)
            if st.status == "not_started" and n_images:
                st.status = "succeeded"
        if stage == PipelineStage.AI_VALIDATION:
            _validation_stage(db, project_id, st, out[-1] if out else None)
        if stage == PipelineStage.DEPLOYMENT:
            # Deployment = a model promoted to production in the registry (no job of its own).
            from app.models import ModelStage, ModelVersion  # noqa: PLC0415
            n = db.execute(select(func.count()).select_from(ModelVersion).where(ModelVersion.project_id == project_id)).scalar_one()
            prod = db.execute(select(func.count()).select_from(ModelVersion).where(
                ModelVersion.project_id == project_id, ModelVersion.stage == ModelStage.PRODUCTION)).scalar_one()
            st.total_items, st.processed_items, st.succeeded_items = n, n, prod
            st.status = "succeeded" if prod else "needs_review" if n else "not_started"
        out.append(st)
    return PipelineOut(project_id=project_id, stages=out)


def _validation_stage(db: Session, project_id: uuid.UUID, st: StageStatus, annotate: StageStatus | None) -> None:
    """Validation runs inside annotation jobs; its state is the state of the annotations themselves."""
    counts = dict(db.execute(select(Annotation.status, func.count()).where(Annotation.project_id == project_id)
                             .group_by(Annotation.status)).all())
    total = sum(counts.values())
    open_n = counts.get(AnnotationStatus.PENDING, 0) + counts.get(AnnotationStatus.NEEDS_REVIEW, 0)
    st.total_items = total
    st.succeeded_items = counts.get(AnnotationStatus.APPROVED, 0)
    st.failed_items = counts.get(AnnotationStatus.REJECTED, 0)
    st.processed_items = total - open_n
    st.duration_s = annotate.duration_s if annotate else None
    if annotate and annotate.status in ("running", "queued"):
        st.status, st.active_jobs = annotate.status, annotate.active_jobs
    elif not total:
        st.status = "not_started"
    else:
        st.status = "needs_review" if open_n else "succeeded"
