"""Postgres-backed durable job queue (SELECT ... FOR UPDATE SKIP LOCKED)."""
import uuid
from datetime import timedelta

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models import Job, JobStatus, PipelineStage
from app.models.base import utcnow

TERMINAL = {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}
MAX_LOG_LINES = 200


class JobError(Exception):
    pass


def enqueue(
    db: Session, *, type: str, stage: PipelineStage, project_id: uuid.UUID | None, title: str,
    payload: dict, queue: str = "cpu", total_items: int = 0, max_attempts: int = 3,
) -> Job:
    job = Job(
        type=type, stage=stage, project_id=project_id, title=title, payload=payload, queue=queue,
        total_items=total_items, max_attempts=max_attempts, status=JobStatus.QUEUED, log=[], result={},
    )
    db.add(job)
    db.flush()
    return job


def claim_next(db: Session, worker_id: str, queues: list[str]) -> Job | None:
    stmt = (
        select(Job)
        .where(Job.status == JobStatus.QUEUED, Job.queue.in_(queues))
        .order_by(Job.created_at)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    job = db.execute(stmt).scalar_one_or_none()
    if job is None:
        return None
    now = utcnow()
    job.status = JobStatus.RUNNING
    job.attempts += 1
    job.worker_id = worker_id
    job.started_at = now
    job.heartbeat_at = now
    job.finished_at = None
    job.error = None
    db.commit()
    return job


def recover_stale(db: Session, stale_after_s: float) -> int:
    """Re-queue RUNNING jobs whose worker stopped heartbeating (crash / kill -9)."""
    cutoff = utcnow() - timedelta(seconds=stale_after_s)
    stale = db.execute(
        select(Job).where(Job.status == JobStatus.RUNNING, Job.heartbeat_at < cutoff).with_for_update(skip_locked=True)
    ).scalars().all()
    for job in stale:
        if job.cancel_requested:
            job.status = JobStatus.CANCELLED
            job.finished_at = utcnow()
        elif job.attempts >= job.max_attempts:
            job.status = JobStatus.FAILED
            job.error = (job.error or "") + "\nworker lost heartbeat; max attempts reached"
            job.finished_at = utcnow()
        else:
            job.status = JobStatus.QUEUED
            append_log(job, "worker lost heartbeat; re-queued")
    db.commit()
    if any(j.type == "training" for j in stale):
        from app.services.training import sync_from_job  # noqa: PLC0415 - avoid import cycle
        for j in stale:
            if j.type == "training":
                sync_from_job(db, j)
    return len(stale)


def append_log(job: Job, line: str) -> None:
    entry = {"ts": utcnow().isoformat(), "msg": line}
    job.log = (list(job.log or []) + [entry])[-MAX_LOG_LINES:]


def request_cancel(db: Session, job: Job) -> Job:
    if job.status in TERMINAL:
        raise JobError(f"job is already {job.status.value}")
    if job.status == JobStatus.QUEUED:
        job.status = JobStatus.CANCELLED
        job.finished_at = utcnow()
    job.cancel_requested = True
    append_log(job, "cancel requested")
    db.commit()
    return job


def retry(db: Session, job: Job) -> Job:
    if job.status not in {JobStatus.FAILED, JobStatus.CANCELLED}:
        raise JobError("only failed or cancelled jobs can be retried")
    job.status = JobStatus.QUEUED
    job.cancel_requested = False
    job.error = None
    job.finished_at = None
    job.max_attempts = max(job.max_attempts, job.attempts + 1)
    append_log(job, "retry requested")
    db.commit()
    return job


def heartbeat(db: Session, job_id: uuid.UUID) -> bool:
    """Returns cancel_requested so long-running handlers can stop cooperatively."""
    db.execute(update(Job).where(Job.id == job_id).values(heartbeat_at=utcnow()))
    db.commit()
    return bool(db.execute(select(Job.cancel_requested).where(Job.id == job_id)).scalar())
