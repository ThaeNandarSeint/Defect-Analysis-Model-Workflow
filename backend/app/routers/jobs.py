import uuid

from fastapi import APIRouter, Query
from sqlalchemy import select

from app.jobs import queue
from app.models import Job, JobStatus, Project, Video, VideoStatus
from app.routers.deps import DB, CurrentUser
from app.schemas.api import JobOut
from app.services import projects as psvc
from app.services.errors import Conflict, NotFound
from app.services import training as training_svc
from app.services.ingest import job_out

router = APIRouter(tags=["jobs"])


def _owned_job(db, user, job_id: uuid.UUID) -> Job:
    job = db.execute(
        select(Job).join(Project, Project.id == Job.project_id).where(Job.id == job_id, Project.owner_id == user.id)
    ).scalar_one_or_none()
    if job is None:
        raise NotFound("job not found")
    return job


@router.get("/jobs", response_model=list[JobOut])
def list_all_jobs(db: DB, user: CurrentUser, status: JobStatus | None = None, limit: int = Query(50, le=500)):
    q = select(Job).join(Project, Project.id == Job.project_id).where(Project.owner_id == user.id)
    if status:
        q = q.where(Job.status == status)
    return [job_out(j) for j in db.execute(q.order_by(Job.created_at.desc()).limit(limit)).scalars()]


@router.get("/projects/{project_id}/jobs", response_model=list[JobOut])
def list_jobs(project_id: uuid.UUID, db: DB, user: CurrentUser, limit: int = Query(100, le=500)):
    psvc.get_project(db, user, project_id)
    q = select(Job).where(Job.project_id == project_id).order_by(Job.created_at.desc()).limit(limit)
    return [job_out(j) for j in db.execute(q).scalars()]


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: uuid.UUID, db: DB, user: CurrentUser):
    return job_out(_owned_job(db, user, job_id))


@router.post("/jobs/{job_id}/cancel", response_model=JobOut)
def cancel_job(job_id: uuid.UUID, db: DB, user: CurrentUser):
    job = _owned_job(db, user, job_id)
    try:
        queue.request_cancel(db, job)
    except queue.JobError as e:
        raise Conflict(str(e)) from None
    if job.type == "training":
        training_svc.sync_from_job(db, job)
    if job.status == JobStatus.CANCELLED and (vid := job.payload.get("video_id")):
        v = db.get(Video, uuid.UUID(vid))
        if v and v.status == VideoStatus.QUEUED:
            v.status = VideoStatus.UPLOADED
            db.commit()
    return job_out(job)


@router.post("/jobs/{job_id}/retry", response_model=JobOut)
def retry_job(job_id: uuid.UUID, db: DB, user: CurrentUser):
    job = _owned_job(db, user, job_id)
    try:
        queue.retry(db, job)
    except queue.JobError as e:
        raise Conflict(str(e)) from None
    if job.type == "training":
        training_svc.sync_from_job(db, job)
    if vid := job.payload.get("video_id"):
        v = db.get(Video, uuid.UUID(vid))
        if v:
            v.status = VideoStatus.QUEUED
            db.commit()
    return job_out(job)
