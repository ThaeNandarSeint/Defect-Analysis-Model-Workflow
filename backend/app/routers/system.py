from fastapi import APIRouter
from sqlalchemy import func, select, text

from app.models import DatasetImage, Job, JobStatus, Project, Video
from app.routers.deps import DB, CurrentUser
from app.services.system import system_info

router = APIRouter(tags=["system"])


@router.get("/health")
def health(db: DB):
    db.execute(text("SELECT 1"))
    return {"status": "ok"}


@router.get("/system/info")
def info():
    return system_info()


@router.get("/dashboard/summary")
def dashboard(db: DB, user: CurrentUser):
    pids = select(Project.id).where(Project.owner_id == user.id, Project.archived.is_(False))
    count = lambda model, *w: db.execute(select(func.count()).select_from(model).where(*w)).scalar_one()  # noqa: E731
    return {
        "projects": count(Project, Project.id.in_(pids)),
        "images": count(DatasetImage, DatasetImage.project_id.in_(pids)),
        "videos": count(Video, Video.project_id.in_(pids)),
        "jobs_active": count(Job, Job.project_id.in_(pids), Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING])),
        "jobs_failed": count(Job, Job.project_id.in_(pids), Job.status == JobStatus.FAILED),
    }
