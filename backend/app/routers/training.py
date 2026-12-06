import uuid
from datetime import datetime

from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from app.models import DatasetVersion, Job, TrainingRun
from app.routers.deps import DB, CurrentUser, Storage
from app.schemas.api import JobOut
from app.schemas.configs import TrainingConfig
from app.services import projects as psvc, training as svc
from app.services.errors import NotFound
from app.services.hardware import hardware
from app.services.ingest import job_out

router = APIRouter(tags=["training"])


class RunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    project_id: uuid.UUID
    dataset_version_id: uuid.UUID
    job_id: uuid.UUID | None
    number: int
    note: str
    model_type: str
    status: str
    config: dict
    device: str | None
    hardware: dict
    class_names: list
    epochs_total: int
    epochs_done: int
    best_metric: float | None
    best_epoch: int | None
    live: dict
    files: dict
    stop_mode: str | None
    resumes: int
    train_seconds: float
    log_tail: list
    error: str | None
    early_stopped: bool
    started_at: datetime | None
    finished_at: datetime | None
    created_at: datetime
    dataset_version: int | None = None
    resumable: bool = False
    job: JobOut | None = None


class RunCreate(BaseModel):
    dataset_version_id: uuid.UUID
    config: TrainingConfig | None = None
    note: str = Field("", max_length=2000)


class StopBody(BaseModel):
    mode: str = "after_epoch"


class ResumeBody(BaseModel):
    epochs: int | None = Field(None, ge=1, le=1000)


def _out(db, storage, r: TrainingRun) -> RunOut:
    o = RunOut.model_validate(r)
    o.status = r.status.value
    v = db.get(DatasetVersion, r.dataset_version_id)
    o.dataset_version = v.version if v else None
    o.resumable = r.status.value in ("stopped", "failed", "succeeded") and svc.can_resume(storage, r)
    j = db.get(Job, r.job_id) if r.job_id else None
    o.job = job_out(j) if j else None
    return o


@router.get("/system/hardware")
def get_hardware(refresh: bool = False):
    return hardware(refresh)


@router.get("/projects/{project_id}/training-config")
def training_config(project_id: uuid.UUID, db: DB, user: CurrentUser):
    return svc.effective_config(psvc.get_project(db, user, project_id)).model_dump()


@router.get("/projects/{project_id}/training-runs", response_model=list[RunOut])
def list_runs(project_id: uuid.UUID, db: DB, user: CurrentUser, storage: Storage):
    psvc.get_project(db, user, project_id)
    rs = db.execute(select(TrainingRun).where(TrainingRun.project_id == project_id).order_by(TrainingRun.number.desc())).scalars().all()
    return [_out(db, storage, r) for r in rs]


@router.post("/projects/{project_id}/training-runs")
def create_run(project_id: uuid.UUID, body: RunCreate, db: DB, user: CurrentUser, storage: Storage):
    p = psvc.get_project(db, user, project_id)
    r, job = svc.start_run(db, p, body.dataset_version_id, body.config or svc.effective_config(p), body.note)
    return {"run": _out(db, storage, r), "job": job_out(job)}


@router.get("/training-runs/{run_id}", response_model=RunOut)
def get_run(run_id: uuid.UUID, db: DB, user: CurrentUser, storage: Storage):
    return _out(db, storage, svc.get_run(db, user.id, run_id))


@router.get("/training-runs/{run_id}/metrics")
def get_metrics(run_id: uuid.UUID, db: DB, user: CurrentUser):
    return svc.metrics(db, svc.get_run(db, user.id, run_id))


@router.post("/training-runs/{run_id}/stop", response_model=RunOut)
def stop(run_id: uuid.UUID, body: StopBody, db: DB, user: CurrentUser, storage: Storage):
    return _out(db, storage, svc.stop_run(db, svc.get_run(db, user.id, run_id), body.mode))


@router.post("/training-runs/{run_id}/resume")
def resume(run_id: uuid.UUID, body: ResumeBody, db: DB, user: CurrentUser, storage: Storage):
    r = svc.get_run(db, user.id, run_id)
    job = svc.resume_run(db, r, storage, body.epochs)
    return {"run": _out(db, storage, r), "job": job_out(job)}


@router.delete("/training-runs/{run_id}", status_code=204)
def delete(run_id: uuid.UUID, db: DB, user: CurrentUser, storage: Storage):
    svc.delete_run(db, svc.get_run(db, user.id, run_id), storage)


@router.get("/training-runs/{run_id}/files/{role}")
def download_file(run_id: uuid.UUID, role: str, db: DB, user: CurrentUser, storage: Storage):
    r = svc.get_run(db, user.id, run_id)
    f = r.files.get(role)
    if not f:
        raise NotFound(f"no {role} file for this run")
    path = storage.local_path(f"{r.output_prefix}/{f['name']}")
    if not path.exists():
        raise NotFound("file is gone (was it cleaned up?)")
    return FileResponse(path, filename=f"run{r.number}-{f['name']}")
