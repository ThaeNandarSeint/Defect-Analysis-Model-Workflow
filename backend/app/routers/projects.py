import uuid

from fastapi import APIRouter, status

from app.routers.deps import DB, CurrentUser, Storage
from app.schemas.api import (
    ClassCreate, ClassOut, ClassUpdate, PipelineOut, ProjectCreate, ProjectOut, ProjectStats, ProjectSummary, ProjectUpdate,
)
from app.services import pipeline, projects as svc, stats

router = APIRouter(prefix="/projects", tags=["projects"])


@router.get("", response_model=list[ProjectSummary])
def list_projects(db: DB, user: CurrentUser, include_archived: bool = False):
    return svc.list_projects(db, user, include_archived)


@router.post("", response_model=ProjectOut, status_code=status.HTTP_201_CREATED)
def create_project(body: ProjectCreate, db: DB, user: CurrentUser, storage: Storage):
    return svc.to_out(db, svc.create_project(db, user, body, storage))


@router.get("/{project_id}", response_model=ProjectOut)
def get_project(project_id: uuid.UUID, db: DB, user: CurrentUser):
    return svc.to_out(db, svc.get_project(db, user, project_id))


@router.patch("/{project_id}", response_model=ProjectOut)
def update_project(project_id: uuid.UUID, body: ProjectUpdate, db: DB, user: CurrentUser):
    return svc.to_out(db, svc.update_project(db, user, project_id, body))


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(project_id: uuid.UUID, db: DB, user: CurrentUser, storage: Storage):
    svc.delete_project(db, user, project_id, storage)


@router.get("/{project_id}/stats", response_model=ProjectStats)
def project_stats(project_id: uuid.UUID, db: DB, user: CurrentUser):
    svc.get_project(db, user, project_id)
    return stats.project_stats(db, project_id)


@router.get("/{project_id}/pipeline", response_model=PipelineOut)
def project_pipeline(project_id: uuid.UUID, db: DB, user: CurrentUser):
    svc.get_project(db, user, project_id)
    return pipeline.project_pipeline(db, project_id)


# ---- classes -------------------------------------------------------------
@router.get("/{project_id}/classes", response_model=list[ClassOut])
def list_classes(project_id: uuid.UUID, db: DB, user: CurrentUser):
    return svc.get_project(db, user, project_id).classes


@router.post("/{project_id}/classes", response_model=ClassOut, status_code=status.HTTP_201_CREATED)
def add_class(project_id: uuid.UUID, body: ClassCreate, db: DB, user: CurrentUser):
    return svc.add_class(db, svc.get_project(db, user, project_id), body)


@router.patch("/{project_id}/classes/{class_id}", response_model=ClassOut)
def update_class(project_id: uuid.UUID, class_id: uuid.UUID, body: ClassUpdate, db: DB, user: CurrentUser):
    return svc.update_class(db, svc.get_project(db, user, project_id), class_id, body)


@router.delete("/{project_id}/classes/{class_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_class(project_id: uuid.UUID, class_id: uuid.UUID, db: DB, user: CurrentUser):
    svc.delete_class(db, svc.get_project(db, user, project_id), class_id)
