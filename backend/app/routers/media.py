import json
import uuid
from typing import Annotated

from fastapi import APIRouter, File, Form, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import ValidationError
from sqlalchemy import func, select

from app.models import DatasetImage, ImageSource, ImageStatus, Project, Video, VideoStatus
from app.routers.deps import DB, CurrentUser, Storage
from app.schemas.api import ExtractRequest, ImageOut, ImageStatusUpdate, JobOut, Page, UploadReport, VideoOut
from app.schemas.configs import ExtractionConfig
from app.services import ingest, projects as psvc
from app.services.errors import Conflict, Invalid, NotFound

router = APIRouter(tags=["media"])


def _owned_image(db, user, image_id: uuid.UUID) -> DatasetImage:
    img = db.execute(
        select(DatasetImage).join(Project, Project.id == DatasetImage.project_id)
        .where(DatasetImage.id == image_id, Project.owner_id == user.id)
    ).scalar_one_or_none()
    if img is None:
        raise NotFound("image not found")
    return img


def _owned_video(db, user, video_id: uuid.UUID) -> Video:
    v = db.execute(
        select(Video).join(Project, Project.id == Video.project_id).where(Video.id == video_id, Project.owner_id == user.id)
    ).scalar_one_or_none()
    if v is None:
        raise NotFound("video not found")
    return v


@router.post("/projects/{project_id}/uploads", response_model=UploadReport)
async def upload(
    project_id: uuid.UUID, db: DB, user: CurrentUser, storage: Storage,
    files: Annotated[list[UploadFile], File(description="Images, ZIP archives and/or videos")],
    auto_extract: Annotated[bool, Form()] = True,
    extraction_config: Annotated[str | None, Form(description="JSON ExtractionConfig; defaults to project setting")] = None,
):
    project = psvc.get_project(db, user, project_id)
    try:
        cfg = ExtractionConfig(**(json.loads(extraction_config) if extraction_config else project.extraction_config))
    except (ValueError, ValidationError) as e:
        raise Invalid(f"invalid extraction_config: {e}") from None
    ds = psvc.default_dataset(db, project)
    return await ingest.handle_upload(db, storage, project=project, dataset=ds, files=files,
                                      auto_extract=auto_extract, extraction=cfg)


# ---- images --------------------------------------------------------------
@router.get("/projects/{project_id}/images", response_model=Page[ImageOut])
def list_images(
    project_id: uuid.UUID, db: DB, user: CurrentUser,
    source: ImageSource | None = None, status: ImageStatus | None = None, video_id: uuid.UUID | None = None,
    page: int = Query(1, ge=1), page_size: int = Query(60, ge=1, le=500),
):
    psvc.get_project(db, user, project_id)
    q = select(DatasetImage).where(DatasetImage.project_id == project_id)
    if source:
        q = q.where(DatasetImage.source == source)
    if status:
        q = q.where(DatasetImage.status == status)
    if video_id:
        q = q.where(DatasetImage.video_id == video_id)
    total = db.execute(select(func.count()).select_from(q.subquery())).scalar_one()
    q = q.order_by(DatasetImage.created_at.desc(), DatasetImage.frame_index).offset((page - 1) * page_size).limit(page_size)
    return Page(items=[ImageOut.model_validate(i) for i in db.execute(q).scalars()], total=total, page=page, page_size=page_size)


@router.get("/images/{image_id}", response_model=ImageOut)
def get_image(image_id: uuid.UUID, db: DB, user: CurrentUser):
    return _owned_image(db, user, image_id)


@router.patch("/images/{image_id}", response_model=ImageOut)
def set_image_status(image_id: uuid.UUID, body: ImageStatusUpdate, db: DB, user: CurrentUser):
    """Exclude/include instead of deleting: raw data is never silently discarded."""
    img = _owned_image(db, user, image_id)
    img.status = body.status
    db.commit()
    return img


@router.get("/images/{image_id}/file")
def image_file(image_id: uuid.UUID, db: DB, user: CurrentUser, storage: Storage):
    img = _owned_image(db, user, image_id)
    return FileResponse(storage.local_path(img.storage_key), headers={"Cache-Control": "private, max-age=86400"})


@router.get("/images/{image_id}/thumbnail")
def image_thumb(image_id: uuid.UUID, db: DB, user: CurrentUser, storage: Storage):
    img = _owned_image(db, user, image_id)
    key = img.thumbnail_key or img.storage_key
    return FileResponse(storage.local_path(key), headers={"Cache-Control": "private, max-age=86400"})


# ---- videos --------------------------------------------------------------
@router.get("/projects/{project_id}/videos", response_model=list[VideoOut])
def list_videos(project_id: uuid.UUID, db: DB, user: CurrentUser):
    psvc.get_project(db, user, project_id)
    return db.execute(select(Video).where(Video.project_id == project_id).order_by(Video.created_at.desc())).scalars().all()


@router.get("/videos/{video_id}", response_model=VideoOut)
def get_video(video_id: uuid.UUID, db: DB, user: CurrentUser):
    return _owned_video(db, user, video_id)


@router.get("/videos/{video_id}/thumbnail")
def video_thumb(video_id: uuid.UUID, db: DB, user: CurrentUser, storage: Storage):
    v = _owned_video(db, user, video_id)
    if not v.thumbnail_key:
        raise NotFound("no thumbnail")
    return FileResponse(storage.local_path(v.thumbnail_key))


@router.post("/videos/{video_id}/extract", response_model=JobOut)
def extract(video_id: uuid.UUID, body: ExtractRequest, db: DB, user: CurrentUser):
    v = _owned_video(db, user, video_id)
    if v.status in (VideoStatus.QUEUED, VideoStatus.EXTRACTING):
        raise Conflict("extraction already queued or running for this video")
    project = db.get(Project, v.project_id)
    cfg = body.config or ExtractionConfig(**project.extraction_config)
    job = ingest.enqueue_extraction(db, v, cfg, body.replace_existing)
    db.commit()
    return ingest.job_out(job)
