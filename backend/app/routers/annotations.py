import uuid

from fastapi import APIRouter, Query
from sqlalchemy import func, select

from app.models import Annotation, AnnotationRun, DatasetImage, Project, ProviderResponse, ValidationResult
from app.routers.deps import DB, CurrentUser
from app.routers.media import _owned_image
from app.schemas.annotation import (
    AnnotationCreate, AnnotationOut, AnnotationPatch, BulkAction, ImageAnnotations, ProviderResponseOut, ReviewImageOut,
    ReviewStatePatch, RunCreate, RunOut, ValidationOut,
)
from app.schemas.api import Page
from app.schemas.configs import AnnotationConfig
from app.services import annotation as svc, projects as psvc
from app.services.errors import NotFound
from app.services.ingest import job_out

router = APIRouter(tags=["annotation"])


@router.get("/projects/{project_id}/annotation-config")
def get_config(project_id: uuid.UUID, db: DB, user: CurrentUser):
    p = psvc.get_project(db, user, project_id)
    return {"config": svc.effective_config(p).model_dump(), "providers": svc.provider_status()}


@router.put("/projects/{project_id}/annotation-config")
def put_config(project_id: uuid.UUID, body: AnnotationConfig, db: DB, user: CurrentUser):
    p = psvc.get_project(db, user, project_id)
    p.annotation_config = body.model_dump()
    db.commit()
    return {"config": body.model_dump(), "providers": svc.provider_status()}


@router.post("/projects/{project_id}/annotation-runs")
def create_run(project_id: uuid.UUID, body: RunCreate, db: DB, user: CurrentUser) -> dict:
    p = psvc.get_project(db, user, project_id)
    run, job = svc.start_run(db, p, body.scope, body.image_ids, body.replace_existing)
    return {"run": RunOut.model_validate(run), "job": job_out(job)}


@router.get("/projects/{project_id}/annotation-runs", response_model=list[RunOut])
def list_runs(project_id: uuid.UUID, db: DB, user: CurrentUser):
    psvc.get_project(db, user, project_id)
    runs = db.execute(select(AnnotationRun).where(AnnotationRun.project_id == project_id)
                      .order_by(AnnotationRun.created_at.desc()).limit(50)).scalars().all()
    out = []
    for r in runs:
        o = RunOut.model_validate(r)
        o.stats = {k: v for k, v in r.stats.items() if k != "done_ids"}
        out.append(o)
    return out


@router.get("/projects/{project_id}/annotation-summary")
def annotation_summary(project_id: uuid.UUID, db: DB, user: CurrentUser):
    return svc.summary(db, psvc.get_project(db, user, project_id))


@router.get("/projects/{project_id}/review-queue", response_model=Page[ReviewImageOut])
def review_queue(project_id: uuid.UUID, db: DB, user: CurrentUser, filter: str = "needs_review",
                 class_id: uuid.UUID | None = None, page: int = Query(1, ge=1), page_size: int = Query(50, ge=1, le=200)):
    psvc.get_project(db, user, project_id)
    q = svc.review_queue_query(project_id, filter, class_id)
    total = db.execute(select(func.count()).select_from(q.subquery())).scalar_one()
    imgs = db.execute(q.order_by(DatasetImage.created_at, DatasetImage.frame_index, DatasetImage.id)
                      .offset((page - 1) * page_size).limit(page_size)).scalars().all()
    counts = svc.image_status_counts(db, [i.id for i in imgs])
    items = []
    for i in imgs:
        o = ReviewImageOut.model_validate(i)
        o.counts = counts[i.id]
        items.append(o)
    return Page(items=items, total=total, page=page, page_size=page_size)


def _image_annotations(db, img: DatasetImage) -> ImageAnnotations:
    anns = db.execute(select(Annotation).where(Annotation.image_id == img.id).order_by(Annotation.created_at)).scalars().all()
    vals = db.execute(select(ValidationResult).where(ValidationResult.image_id == img.id)
                      .order_by(ValidationResult.created_at)).scalars().all()
    by_ann: dict = {}
    findings = []
    for v in vals:
        (by_ann.setdefault(v.annotation_id, []) if v.annotation_id else findings).append(ValidationOut.model_validate(v))
    out_anns = []
    for a in anns:
        o = AnnotationOut.model_validate(a)
        o.validations = by_ann.get(a.id, [])
        out_anns.append(o)
    ri = ReviewImageOut.model_validate(img)
    ri.counts = svc.image_status_counts(db, [img.id])[img.id]
    return ImageAnnotations(image=ri, annotations=out_anns, image_findings=findings)


@router.get("/images/{image_id}/annotations", response_model=ImageAnnotations)
def image_annotations(image_id: uuid.UUID, db: DB, user: CurrentUser):
    return _image_annotations(db, _owned_image(db, user, image_id))


@router.post("/images/{image_id}/annotations", response_model=ImageAnnotations)
def add_annotation(image_id: uuid.UUID, body: AnnotationCreate, db: DB, user: CurrentUser):
    img = _owned_image(db, user, image_id)
    svc.add_manual(db, img, body.class_id, body.bbox)
    return _image_annotations(db, img)


@router.patch("/annotations/{annotation_id}", response_model=ImageAnnotations)
def patch_annotation(annotation_id: uuid.UUID, body: AnnotationPatch, db: DB, user: CurrentUser):
    a = svc.get_annotation_owned(db, user.id, annotation_id)
    svc.update_annotation(db, a, class_id=body.class_id, bbox=body.bbox, status=body.status)
    return _image_annotations(db, db.get(DatasetImage, a.image_id))


@router.post("/projects/{project_id}/annotations/bulk")
def bulk(project_id: uuid.UUID, body: BulkAction, db: DB, user: CurrentUser):
    psvc.get_project(db, user, project_id)
    n = svc.bulk_set_status(db, project_id, body.action, body.annotation_ids, body.statuses, body.min_judge_confidence, body.class_id)
    return {"updated": n}


@router.put("/images/{image_id}/review", response_model=ImageAnnotations)
def set_review(image_id: uuid.UUID, body: ReviewStatePatch, db: DB, user: CurrentUser):
    img = _owned_image(db, user, image_id)
    svc.set_review_state(db, img, body.reviewed)
    return _image_annotations(db, img)


@router.get("/provider-responses/{response_id}", response_model=ProviderResponseOut)
def provider_response(response_id: uuid.UUID, db: DB, user: CurrentUser):
    pr = db.execute(select(ProviderResponse).join(Project, Project.id == ProviderResponse.project_id).where(
        ProviderResponse.id == response_id, Project.owner_id == user.id)).scalar_one_or_none()
    if pr is None:
        raise NotFound("provider response not found")
    return pr

