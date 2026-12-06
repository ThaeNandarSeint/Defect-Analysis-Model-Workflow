"""Auto-annotation orchestration, status decisions, and human review operations."""
import uuid
from dataclasses import dataclass, field

from sqlalchemy import and_, exists, func, select, update
from sqlalchemy.orm import Session

from app.jobs.queue import enqueue
from app.models import (
    Annotation, AnnotationRun, AnnotationSource, AnnotationStatus, DatasetImage, ImageAnnotationState, ImageStatus, Job,
    JobType, PipelineStage, Project, ProjectClass, ProviderResponse, ReviewState, ValidationResult,
)
from app.models.base import utcnow
from app.providers.base import BoxVerdict, ClassSpec, DetectResult, Exchange, JudgeResult
from app.providers.geometry import GeoCheck
from app.providers.registry import missing_credentials, provider_status
from app.schemas.configs import AnnotationConfig
from app.services.errors import Conflict, Invalid, NotFound

S = AnnotationStatus
OPEN = (S.PENDING, S.NEEDS_REVIEW)


def effective_config(project: Project) -> AnnotationConfig:
    return AnnotationConfig(**(project.annotation_config or {}))


def class_specs(project: Project) -> list[ClassSpec]:
    return [ClassSpec(id=str(c.id), name=c.name, description=c.description, aliases=list(c.prompt_aliases or []))
            for c in project.classes]


# ---- decisions -----------------------------------------------------------
def decide(geo: GeoCheck, verdict: BoxVerdict | None, cfg: AnnotationConfig, judge_error: str | None,
           class_names: dict[str, str]) -> tuple[AnnotationStatus, str]:
    """Geometry first (deterministic), then the judge. Uncertainty always goes to a human."""
    if geo.errors:
        return S.REJECTED, "geometry: " + "; ".join(geo.errors)
    if geo.duplicate_of is not None:
        return S.REJECTED, f"geometry: duplicate of box #{geo.duplicate_of + 1}"
    warn = ("geometry: " + "; ".join(geo.warnings)) if geo.warnings else None
    if not cfg.judge_enabled:
        return (S.NEEDS_REVIEW, warn) if warn else (S.PENDING, "awaiting human review (judge disabled)")
    if judge_error:
        return S.NEEDS_REVIEW, f"judge unavailable: {judge_error[:200]}"
    if verdict is None:
        return S.NEEDS_REVIEW, "judge gave no verdict for this box"
    conf = verdict.confidence or 0.0
    why = f" ({verdict.reason})" if verdict.reason else ""
    if verdict.object_present is False or verdict.box_quality == "wrong":
        if conf >= cfg.auto_reject_confidence:
            return S.REJECTED, f"judge: no valid object in box, conf {conf:.2f}{why}"
        return S.NEEDS_REVIEW, f"judge doubts this box, conf {conf:.2f}{why}"
    if verdict.correct_class is False:
        sug = class_names.get(verdict.suggested_class_id or "", "another class")
        return S.NEEDS_REVIEW, f"judge suggests class '{sug}'{why}"
    if verdict.box_quality in ("loose", "partial"):
        return S.NEEDS_REVIEW, f"judge: box is {verdict.box_quality}{why}"
    if warn:
        return S.NEEDS_REVIEW, warn
    good = verdict.object_present and verdict.correct_class is not False and verdict.box_quality == "good"
    if good and conf >= cfg.auto_approve_confidence:
        if cfg.auto_approve_enabled:
            return S.APPROVED, f"judge approved, conf {conf:.2f}"
        return S.PENDING, f"judge approved, conf {conf:.2f}; auto-approve disabled"
    return S.NEEDS_REVIEW, f"judge confidence {conf:.2f} below auto-approve threshold"


# ---- runs ----------------------------------------------------------------
SCOPES = {
    "unannotated": [ImageAnnotationState.UNANNOTATED],
    "failed": [ImageAnnotationState.FAILED],
    "unannotated_and_failed": [ImageAnnotationState.UNANNOTATED, ImageAnnotationState.FAILED],
}


def select_image_ids(db: Session, project_id: uuid.UUID, scope: str, image_ids: list[uuid.UUID] | None) -> list[uuid.UUID]:
    q = select(DatasetImage.id).where(DatasetImage.project_id == project_id, DatasetImage.status == ImageStatus.ACTIVE)
    if scope == "selected":
        if not image_ids:
            raise Invalid("scope 'selected' needs image_ids")
        q = q.where(DatasetImage.id.in_(image_ids))
    else:
        q = q.where(DatasetImage.annotation_state.in_(SCOPES[scope]))
    return list(db.execute(q.order_by(DatasetImage.created_at)).scalars())


def start_run(db: Session, project: Project, scope: str, image_ids: list[uuid.UUID] | None, replace_existing: bool) -> tuple[AnnotationRun, Job]:
    if scope not in (*SCOPES, "selected"):
        raise Invalid(f"unknown scope {scope!r}")
    if not project.classes:
        raise Invalid("configure at least one object class before annotating")
    cfg = effective_config(project)
    if missing := missing_credentials(cfg):
        raise Invalid(f"{', '.join(missing)} not set on the server; add to .env and restart the API and worker")
    active = db.execute(select(func.count()).select_from(Job).where(
        Job.project_id == project.id, Job.type == JobType.ANNOTATION.value, Job.status.in_(["queued", "running"]))).scalar_one()
    if active:
        raise Conflict("an annotation run is already queued or running for this project")
    ids = select_image_ids(db, project.id, scope, image_ids)
    if not ids:
        raise Invalid("no images match this scope (all active images may already be annotated)")
    run = AnnotationRun(
        project_id=project.id, provider=cfg.provider, model=cfg.model,
        judge_provider=cfg.judge_provider if cfg.judge_enabled else None, judge_model=cfg.judge_model if cfg.judge_enabled else None,
        scope=scope, config=cfg.model_dump(), stats={},
        class_snapshot=[{"id": str(c.id), "name": c.name, "index": c.index, "description": c.description,
                         "aliases": list(c.prompt_aliases or [])} for c in project.classes],
    )
    db.add(run)
    db.flush()
    job = enqueue(
        db, type=JobType.ANNOTATION.value, stage=PipelineStage.AUTO_ANNOTATION, project_id=project.id, queue="api",
        title=f"Auto-annotate {len(ids)} image(s) with {cfg.model}", total_items=len(ids),
        payload={"run_id": str(run.id), "image_ids": [str(i) for i in ids], "replace_existing": replace_existing},
    )
    run.job_id = job.id
    db.commit()
    return run, job


# ---- persistence of one image's result ------------------------------------
@dataclass
class ImageOutcome:
    image_id: uuid.UUID
    detect: DetectResult | None = None
    geo: list[GeoCheck] = field(default_factory=list)
    judge: JudgeResult | None = None
    judge_error: str | None = None
    judge_exchange: Exchange | None = None
    error: str | None = None
    error_exchange: Exchange | None = None
    judged_indices: list[int] = field(default_factory=list)  # judge index -> detection index


def _save_exchange(db: Session, ex: Exchange | None, *, project_id, image_id, run_id, kind: str) -> ProviderResponse | None:
    if ex is None:
        return None
    pr = ProviderResponse(project_id=project_id, image_id=image_id, run_id=run_id, kind=kind, provider=ex.provider, model=ex.model,
                          request=ex.request, response=ex.response, parsed=ex.parsed, error=ex.error, latency_ms=ex.latency_ms,
                          usage=ex.usage)
    db.add(pr)
    db.flush()
    if ex.blobs:
        import json  # noqa: PLC0415

        from app.storage import get_storage  # noqa: PLC0415
        storage, refs = get_storage(), {}
        for name, data in ex.blobs.items():
            key = f"projects/{project_id}/annotations/provider/{pr.id}/{name}"
            storage.put_bytes(key, data)
            refs[f"blob:{name}"] = f"storage:{key}"
        raw = json.dumps(pr.response)
        for ref, key in refs.items():
            raw = raw.replace(ref, key)
        pr.response = json.loads(raw)
        pr.request = {**pr.request, "blobs": list(refs.values())}
    return pr


def persist_outcome(db: Session, run: AnnotationRun, o: ImageOutcome, cfg: AnnotationConfig, replace_existing: bool) -> dict:
    img = db.get(DatasetImage, o.image_id)
    if img is None:
        return {"skipped": 1}
    pid = img.project_id
    if o.error:
        _save_exchange(db, o.error_exchange, project_id=pid, image_id=img.id, run_id=run.id, kind="detect")
        img.annotation_state, img.annotation_error = ImageAnnotationState.FAILED, o.error[:2000]
        return {"failed": 1}

    if replace_existing:
        # Supersede, never delete: open AI proposals from earlier runs are rejected with a reason.
        db.execute(update(Annotation).where(
            Annotation.image_id == img.id, Annotation.source == AnnotationSource.AI, Annotation.status.in_(OPEN),
        ).values(status=S.REJECTED, status_reason=f"superseded by run {run.id}", updated_at=utcnow()))

    det_prs = [_save_exchange(db, ex, project_id=pid, image_id=img.id, run_id=run.id, kind="detect") for ex in o.detect.exchanges]
    judge_pr = _save_exchange(db, o.judge.exchange if o.judge else o.judge_exchange, project_id=pid, image_id=img.id,
                              run_id=run.id, kind="judge")
    names = {c["id"]: c["name"] for c in run.class_snapshot}
    verdict_for = {}
    if o.judge:
        for j_idx, d_idx in enumerate(o.judged_indices):
            if j_idx in o.judge.verdicts:
                verdict_for[d_idx] = o.judge.verdicts[j_idx]

    counts: dict[str, int] = {}
    for i, (d, g) in enumerate(zip(o.detect.detections, o.geo)):
        det_pr = det_prs[d.exchange_index] if d.exchange_index < len(det_prs) else None
        if d.class_id is None:
            # Can't become an Annotation (no class), but is recorded, not dropped.
            db.add(ValidationResult(project_id=pid, image_id=img.id, run_id=run.id, kind="geometric", verdict="fail",
                                    checks={"unmatched_label": d.raw_label, "bbox": list(d.bbox), **g.as_dict()},
                                    provider_response_id=det_pr.id if det_pr else None))
            counts["unmatched"] = counts.get("unmatched", 0) + 1
            continue
        v = verdict_for.get(i)
        status, reason = decide(g, v, cfg, o.judge_error, names)
        x1, y1, x2, y2 = g.bbox if not g.errors else d.bbox
        ann = Annotation(project_id=pid, image_id=img.id, class_id=uuid.UUID(d.class_id), run_id=run.id,
                         provider_response_id=det_pr.id if det_pr else None, source=AnnotationSource.AI, provider=run.provider,
                         model=run.model, x1=x1, y1=y1, x2=x2, y2=y2, raw_label=d.raw_label[:255], score=d.score,
                         mask_rle=d.mask_rle, judge_confidence=v.confidence if v else None, status=status, status_reason=reason)
        db.add(ann)
        db.flush()
        geo_verdict = "fail" if not g.ok else ("uncertain" if g.warnings else "pass")
        db.add(ValidationResult(project_id=pid, image_id=img.id, annotation_id=ann.id, run_id=run.id, kind="geometric",
                                verdict=geo_verdict, checks=g.as_dict()))
        if v:
            ok = v.object_present and v.correct_class is not False and v.box_quality == "good"
            bad = v.object_present is False or v.box_quality == "wrong"
            db.add(ValidationResult(
                project_id=pid, image_id=img.id, annotation_id=ann.id, run_id=run.id, kind="judge",
                verdict="pass" if ok else "fail" if bad else "uncertain", confidence=v.confidence,
                checks={"object_present": v.object_present, "correct_class": v.correct_class,
                        "suggested_class_id": v.suggested_class_id, "suggested_class": names.get(v.suggested_class_id or ""),
                        "box_quality": v.box_quality, "reason": v.reason},
                provider_response_id=judge_pr.id if judge_pr else None))
        counts[status.value] = counts.get(status.value, 0) + 1

    if o.judge and o.judge.missed_objects:
        db.add(ValidationResult(project_id=pid, image_id=img.id, run_id=run.id, kind="judge_image", verdict="fail",
                                checks={"missed_objects": o.judge.missed_objects},
                                provider_response_id=judge_pr.id if judge_pr else None))
        counts["images_with_missed"] = 1
    if o.judge_error:
        counts["judge_errors"] = 1
    img.annotation_state, img.annotation_error, img.annotated_at = ImageAnnotationState.ANNOTATED, None, utcnow()
    img.review_state = ReviewState.UNREVIEWED
    counts["ok"] = 1
    return counts


# ---- review --------------------------------------------------------------
def _project_class(db: Session, project_id: uuid.UUID, class_id: uuid.UUID) -> ProjectClass:
    c = db.get(ProjectClass, class_id)
    if c is None or c.project_id != project_id:
        raise Invalid("class does not belong to this project")
    return c


def _check_bbox(img: DatasetImage, bbox: list[float]) -> tuple[float, float, float, float]:
    if len(bbox) != 4:
        raise Invalid("bbox must be [x1, y1, x2, y2]")
    x1, y1, x2, y2 = (float(v) for v in bbox)
    x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(img.width), x2), min(float(img.height), y2)
    if x2 - x1 < 1 or y2 - y1 < 1:
        raise Invalid("bbox is empty after clipping to the image")
    return x1, y1, x2, y2


def add_manual(db: Session, img: DatasetImage, class_id: uuid.UUID, bbox: list[float]) -> Annotation:
    _project_class(db, img.project_id, class_id)
    x1, y1, x2, y2 = _check_bbox(img, bbox)
    now = utcnow()
    ann = Annotation(project_id=img.project_id, image_id=img.id, class_id=class_id, source=AnnotationSource.MANUAL,
                     x1=x1, y1=y1, x2=x2, y2=y2, status=S.APPROVED, status_reason="added by reviewer", reviewed_at=now,
                     edited_at=now)
    db.add(ann)
    img.review_state = ReviewState.UNREVIEWED
    db.commit()
    return ann


def update_annotation(db: Session, ann: Annotation, *, class_id=None, bbox=None, status=None) -> Annotation:
    img = db.get(DatasetImage, ann.image_id)
    now = utcnow()
    changed = []
    if class_id is not None or bbox is not None:
        if ann.original is None:  # keep the AI's proposal forever
            ann.original = {"class_id": str(ann.class_id), "bbox": [ann.x1, ann.y1, ann.x2, ann.y2]}
    if class_id is not None and class_id != ann.class_id:
        _project_class(db, ann.project_id, class_id)
        ann.class_id = class_id
        changed.append("class")
    if bbox is not None:
        ann.x1, ann.y1, ann.x2, ann.y2 = _check_bbox(img, bbox)
        changed.append("box")
        if ann.mask_rle is not None:  # the mask no longer matches the edited box; keep it in the audit record
            ann.original = {**(ann.original or {}), "mask_rle": ann.mask_rle}
            ann.mask_rle = None
    if changed:
        ann.edited_at = now
    if status is not None:
        ann.status = status
        ann.reviewed_at = now
        ann.status_reason = f"reviewer {status.value}" + (f" after editing {', '.join(changed)}" if changed else "")
    elif changed:
        # An edit is a human judgement on the box: approve it unless told otherwise.
        ann.status, ann.reviewed_at = S.APPROVED, now
        ann.status_reason = f"reviewer edited {', '.join(changed)}"
    img.review_state = ReviewState.UNREVIEWED  # any change re-opens the image for a final human check
    db.commit()
    return ann


def bulk_set_status(db: Session, project_id: uuid.UUID, action: str, annotation_ids: list[uuid.UUID] | None,
                    statuses: list[AnnotationStatus] | None, min_judge_confidence: float | None, class_id: uuid.UUID | None) -> int:
    target = {"approve": S.APPROVED, "reject": S.REJECTED}.get(action)
    if target is None:
        raise Invalid("action must be approve or reject")
    conds = [Annotation.project_id == project_id]
    if annotation_ids:
        conds.append(Annotation.id.in_(annotation_ids))
    else:
        conds.append(Annotation.status.in_(statuses or list(OPEN)))
        if min_judge_confidence is not None:
            conds.append(Annotation.judge_confidence >= min_judge_confidence)
        if class_id:
            conds.append(Annotation.class_id == class_id)
    if target == S.APPROVED and not annotation_ids:
        # Bulk approve never overrides a geometric failure.
        geo_fail = exists().where(ValidationResult.annotation_id == Annotation.id, ValidationResult.kind == "geometric",
                                  ValidationResult.verdict == "fail")
        conds.append(~geo_fail)
    now = utcnow()
    res = db.execute(update(Annotation).where(and_(*conds)).values(
        status=target, reviewed_at=now, updated_at=now, status_reason=f"bulk {action} by reviewer"
    ).execution_options(synchronize_session=False))
    db.commit()
    return res.rowcount or 0


def set_review_state(db: Session, img: DatasetImage, reviewed: bool) -> DatasetImage:
    if reviewed:
        open_n = db.execute(select(func.count()).select_from(Annotation).where(
            Annotation.image_id == img.id, Annotation.status.in_(OPEN))).scalar_one()
        if open_n:
            raise Conflict(f"{open_n} annotation(s) on this image are still pending or need review")
    img.review_state = ReviewState.REVIEWED if reviewed else ReviewState.UNREVIEWED
    db.commit()
    return img


# ---- queries -------------------------------------------------------------
REVIEW_FILTERS = ("needs_review", "pending", "approved", "rejected", "missed", "unreviewed", "reviewed", "failed", "no_objects", "all")


def review_queue_query(project_id: uuid.UUID, flt: str, class_id: uuid.UUID | None):
    I = DatasetImage
    q = select(I).where(I.project_id == project_id, I.status == ImageStatus.ACTIVE)
    has = lambda *c: exists().where(Annotation.image_id == I.id, *c)  # noqa: E731
    cls = [Annotation.class_id == class_id] if class_id else []
    if flt in ("needs_review", "pending", "approved", "rejected"):
        q = q.where(has(Annotation.status == S(flt), *cls))
    elif flt == "missed":
        q = q.where(exists().where(ValidationResult.image_id == I.id, ValidationResult.kind == "judge_image",
                                   ValidationResult.verdict == "fail"), I.review_state == ReviewState.UNREVIEWED)
    elif flt == "unreviewed":
        q = q.where(I.annotation_state == ImageAnnotationState.ANNOTATED, I.review_state == ReviewState.UNREVIEWED)
    elif flt == "reviewed":
        q = q.where(I.review_state == ReviewState.REVIEWED)
    elif flt == "failed":
        q = q.where(I.annotation_state == ImageAnnotationState.FAILED)
    elif flt == "no_objects":
        q = q.where(I.annotation_state == ImageAnnotationState.ANNOTATED, ~has(Annotation.status != S.REJECTED))
    elif flt != "all":
        raise Invalid(f"filter must be one of {REVIEW_FILTERS}")
    if class_id and flt not in ("needs_review", "pending", "approved", "rejected"):
        q = q.where(has(*cls))
    return q


def image_status_counts(db: Session, image_ids: list[uuid.UUID]) -> dict[uuid.UUID, dict[str, int]]:
    out: dict[uuid.UUID, dict[str, int]] = {i: {} for i in image_ids}
    if not image_ids:
        return out
    rows = db.execute(select(Annotation.image_id, Annotation.status, func.count()).where(Annotation.image_id.in_(image_ids))
                      .group_by(Annotation.image_id, Annotation.status)).all()
    for iid, st, n in rows:
        out[iid][st.value] = n
    missed = db.execute(select(ValidationResult.image_id).where(
        ValidationResult.image_id.in_(image_ids), ValidationResult.kind == "judge_image", ValidationResult.verdict == "fail")).scalars()
    for iid in missed:
        out[iid]["missed"] = 1
    return out


def summary(db: Session, project: Project) -> dict:
    pid = project.id
    by_status = dict(db.execute(select(Annotation.status, func.count()).where(Annotation.project_id == pid)
                                .group_by(Annotation.status)).all())
    by_class = db.execute(select(Annotation.class_id, Annotation.status, func.count()).where(Annotation.project_id == pid)
                          .group_by(Annotation.class_id, Annotation.status)).all()
    states = dict(db.execute(select(DatasetImage.annotation_state, func.count()).where(
        DatasetImage.project_id == pid, DatasetImage.status == ImageStatus.ACTIVE).group_by(DatasetImage.annotation_state)).all())
    reviewed = db.execute(select(func.count()).select_from(DatasetImage).where(
        DatasetImage.project_id == pid, DatasetImage.review_state == ReviewState.REVIEWED)).scalar_one()
    missed = db.execute(select(func.count(func.distinct(ValidationResult.image_id))).where(
        ValidationResult.project_id == pid, ValidationResult.kind == "judge_image", ValidationResult.verdict == "fail")).scalar_one()
    names = {c.id: c.name for c in project.classes}
    per_class: dict[str, dict] = {str(c.id): {"class_id": str(c.id), "name": c.name, "color": c.color} for c in project.classes}
    for cid, st, n in by_class:
        per_class.setdefault(str(cid), {"class_id": str(cid), "name": names.get(cid, "?")})[st.value] = n
    return {
        "annotations": {s.value: by_status.get(s, 0) for s in AnnotationStatus},
        "images": {st.value: states.get(st, 0) for st in ImageAnnotationState},
        "images_reviewed": reviewed,
        "images_with_missed_objects": missed,
        "per_class": list(per_class.values()),
        "providers": provider_status(),
    }


def get_annotation_owned(db: Session, owner_id: uuid.UUID, annotation_id: uuid.UUID) -> Annotation:
    a = db.execute(select(Annotation).join(Project, Project.id == Annotation.project_id).where(
        Annotation.id == annotation_id, Project.owner_id == owner_id)).scalar_one_or_none()
    if a is None:
        raise NotFound("annotation not found")
    return a


def class_has_annotations(db: Session, class_id: uuid.UUID) -> int:
    return db.execute(select(func.count()).select_from(Annotation).where(Annotation.class_id == class_id)).scalar_one()

