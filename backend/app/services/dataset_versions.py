"""Phase 3: freeze the reviewed annotations into an immutable, content-addressed dataset version.

Flow: collect() decides which images and boxes are in, assigns grouped splits and builds the manifest and the report
(no writes, so it doubles as the preview). create_version() stores the manifest and enqueues the export job. The same
content always hashes to the same manifest, so rebuilding is idempotent: it returns the existing version.
"""
import hashlib
import json
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.jobs.queue import TERMINAL, enqueue
from app.models import (
    Annotation, AnnotationSource, AnnotationStatus as S, DatasetImage, DatasetVersion, DatasetVersionStatus,
    ImageAnnotationState, ImageStatus, Job, JobType, PipelineStage, Project, ReviewState,
)
from app.schemas.configs import DatasetConfig
from app.services import splits as split_svc
from app.services.errors import Conflict, Invalid, NotFound
from app.storage import StorageBackend
from app.storage.base import project_prefix

MANIFEST_SCHEMA = "cvf.dataset_manifest/1"
OPEN = (S.PENDING, S.NEEDS_REVIEW)
MIN_TRAIN_BOXES = 10
EXCLUSION_LABELS = {
    "excluded": "Excluded from the dataset by hand",
    "unannotated": "Not annotated yet",
    "annotation_failed": "Annotation failed",
    "open_annotations": "Boxes still pending or needing review",
    "not_reviewed": "Not marked reviewed (review required)",
    "negative_unreviewed": "No approved boxes and not marked reviewed",
    "negative_disabled": "No approved boxes (negatives turned off)",
    "only_small_boxes": "Every approved box is below the minimum size",
}


def effective_config(project: Project) -> DatasetConfig:
    return DatasetConfig.model_validate(project.dataset_config or {})


def version_prefix(project_id, version_id) -> str:
    return f"{project_prefix(project_id)}/datasets/{version_id}"


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def hash_manifest(manifest: dict) -> str:
    """Content hash: classes + per-split images and boxes. Config and timestamps are not hashed, so two configs
    that select identical data are the same version."""
    body = {k: manifest[k] for k in ("schema", "classes", "splits")}
    return hashlib.sha256(canonical(body)).hexdigest()


@dataclass
class Draft:
    manifest: dict
    manifest_hash: str
    report: dict
    counts: dict
    class_snapshot: list
    errors: list[str] = field(default_factory=list)


def _r(v: float) -> float:
    return round(float(v), 2)


def collect(db: Session, project: Project, cfg: DatasetConfig) -> Draft:
    pid = project.id
    classes = sorted(project.classes, key=lambda c: c.index)
    pos = {c.id: i for i, c in enumerate(classes)}  # contiguous export ids, whatever gaps class.index has
    class_snapshot = [{"index": i, "class_id": str(c.id), "name": c.name, "color": c.color} for i, c in enumerate(classes)]

    images = db.execute(select(DatasetImage).where(DatasetImage.project_id == pid).order_by(DatasetImage.id)).scalars().all()
    anns = db.execute(select(Annotation).where(Annotation.project_id == pid, Annotation.status.in_((S.APPROVED, *OPEN)))
                      .order_by(Annotation.id)).scalars().all()
    approved: dict[uuid.UUID, list[Annotation]] = defaultdict(list)
    open_n: Counter = Counter()
    for a in anns:
        if a.status == S.APPROVED:
            approved[a.image_id].append(a)
        else:
            open_n[a.image_id] += 1

    excluded: Counter = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    lineage: Counter = Counter()
    edited = filtered_small = 0
    small_examples: list[str] = []
    kept: list[tuple[DatasetImage, list[dict]]] = []

    def skip(img: DatasetImage, reason: str) -> None:
        excluded[reason] += 1
        if len(examples[reason]) < 20:
            examples[reason].append(str(img.id))

    for img in images:
        reviewed = img.review_state == ReviewState.REVIEWED
        if img.status == ImageStatus.EXCLUDED:
            skip(img, "excluded"); continue
        if open_n[img.id]:
            skip(img, "open_annotations"); continue
        if not (reviewed or approved.get(img.id) or img.annotation_state == ImageAnnotationState.ANNOTATED):
            skip(img, "annotation_failed" if img.annotation_state == ImageAnnotationState.FAILED else "unannotated"); continue
        if cfg.require_image_review and not reviewed:
            skip(img, "not_reviewed"); continue
        boxes, used, small = [], [], 0
        for a in approved.get(img.id, []):
            x1, y1 = max(0.0, min(a.x1, img.width)), max(0.0, min(a.y1, img.height))
            x2, y2 = max(0.0, min(a.x2, img.width)), max(0.0, min(a.y2, img.height))
            if x2 - x1 < cfg.min_box_size_px or y2 - y1 < cfg.min_box_size_px:
                small += 1
                if len(small_examples) < 20:
                    small_examples.append(str(a.id))
                continue
            b = {"id": str(a.id), "c": pos[a.class_id], "bbox": [_r(x1), _r(y1), _r(x2), _r(y2)],
                 "source": a.source.value, "model": a.model}
            if a.mask_rle:
                b["mask"] = a.mask_rle
            boxes.append(b)
            used.append(a)
        filtered_small += small
        if not boxes:
            if small:
                skip(img, "only_small_boxes"); continue
            if not cfg.include_negative_images:
                skip(img, "negative_disabled"); continue
            if cfg.negatives_require_review and not reviewed:
                skip(img, "negative_unreviewed"); continue
        for a in used:
            key = "manual" if a.source == AnnotationSource.MANUAL else f"{a.provider or '?'} · {a.model or '?'}"
            lineage[key] += 1
            edited += a.original is not None
        kept.append((img, boxes))

    groups = Counter(img.split_group for img, _ in kept)
    ratios = cfg.splits.model_dump()
    assignment = split_svc.assign(dict(groups), ratios, cfg.seed, cfg.split_strategy)

    split_images: dict[str, list[dict]] = {s: [] for s in split_svc.SPLITS}
    for img, boxes in kept:
        split_images[assignment[img.split_group]].append({
            "id": str(img.id), "sha256": img.sha256, "file": img.storage_key, "width": img.width, "height": img.height,
            "group": img.split_group, "boxes": boxes,
        })
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "classes": [{"index": c["index"], "name": c["name"]} for c in class_snapshot],
        "splits": split_images,
    }
    mhash = hash_manifest(manifest)
    report, counts, errors = _report(cfg, class_snapshot, split_images, groups, assignment, len(images), excluded,
                                     examples, filtered_small, small_examples, sum(open_n.values()), lineage, edited)
    manifest["meta"] = {"project_id": str(pid), "config": cfg.model_dump(), "class_ids": [c["class_id"] for c in class_snapshot]}
    return Draft(manifest=manifest, manifest_hash=mhash, report=report, counts=counts, class_snapshot=class_snapshot, errors=errors)


def _report(cfg, classes, split_images, groups, assignment, pool, excluded, examples, filtered_small, small_examples,
            open_boxes, lineage, edited):
    included = sum(len(v) for v in split_images.values())
    ratios = cfg.splits.model_dump()
    warnings: list[dict] = []
    errors: list[str] = []

    def warn(level: str, code: str, msg: str) -> None:
        warnings.append({"level": level, "code": code, "message": msg})
        if level == "error":
            errors.append(msg)

    splits_out = {}
    per_class = [{"index": c["index"], "name": c["name"], "color": c["color"],
                  "boxes": dict.fromkeys(split_svc.SPLITS, 0), "images": dict.fromkeys(split_svc.SPLITS, 0)} for c in classes]
    for s, imgs in split_images.items():
        nboxes = sum(len(i["boxes"]) for i in imgs)
        splits_out[s] = {
            "images": len(imgs), "negatives": sum(not i["boxes"] for i in imgs), "boxes": nboxes,
            "groups": len({i["group"] for i in imgs}), "target": ratios[s],
            "fraction": round(len(imgs) / included, 4) if included else 0.0,
        }
        for i in imgs:
            seen = set()
            for b in i["boxes"]:
                per_class[b["c"]]["boxes"][s] += 1
                seen.add(b["c"])
            for c in seen:
                per_class[c]["images"][s] += 1
    for c in per_class:
        c["total"] = sum(c["boxes"].values())

    # Leakage check, computed from the result rather than assumed from the algorithm.
    group_splits: dict[str, set] = defaultdict(set)
    for s, imgs in split_images.items():
        for i in imgs:
            group_splits[i["group"]].add(s)
    spanning = sum(len(v) > 1 for v in group_splits.values())

    total_boxes = sum(v["boxes"] for v in splits_out.values())
    if not included:
        warn("error", "empty", "No images qualify. Approve boxes or mark images reviewed in Review first.")
    elif not splits_out["train"]["images"]:
        warn("error", "empty_train", "The train split is empty.")
    if included and not total_boxes:
        warn("error", "no_boxes", "No approved boxes: the dataset would contain only negatives.")
    for s in ("val", "test"):
        if ratios[s] > 0 and included and not splits_out[s]["images"]:
            warn("warning", f"empty_{s}", f"The {s} split is empty: there are only {len(groups)} group(s) "
                 "(each video counts as one) to share out. Add data or set its ratio to 0.")
    for s in split_svc.SPLITS:
        if included and ratios[s] > 0 and abs(splits_out[s]["fraction"] - ratios[s]) > 0.1:
            warn("warning", f"ratio_{s}", f"{s} holds {splits_out[s]['fraction']:.0%} of images against a "
                 f"{ratios[s]:.0%} target, because whole videos stay together.")
    for c in per_class:
        if not included:
            break
        if c["boxes"]["train"] == 0:
            warn("warning", "class_missing_train", f"'{c['name']}' has no boxes in train; the model can't learn it.")
        elif c["boxes"]["train"] < MIN_TRAIN_BOXES:
            warn("warning", "class_few_train", f"'{c['name']}' has only {c['boxes']['train']} train box(es).")
        for s in ("val", "test"):
            if ratios[s] > 0 and splits_out[s]["images"] and c["boxes"]["train"] and not c["boxes"][s]:
                warn("warning", f"class_missing_{s}", f"'{c['name']}' has no boxes in {s}, so it can't be measured there.")
    nonzero = [c["boxes"]["train"] for c in per_class if c["boxes"]["train"]]
    imbalance = round(max(nonzero) / min(nonzero), 2) if len(nonzero) > 1 else None
    if imbalance and imbalance > 10:
        warn("warning", "imbalance", f"Train classes are imbalanced {imbalance:g}:1 (most vs least frequent).")
    if excluded.get("open_annotations"):
        warn("info", "open_annotations", f"{excluded['open_annotations']} image(s) left out because they still have "
             "boxes to review.")
    if excluded.get("negative_unreviewed"):
        warn("info", "negative_unreviewed", f"{excluded['negative_unreviewed']} image(s) with no approved boxes left out "
             "until a human marks them reviewed (an AI saying 'nothing here' isn't trusted as a negative).")
    if filtered_small:
        warn("info", "small_boxes", f"{filtered_small} approved box(es) below {cfg.min_box_size_px}px left out.")

    report = {
        "images": {"pool": pool, "included": included,
                   "excluded": {k: {"count": v, "label": EXCLUSION_LABELS[k], "examples": examples[k]}
                                for k, v in sorted(excluded.items())}},
        "boxes": {"included": total_boxes, "filtered_small": filtered_small, "filtered_small_examples": small_examples,
                  "open": open_boxes, "edited_by_human": edited},
        "splits": splits_out,
        "classes": per_class,
        "imbalance_ratio": imbalance,
        "groups": {"total": len(groups), "spanning_splits": spanning},
        "lineage": [{"source": k, "boxes": v} for k, v in lineage.most_common()],
        "warnings": warnings,
    }
    counts = {"images": included, "boxes": total_boxes,
              **{f"{s}_images": splits_out[s]["images"] for s in split_svc.SPLITS}}
    return report, counts, errors


# ---- persistence -----------------------------------------------------------
def preview(db: Session, project: Project, cfg: DatasetConfig) -> dict:
    d = collect(db, project, cfg)
    existing = _by_hash(db, project.id, d.manifest_hash)
    return {"manifest_hash": d.manifest_hash, "report": d.report, "counts": d.counts, "buildable": not d.errors,
            "existing_version": existing.version if existing else None,
            "existing_version_id": str(existing.id) if existing else None}


def _by_hash(db: Session, pid, mhash: str) -> DatasetVersion | None:
    return db.execute(select(DatasetVersion).where(DatasetVersion.project_id == pid,
                                                   DatasetVersion.manifest_hash == mhash)).scalar_one_or_none()


def active_export_job(db: Session, v: DatasetVersion) -> Job | None:
    if v.job_id is None:
        return None
    j = db.get(Job, v.job_id)
    return j if j is not None and j.status not in TERMINAL else None


def create_version(db: Session, project: Project, cfg: DatasetConfig, note: str, storage: StorageBackend
                   ) -> tuple[DatasetVersion, Job | None, bool]:
    project.dataset_config = cfg.model_dump()  # what you built with becomes the project default
    d = collect(db, project, cfg)
    if d.errors:
        db.commit()
        raise Invalid(" ".join(d.errors))
    existing = _by_hash(db, project.id, d.manifest_hash)
    if existing is not None:
        missing = [f for f in cfg.export_formats if f not in existing.exports]
        job = None
        if (missing or existing.status == DatasetVersionStatus.FAILED) and not active_export_job(db, existing):
            job = start_export(db, existing, missing or list(cfg.export_formats))
        db.commit()
        return existing, job, True

    n = (db.execute(select(func.max(DatasetVersion.version)).where(DatasetVersion.project_id == project.id)).scalar() or 0) + 1
    vid = uuid.uuid4()
    key = f"{version_prefix(project.id, vid)}/manifest.json"
    d.manifest["meta"].update({"version": n, "version_id": str(vid), "manifest_hash": d.manifest_hash})
    storage.put_bytes(key, json.dumps(d.manifest, sort_keys=True, indent=1, ensure_ascii=False).encode())
    v = DatasetVersion(id=vid, project_id=project.id, version=n, note=note, manifest_hash=d.manifest_hash,
                       manifest_key=key, config=cfg.model_dump(), class_snapshot=d.class_snapshot, counts=d.counts,
                       report=d.report, exports={}, status=DatasetVersionStatus.BUILDING)
    db.add(v)
    try:
        db.flush()
    except IntegrityError as e:  # concurrent build of the same content or the same number
        db.rollback()
        storage.delete(key)
        raise Conflict("another build finished at the same moment; refresh and try again") from e
    job = start_export(db, v, list(cfg.export_formats))
    db.commit()
    return v, job, False


def start_export(db: Session, v: DatasetVersion, formats: list[str]) -> Job:
    v.status = DatasetVersionStatus.BUILDING
    v.error = None
    job = enqueue(db, type=JobType.DATASET_BUILD.value, stage=PipelineStage.DATASET_GENERATION, project_id=v.project_id,
                  title=f"Export dataset v{v.version} ({', '.join(formats)})",
                  payload={"version_id": str(v.id), "formats": formats}, total_items=0)
    v.job_id = job.id
    return job


def get_version(db: Session, owner_id, version_id: uuid.UUID) -> DatasetVersion:
    v = db.execute(select(DatasetVersion).join(Project, Project.id == DatasetVersion.project_id).where(
        DatasetVersion.id == version_id, Project.owner_id == owner_id)).scalar_one_or_none()
    if v is None:
        raise NotFound("dataset version not found")
    return v


def delete_version(db: Session, v: DatasetVersion, storage: StorageBackend) -> None:
    if active_export_job(db, v):
        raise Conflict("this version is still exporting; cancel the job first")
    from app.services.training import version_in_use  # noqa: PLC0415
    if n := version_in_use(db, v.id):
        raise Conflict(f"{n} training run(s) used this version; delete them first (a model must keep its training data)")
    storage.delete_prefix(version_prefix(v.project_id, v.id))
    db.delete(v)
    db.commit()


def write_export(db: Session, storage: StorageBackend, v: DatasetVersion, fmt: str, manifest: dict, tick) -> dict:
    """Write one export format atomically (tmp dir, then rename) and record it on the version."""
    import shutil  # noqa: PLC0415

    from app.models.base import utcnow  # noqa: PLC0415
    from app.services import exporters  # noqa: PLC0415

    prefix = version_prefix(v.project_id, v.id)
    final, tmp = storage.local_path(f"{prefix}/{fmt}"), storage.local_path(f"{prefix}/{fmt}.partial")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(final, ignore_errors=True)
    info = {"description": f"CV Model Factory dataset v{v.version}", "version": str(v.version),
            "manifest_hash": v.manifest_hash, "date_created": v.created_at.isoformat()}
    stats = exporters.export(fmt, manifest, storage.local_path, tmp, info, bool(v.config.get("include_masks", True)), tick)
    tmp.rename(final)  # a format either exists completely or not at all
    v.exports = {**v.exports, fmt: {**stats, "path": f"{prefix}/{fmt}", "created_at": utcnow().isoformat()}}
    db.commit()
    return stats


def load_manifest(storage: StorageBackend, v: DatasetVersion) -> dict:
    with storage.open(v.manifest_key) as f:
        m = json.load(f)
    if hash_manifest(m) != v.manifest_hash:
        raise RuntimeError("manifest on disk does not match its recorded hash (was it modified?)")
    return m
