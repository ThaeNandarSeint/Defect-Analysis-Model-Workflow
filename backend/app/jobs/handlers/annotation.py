"""Annotation job: detect -> geometric checks -> judge -> decide, per image, incrementally.

Provider calls run in a thread pool (I/O bound); all DB writes happen on this thread, one commit per image,
so a crash or cancel loses at most the in-flight images and a retry resumes with the rest.
"""
import uuid
from dataclasses import replace
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.jobs.context import JobContext
from app.jobs.registry import handler
from app.models import AnnotationRun, DatasetImage, JobType
from app.providers.base import ClassSpec, DetectionProvider, JudgeProvider, ProviderError
from app.providers.geometry import validate_boxes
from app.providers.registry import build_detector, build_judge
from app.schemas.configs import AnnotationConfig
from app.services import imaging
from app.services.annotation import ImageOutcome, persist_outcome
from app.storage import get_storage


def process_image(image_id: uuid.UUID, path, width: int, height: int, classes: list[ClassSpec], cfg: AnnotationConfig,
                  detector: DetectionProvider, judge: JudgeProvider | None) -> ImageOutcome:
    """Pure w.r.t. the DB: safe to run in a worker thread."""
    o = ImageOutcome(image_id=image_id)
    img = imaging.read_image(path)
    if img is None:
        o.error = "image file is missing or unreadable"
        return o
    try:
        o.detect = detector.detect(img, classes)
    except ProviderError as e:
        o.error, o.error_exchange = str(e), e.exchange
        return o
    dets = o.detect.detections
    o.geo = validate_boxes([d.bbox for d in dets], [d.class_id for d in dets], [d.score for d in dets], width, height,
                           min_size=cfg.min_box_size_px, max_area_frac=cfg.max_box_area_frac, clip_tol=cfg.clip_tolerance_frac,
                           dup_iou=cfg.duplicate_iou, cross_class_iou=cfg.cross_class_iou, notes=[d.notes for d in dets])
    if judge is None:
        return o
    # The judge sees only boxes that survived geometry (with clipped coordinates); it also hunts for missed objects,
    # so it runs even when there are zero boxes.
    o.judged_indices = [i for i, g in enumerate(o.geo) if g.ok]
    judged = [replace(dets[i], bbox=o.geo[i].bbox) for i in o.judged_indices]
    try:
        o.judge = judge.judge(img, classes, judged)
    except ProviderError as e:
        o.judge_error, o.judge_exchange = str(e), e.exchange
    return o


@handler(JobType.ANNOTATION.value)
def run(ctx: JobContext, db: Session) -> None:
    storage = get_storage()
    run_ = db.get(AnnotationRun, uuid.UUID(ctx.payload["run_id"]))
    if run_ is None:
        raise RuntimeError("annotation run no longer exists")
    cfg = AnnotationConfig(**run_.config)
    classes = [ClassSpec(id=c["id"], name=c["name"], description=c.get("description", ""), aliases=c.get("aliases", []))
               for c in run_.class_snapshot]
    detector = build_detector(cfg)  # raises ProviderError (job fails clearly) if the key is missing
    judge = build_judge(cfg)
    replace_existing = bool(ctx.payload.get("replace_existing"))

    wanted = [uuid.UUID(i) for i in ctx.payload["image_ids"]]
    rows = db.execute(select(DatasetImage.id, DatasetImage.storage_key, DatasetImage.width, DatasetImage.height)
                      .where(DatasetImage.id.in_(wanted))).all()
    # Resume: on retry, images this run already finished are skipped (deleted images are skipped too).
    done_set = set(run_.stats.get("done_ids", []))
    todo = [r for r in rows if str(r.id) not in done_set]
    already = len(wanted) - len(todo)
    ctx.set_total(len(wanted))
    if already:
        ctx.tick(skipped=already)
        ctx.log(f"resuming: {already} image(s) already annotated")
    ctx.log(f"annotating {len(todo)} image(s) with {cfg.model}" + (f", judge {cfg.judge_model}" if judge else ", no judge"))

    stats = dict(run_.stats or {})
    done_ids: list[str] = list(stats.get("done_ids", []))
    pending = iter(todo)
    with ThreadPoolExecutor(max_workers=cfg.concurrency, thread_name_prefix="annotate") as pool:
        inflight = set()

        def submit_next() -> bool:
            r = next(pending, None)
            if r is None:
                return False
            inflight.add(pool.submit(process_image, r.id, storage.local_path(r.storage_key), r.width, r.height, classes, cfg,
                                     detector, judge))
            return True

        for _ in range(cfg.concurrency):
            if not submit_next():
                break
        while inflight:
            done, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in done:
                inflight.discard(fut)
                outcome = fut.result()
                counts = persist_outcome(db, run_, outcome, cfg, replace_existing)
                for k, v in counts.items():
                    stats[k] = stats.get(k, 0) + v
                if counts.get("ok"):
                    done_ids.append(str(outcome.image_id))
                run_.stats = {**stats, "done_ids": done_ids[-50_000:]}
                db.commit()
                if outcome.error:
                    ctx.log(f"image {outcome.image_id} failed: {outcome.error[:200]}")
                ctx.result = {k: v for k, v in stats.items() if k != "done_ids"}
                ctx.tick(ok=1 if counts.get("ok") else 0, failed=counts.get("failed", 0), skipped=counts.get("skipped", 0))
                submit_next()  # ctx.tick may raise JobCancelled: in-flight work is abandoned, committed work is kept
    ctx.log(f"done: {stats.get('ok', 0)} annotated, {stats.get('failed', 0)} failed, "
            f"{stats.get('approved', 0)} auto-approved, {stats.get('needs_review', 0)} need review, {stats.get('rejected', 0)} rejected")
