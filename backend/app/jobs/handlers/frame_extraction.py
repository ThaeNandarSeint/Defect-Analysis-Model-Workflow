import math
import uuid
from collections import deque

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.jobs.context import JobCancelled, JobContext
from app.jobs.registry import handler
from app.models import DatasetImage, Job, JobType, Video, VideoStatus
from app.schemas.configs import ExtractionConfig
from app.services import imaging, video as vid
from app.services.ingest import ingest_frame
from app.storage import get_storage


@handler(JobType.FRAME_EXTRACTION.value)
def run(ctx: JobContext, db: Session) -> None:
    storage = get_storage()
    video = db.get(Video, uuid.UUID(ctx.payload["video_id"]))
    if video is None:
        raise RuntimeError("video no longer exists")
    cfg = ExtractionConfig(**ctx.payload["config"])

    if ctx.payload.get("replace_existing"):
        # Phase 2 will refuse when frames carry annotations; in Phase 1 frames are plain data.
        for img in db.execute(select(DatasetImage).where(DatasetImage.video_id == video.id)).scalars():
            storage.delete(img.storage_key)
            if img.thumbnail_key:
                storage.delete(img.thumbnail_key)
            db.delete(img)
        video.frames_extracted = video.frames_skipped_duplicate = video.frames_skipped_blurry = 0
        # A retry after partial progress must resume, not wipe again.
        ctx.payload["replace_existing"] = False
        job = db.get(Job, ctx.job_id)
        job.payload = dict(ctx.payload)
        db.commit()

    video.status, video.error = VideoStatus.EXTRACTING, None
    db.commit()

    # Resume support: frames already stored for this video are kept and skipped.
    existing = dict(db.execute(
        select(DatasetImage.frame_index, DatasetImage.phash).where(DatasetImage.video_id == video.id).order_by(DatasetImage.frame_index)
    ).all())
    recent: deque[str] = deque(list(existing.values())[-cfg.dedup_window:], maxlen=cfg.dedup_window)
    kept = len(existing)
    dup = blurry = 0

    end = cfg.end_seconds if cfg.end_seconds is not None else video.duration_s

    try:
        if end:
            est = math.floor(max(0.0, end - cfg.start_seconds) / cfg.interval_seconds) + 1
            ctx.set_total(min(est, cfg.max_frames) if cfg.max_frames else est)
        ctx.log(f"sampling every {cfg.interval_seconds}s; {kept} frames already present")
        for f in vid.sample_frames(storage.local_path(video.storage_key), cfg.interval_seconds, cfg.start_seconds, cfg.end_seconds):
            if cfg.max_frames and kept >= cfg.max_frames:
                ctx.log(f"reached max_frames={cfg.max_frames}")
                break
            if f.index in existing:
                ctx.tick(ok=1)
                continue
            sharp = imaging.sharpness(f.image)
            if cfg.min_sharpness and sharp < cfg.min_sharpness:
                blurry += 1
                ctx.tick(skipped=1)
                continue
            ph = imaging.dhash(f.image)
            if cfg.dedup_hamming_threshold and any(imaging.hamming(ph, r) <= cfg.dedup_hamming_threshold for r in recent):
                dup += 1
                ctx.tick(skipped=1)
                continue
            r = ingest_frame(db, storage, video=video, frame=f.image, frame_index=f.index, time_s=f.time_s,
                             phash=ph, sharp=sharp, jpeg_quality=cfg.jpeg_quality)
            if r.duplicate:
                dup += 1
                ctx.tick(skipped=1)
                continue
            db.commit()
            recent.append(ph)
            kept += 1
            ctx.result = {"kept": kept, "duplicates": dup, "blurry": blurry}
            ctx.tick(ok=1)
    except JobCancelled:
        _finish(db, video, kept, dup, blurry, VideoStatus.UPLOADED, "extraction cancelled")
        raise
    except Exception as e:
        _finish(db, video, kept, dup, blurry, VideoStatus.FAILED, str(e))
        raise

    ctx.total = ctx.processed  # estimate -> actual
    ctx.result = {"kept": kept, "duplicates": dup, "blurry": blurry}
    ctx.log(f"done: kept {kept}, skipped {dup} near-duplicates, {blurry} blurry")
    _finish(db, video, kept, dup, blurry, VideoStatus.EXTRACTED, None)


def _finish(db: Session, video: Video, kept: int, dup: int, blurry: int, status: VideoStatus, error: str | None) -> None:
    db.rollback()
    video = db.get(Video, video.id)
    if video is None:
        return
    video.frames_extracted = kept
    # Each run scans the whole video, so these are complete totals for the latest run (not increments).
    video.frames_skipped_duplicate = dup
    video.frames_skipped_blurry = blurry
    video.status, video.error = status, error
    db.commit()
