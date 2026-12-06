"""Turning files into DatasetImage / Video rows. Shared by upload endpoint and job handlers."""
import hashlib
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import UploadFile
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.jobs.queue import enqueue
from app.models import (
    Dataset, DatasetImage, ImageSource, Job, JobType, PipelineStage, Project, Video, VideoStatus,
)
from app.schemas.api import JobOut, RejectedFile, UploadReport, VideoOut
from app.schemas.configs import ExtractionConfig
from app.services import imaging, video as vid
from app.services.errors import Invalid
from app.storage import Keys, StorageBackend

log = logging.getLogger(__name__)


@dataclass
class IngestResult:
    image: DatasetImage | None = None
    duplicate: bool = False
    error: str | None = None


def _sha_exists(db: Session, project_id: uuid.UUID, sha: str) -> bool:
    return db.execute(
        select(DatasetImage.id).where(DatasetImage.project_id == project_id, DatasetImage.sha256 == sha)
    ).first() is not None


def _insert(db: Session, row: DatasetImage, storage: StorageBackend, keys: list[str]) -> IngestResult:
    """Insert inside a savepoint so a concurrent duplicate doesn't poison the outer transaction."""
    try:
        with db.begin_nested():
            db.add(row)
            db.flush()
    except IntegrityError:
        for k in keys:
            storage.delete(k)
        return IngestResult(duplicate=True)
    return IngestResult(image=row)


def ingest_image_file(
    db: Session, storage: StorageBackend, *, project_id: uuid.UUID, dataset_id: uuid.UUID, src: Path,
    original_filename: str, source: ImageSource, sha: str | None = None, move: bool = False,
) -> IngestResult:
    """Keep the original bytes (provenance); derive hash, dims, thumbnail."""
    sha = sha or imaging.sha256_file(src)
    if _sha_exists(db, project_id, sha):
        return IngestResult(duplicate=True)
    img = imaging.read_image(src)
    if img is None:
        return IngestResult(error="not a decodable image")
    h, w = img.shape[:2]
    image_id = uuid.uuid4()
    ext = Path(original_filename).suffix.lower()
    ext = ".jpg" if ext == ".jpeg" else ext
    key = Keys.raw_image(project_id, image_id, ext)
    size = src.stat().st_size
    storage.put_file(key, src, move=move)
    tkey = Keys.thumbnail(project_id, image_id)
    storage.put_bytes(tkey, imaging.thumbnail_jpeg(img, get_settings().thumbnail_size))
    row = DatasetImage(
        id=image_id, project_id=project_id, dataset_id=dataset_id, source=source,
        original_filename=Path(original_filename).name[:512], storage_key=key, thumbnail_key=tkey, sha256=sha,
        phash=imaging.dhash(img), width=w, height=h, file_size=size, sharpness=imaging.sharpness(img),
        split_group=str(image_id),
    )
    return _insert(db, row, storage, [key, tkey])


def ingest_frame(
    db: Session, storage: StorageBackend, *, video: Video, frame: np.ndarray, frame_index: int, time_s: float,
    phash: str, sharp: float, jpeg_quality: int,
) -> IngestResult:
    data = imaging.encode_jpeg(frame, jpeg_quality)
    sha = hashlib.sha256(data).hexdigest()
    if _sha_exists(db, video.project_id, sha):
        return IngestResult(duplicate=True)
    h, w = frame.shape[:2]
    image_id = uuid.uuid4()
    key = Keys.frame(video.project_id, video.id, image_id)
    tkey = Keys.thumbnail(video.project_id, image_id)
    storage.put_bytes(key, data)
    storage.put_bytes(tkey, imaging.thumbnail_jpeg(frame, get_settings().thumbnail_size))
    row = DatasetImage(
        id=image_id, project_id=video.project_id, dataset_id=video.dataset_id, video_id=video.id,
        source=ImageSource.VIDEO_FRAME, original_filename=f"{Path(video.original_filename).stem}_f{frame_index:07d}.jpg",
        storage_key=key, thumbnail_key=tkey, sha256=sha, phash=phash, width=w, height=h, file_size=len(data),
        sharpness=sharp, frame_index=frame_index, frame_time_s=time_s,
        split_group=f"video:{video.id}",  # all frames of a video land in the same split (Phase 3)
    )
    return _insert(db, row, storage, [key, tkey])


# ---- uploads -------------------------------------------------------------
async def _stage_upload(upload: UploadFile, staging: Path, max_bytes: int) -> tuple[Path, str, int]:
    dst = staging / f"{uuid.uuid4().hex}{Path(upload.filename or '').suffix.lower()}"
    h, size = hashlib.sha256(), 0
    try:
        with dst.open("wb") as f:
            while chunk := await upload.read(1 << 20):
                size += len(chunk)
                if size > max_bytes:
                    raise Invalid(f"file exceeds {max_bytes // (1 << 20)} MB limit")
                h.update(chunk)
                f.write(chunk)
    except BaseException:
        dst.unlink(missing_ok=True)
        raise
    return dst, h.hexdigest(), size


def job_out(job: Job) -> JobOut:
    out = JobOut.model_validate(job)
    out.progress = (job.processed_items / job.total_items) if job.total_items else (1.0 if job.status.value == "succeeded" else 0.0)
    if job.started_at:
        end = job.finished_at
        out.duration_s = (end - job.started_at).total_seconds() if end else None
    return out


def register_video(
    db: Session, storage: StorageBackend, *, project: Project, dataset: Dataset, staged: Path, sha: str, size: int,
    filename: str,
) -> Video | str:
    if db.execute(select(Video.id).where(Video.project_id == project.id, Video.sha256 == sha)).first():
        staged.unlink(missing_ok=True)
        return "duplicate video (already uploaded)"
    try:
        info = vid.probe(staged)
    except ValueError as e:
        staged.unlink(missing_ok=True)
        return str(e)
    video_id = uuid.uuid4()
    key = Keys.raw_video(project.id, video_id, Path(filename).suffix.lower())
    storage.put_file(key, staged, move=True)
    tkey = None
    if (f := vid.first_frame(storage.local_path(key))) is not None:
        tkey = Keys.thumbnail(project.id, video_id)
        storage.put_bytes(tkey, imaging.thumbnail_jpeg(f, get_settings().thumbnail_size))
    v = Video(
        id=video_id, project_id=project.id, dataset_id=dataset.id, original_filename=Path(filename).name[:512],
        storage_key=key, thumbnail_key=tkey, sha256=sha, file_size=size, duration_s=info.duration_s, fps=info.fps,
        frame_count=info.frame_count, width=info.width, height=info.height, codec=info.codec,
        status=VideoStatus.UPLOADED, extraction_config={},
    )
    db.add(v)
    db.flush()
    return v


def enqueue_extraction(db: Session, video: Video, config: ExtractionConfig, replace_existing: bool = False) -> Job:
    video.status = VideoStatus.QUEUED
    video.extraction_config = config.model_dump()
    video.error = None
    est = 0
    if video.duration_s:
        span = (config.end_seconds or video.duration_s) - config.start_seconds
        est = max(1, int(span / config.interval_seconds) + 1)
    return enqueue(
        db, type=JobType.FRAME_EXTRACTION.value, stage=PipelineStage.DATA_COLLECTION, project_id=video.project_id,
        title=f"Extract frames: {video.original_filename}", total_items=est,
        payload={"video_id": str(video.id), "config": config.model_dump(), "replace_existing": replace_existing},
    )


async def handle_upload(
    db: Session, storage: StorageBackend, *, project: Project, dataset: Dataset, files: list[UploadFile],
    auto_extract: bool, extraction: ExtractionConfig,
) -> UploadReport:
    s = get_settings()
    report = UploadReport()
    staging = storage.staging_dir()
    for up in files:
        name = Path(up.filename or "unnamed").name
        kind = imaging.classify_filename(name)
        if kind is None:
            report.rejected.append(RejectedFile(filename=name, reason="unsupported file type"))
            continue
        try:
            staged, sha, size = await _stage_upload(up, staging, s.max_upload_mb << 20)
        except Invalid as e:
            report.rejected.append(RejectedFile(filename=name, reason=e.message))
            continue
        if size == 0:
            staged.unlink(missing_ok=True)
            report.rejected.append(RejectedFile(filename=name, reason="empty file"))
            continue

        if kind == "image":
            r = ingest_image_file(db, storage, project_id=project.id, dataset_id=dataset.id, src=staged,
                                  original_filename=name, source=ImageSource.UPLOAD, sha=sha, move=True)
            staged.unlink(missing_ok=True)
            if r.image:
                report.images_added += 1
            elif r.duplicate:
                report.duplicates += 1
            else:
                report.rejected.append(RejectedFile(filename=name, reason=r.error or "rejected"))
        elif kind == "zip":
            job = enqueue(
                db, type=JobType.ZIP_INGEST.value, stage=PipelineStage.DATA_COLLECTION, project_id=project.id,
                title=f"Import archive: {name}", payload={"staged_path": str(staged), "dataset_id": str(dataset.id),
                                                         "original_filename": name},
            )
            report.jobs.append(job_out(job))
        else:
            v = register_video(db, storage, project=project, dataset=dataset, staged=staged, sha=sha, size=size, filename=name)
            if isinstance(v, str):
                report.rejected.append(RejectedFile(filename=name, reason=v))
                continue
            if auto_extract:
                report.jobs.append(job_out(enqueue_extraction(db, v, extraction)))
            report.videos.append(VideoOut.model_validate(v))
        db.commit()  # commit per file: a later failure never loses earlier uploads
    return report
