import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import DatasetImage, ImageStatus, ProjectClass, Video
from app.schemas.api import LabelCount, ProjectStats


def project_stats(db: Session, project_id: uuid.UUID) -> ProjectStats:
    img = DatasetImage
    by_status = dict(db.execute(select(img.status, func.count()).where(img.project_id == project_id).group_by(img.status)).all())
    by_source = db.execute(select(img.source, func.count()).where(img.project_id == project_id).group_by(img.source)).all()
    res = db.execute(
        select(img.width, img.height, func.count().label("n")).where(img.project_id == project_id)
        .group_by(img.width, img.height).order_by(func.count().desc()).limit(8)
    ).all()
    img_bytes = db.execute(select(func.coalesce(func.sum(img.file_size), 0)).where(img.project_id == project_id)).scalar_one()
    vids = db.execute(select(Video).where(Video.project_id == project_id).order_by(Video.created_at)).scalars().all()
    n_classes = db.execute(select(func.count()).select_from(ProjectClass).where(ProjectClass.project_id == project_id)).scalar_one()
    total = sum(by_status.values())
    return ProjectStats(
        image_count=total,
        active_image_count=by_status.get(ImageStatus.ACTIVE, 0),
        excluded_image_count=by_status.get(ImageStatus.EXCLUDED, 0),
        video_count=len(vids),
        total_bytes=int(img_bytes) + sum(v.file_size for v in vids),
        by_source=[LabelCount(label=s.value, count=n) for s, n in by_source],
        resolutions=[LabelCount(label=f"{w}×{h}", count=n) for w, h, n in res],
        frames_per_video=[LabelCount(label=v.original_filename, count=v.frames_extracted) for v in vids],
        duplicates_skipped=sum(v.frames_skipped_duplicate for v in vids),
        blurry_skipped=sum(v.frames_skipped_blurry for v in vids),
        class_count=n_classes,
    )
