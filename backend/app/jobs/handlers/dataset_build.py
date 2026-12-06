import uuid

from sqlalchemy.orm import Session

from app.jobs.context import JobContext
from app.jobs.registry import handler
from app.models import DatasetVersion, DatasetVersionStatus, JobType
from app.services.dataset_versions import load_manifest, write_export
from app.storage import get_storage


@handler(JobType.DATASET_BUILD.value)
def run(ctx: JobContext, db: Session) -> None:
    storage = get_storage()
    v = db.get(DatasetVersion, uuid.UUID(ctx.payload["version_id"]))
    if v is None:
        raise RuntimeError("dataset version no longer exists")
    try:
        _export(ctx, db, storage, v)
    except BaseException as e:
        db.rollback()
        v = db.get(DatasetVersion, v.id)
        if v is not None:
            v.status = DatasetVersionStatus.FAILED
            v.error = "export cancelled" if type(e).__name__ == "JobCancelled" else str(e)[:2000]
            db.commit()
        raise


def _export(ctx: JobContext, db: Session, storage, v: DatasetVersion) -> None:
    v.status, v.error = DatasetVersionStatus.BUILDING, None
    db.commit()
    manifest = load_manifest(storage, v)
    n_images = sum(len(x) for x in manifest["splits"].values())
    todo = [f for f in ctx.payload["formats"] if f not in v.exports]  # resume: finished formats are skipped
    ctx.set_total(n_images * len(ctx.payload["formats"]))
    if len(todo) < len(ctx.payload["formats"]):
        ctx.tick(skipped=n_images * (len(ctx.payload["formats"]) - len(todo)))
    for fmt in todo:
        stats = write_export(db, storage, v, fmt, manifest, lambda: ctx.tick(ok=1))
        ctx.log(f"{fmt}: {stats['files']} files")
        ctx.check_cancel()
    v.status = DatasetVersionStatus.READY
    db.commit()
    ctx.result = {"version": v.version, "formats": sorted(v.exports)}
