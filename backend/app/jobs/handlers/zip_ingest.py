import shutil
import uuid
import zipfile
from pathlib import Path, PurePosixPath

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.jobs.context import JobContext
from app.jobs.registry import handler
from app.models import ImageSource, JobType
from app.services import imaging
from app.services.ingest import ingest_image_file
from app.storage import get_storage


def _is_junk(name: str) -> bool:
    parts = PurePosixPath(name).parts
    # Hidden files/dirs and macOS resource forks. ".." segments are not junk: names are never used as paths.
    return any((p.startswith(".") and p not in (".", "..")) or p == "__MACOSX" for p in parts)


@handler(JobType.ZIP_INGEST.value)
def run(ctx: JobContext, db: Session) -> None:
    s = get_settings()
    storage = get_storage()
    staged = Path(ctx.payload["staged_path"])
    if not staged.exists():
        raise RuntimeError("staged archive is missing (was it already imported?)")
    project_id = None
    from app.models import Dataset  # local import avoids cycle at registry load
    ds = db.get(Dataset, uuid.UUID(ctx.payload["dataset_id"]))
    if ds is None:
        raise RuntimeError("dataset no longer exists")
    project_id = ds.project_id

    try:
        zf = zipfile.ZipFile(staged)
    except zipfile.BadZipFile as e:
        staged.unlink(missing_ok=True)
        raise RuntimeError("not a valid ZIP archive") from e

    with zf:
        members = [m for m in zf.infolist() if not m.is_dir() and not _is_junk(m.filename)]
        if len(members) > s.max_zip_entries:
            raise RuntimeError(f"archive has {len(members)} entries (limit {s.max_zip_entries})")
        declared = sum(m.file_size for m in members)
        if declared > s.max_zip_uncompressed_mb << 20:
            raise RuntimeError("archive uncompressed size exceeds limit")
        ctx.set_total(len(members))
        added = dup = rejected = 0
        tmpdir = storage.staging_dir() / f"zip-{uuid.uuid4().hex}"
        tmpdir.mkdir()
        try:
            for i, m in enumerate(members):
                ctx.result = {"added": added, "duplicates": dup, "rejected": rejected}
                if imaging.classify_filename(m.filename) != "image":
                    rejected += 1
                    ctx.log(f"skipped non-image entry: {m.filename}")
                    ctx.tick(failed=1)
                    continue
                # Never use the member name as a path (zip-slip); cap bytes actually read (zip-bomb).
                out = tmpdir / f"{i}{PurePosixPath(m.filename).suffix.lower()}"
                with zf.open(m) as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                if out.stat().st_size != m.file_size:
                    out.unlink(missing_ok=True)
                    rejected += 1
                    ctx.tick(failed=1)
                    continue
                r = ingest_image_file(db, storage, project_id=project_id, dataset_id=ds.id, src=out,
                                      original_filename=PurePosixPath(m.filename).name, source=ImageSource.ZIP, move=True)
                out.unlink(missing_ok=True)
                db.commit()
                if r.image:
                    added += 1
                    ctx.tick(ok=1)
                elif r.duplicate:
                    dup += 1
                    ctx.tick(skipped=1)
                else:
                    rejected += 1
                    ctx.log(f"rejected {m.filename}: {r.error}")
                    ctx.tick(failed=1)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
        ctx.result = {"added": added, "duplicates": dup, "rejected": rejected}
    staged.unlink(missing_ok=True)
    ctx.log(f"done: {added} added, {dup} duplicates, {rejected} rejected")
