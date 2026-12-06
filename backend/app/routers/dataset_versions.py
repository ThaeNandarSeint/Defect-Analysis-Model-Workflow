import json
import re
import uuid
import zipfile
from datetime import datetime

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from app.models import DatasetVersion
from app.routers.deps import DB, CurrentUser, Storage
from app.schemas.api import JobOut
from app.schemas.configs import DatasetConfig, ExportFormat
from app.services import dataset_versions as svc, projects as psvc
from app.services.errors import Conflict, NotFound
from app.services.ingest import job_out

router = APIRouter(tags=["dataset-versions"])


class VersionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    project_id: uuid.UUID
    version: int
    note: str
    status: str
    manifest_hash: str
    config: dict
    class_snapshot: list
    counts: dict
    report: dict
    exports: dict
    error: str | None
    job_id: uuid.UUID | None
    created_at: datetime
    job: JobOut | None = None


class VersionCreate(BaseModel):
    config: DatasetConfig | None = None  # None = the project's saved dataset config
    note: str = Field("", max_length=2000)


class ExportCreate(BaseModel):
    formats: list[ExportFormat] = Field(min_length=1)


def _out(db, v: DatasetVersion) -> VersionOut:
    o = VersionOut.model_validate(v)
    o.status = v.status.value
    j = svc.active_export_job(db, v)
    o.job = job_out(j) if j else None
    return o


@router.get("/projects/{project_id}/dataset-config")
def get_dataset_config(project_id: uuid.UUID, db: DB, user: CurrentUser):
    return svc.effective_config(psvc.get_project(db, user, project_id)).model_dump()


@router.post("/projects/{project_id}/dataset-versions/preview")
def preview(project_id: uuid.UUID, body: VersionCreate, db: DB, user: CurrentUser):
    p = psvc.get_project(db, user, project_id)
    return svc.preview(db, p, body.config or svc.effective_config(p))


@router.get("/projects/{project_id}/dataset-versions", response_model=list[VersionOut])
def list_versions(project_id: uuid.UUID, db: DB, user: CurrentUser):
    psvc.get_project(db, user, project_id)
    vs = db.execute(select(DatasetVersion).where(DatasetVersion.project_id == project_id)
                    .order_by(DatasetVersion.version.desc())).scalars().all()
    return [_out(db, v) for v in vs]


@router.post("/projects/{project_id}/dataset-versions")
def create_version(project_id: uuid.UUID, body: VersionCreate, db: DB, user: CurrentUser, storage: Storage):
    p = psvc.get_project(db, user, project_id)
    v, job, reused = svc.create_version(db, p, body.config or svc.effective_config(p), body.note, storage)
    return {"version": _out(db, v), "job": job_out(job) if job else None, "reused": reused}


@router.get("/dataset-versions/{version_id}", response_model=VersionOut)
def get_version(version_id: uuid.UUID, db: DB, user: CurrentUser):
    return _out(db, svc.get_version(db, user.id, version_id))


@router.post("/dataset-versions/{version_id}/exports")
def add_exports(version_id: uuid.UUID, body: ExportCreate, db: DB, user: CurrentUser):
    v = svc.get_version(db, user.id, version_id)
    if svc.active_export_job(db, v):
        raise Conflict("an export for this version is already running")
    missing = [f for f in dict.fromkeys(body.formats) if f not in v.exports]
    job = svc.start_export(db, v, missing) if missing else None
    db.commit()
    return {"version": _out(db, v), "job": job_out(job) if job else None}


@router.delete("/dataset-versions/{version_id}", status_code=204)
def delete_version(version_id: uuid.UUID, db: DB, user: CurrentUser, storage: Storage):
    svc.delete_version(db, svc.get_version(db, user.id, version_id), storage)


@router.get("/dataset-versions/{version_id}/manifest")
def manifest(version_id: uuid.UUID, db: DB, user: CurrentUser, storage: Storage):
    v = svc.get_version(db, user.id, version_id)
    return FileResponse(storage.local_path(v.manifest_key), media_type="application/json",
                        filename=f"manifest-v{v.version}.json")


class _Sink:
    """Write-only buffer: zipfile falls back to streaming mode (data descriptors) when it can't seek."""
    def __init__(self):
        self.buf = bytearray()

    def write(self, b) -> int:
        self.buf += b
        return len(b)

    def flush(self) -> None:
        pass

    def drain(self) -> bytes:
        out = bytes(self.buf)
        self.buf.clear()
        return out


@router.get("/dataset-versions/{version_id}/download")
def download(version_id: uuid.UUID, db: DB, user: CurrentUser, storage: Storage,
             format: ExportFormat = Query(...)):
    v = svc.get_version(db, user.id, version_id)
    if format not in v.exports:
        raise NotFound(f"no {format} export for this version yet")
    root = storage.local_path(v.exports[format]["path"])
    project = psvc.get_project(db, user, v.project_id)
    slug = re.sub(r"[^a-z0-9]+", "-", project.name.lower()).strip("-") or "dataset"
    top = f"{slug}-v{v.version}-{format}"
    files = sorted(p for p in root.rglob("*") if p.is_file())
    extras = {"manifest.json": storage.local_path(v.manifest_key)}
    report = json.dumps({"version": v.version, "manifest_hash": v.manifest_hash, "config": v.config,
                         "report": v.report}, indent=1).encode()

    def gen():
        sink = _Sink()
        with zipfile.ZipFile(sink, "w", compression=zipfile.ZIP_STORED) as zf:  # images are already compressed
            zf.writestr(f"{top}/report.json", report)
            for name, path in [*extras.items(), *((str(p.relative_to(root)), p) for p in files)]:
                with path.open("rb") as src, zf.open(zipfile.ZipInfo.from_file(path, f"{top}/{name}"), "w") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
                        if len(sink.buf) >= 1 << 20:
                            yield sink.drain()
                yield sink.drain()
        yield sink.drain()

    return StreamingResponse(gen(), media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{top}.zip"'})
