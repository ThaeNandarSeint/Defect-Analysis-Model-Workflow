import json
import uuid
from datetime import datetime

from fastapi import APIRouter, File, Form, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from app.core.db import SessionLocal
from app.inference.manager import InferenceError, ModelRef, manager
from app.models import DatasetVersion, Evaluation, Job, ModelVersion, TrainingRun
from app.routers.deps import DB, CurrentUser, Storage
from app.schemas.api import JobOut
from app.services import evaluation as ev_svc, projects as psvc, registry as reg, training as tr_svc
from app.services.errors import Invalid, NotFound
from app.services.hardware import hardware, resolve_device
from app.services.ingest import job_out
from app.storage import get_storage

router = APIRouter(tags=["models"])
MAX_IMAGE_BYTES = 25 << 20


class EvaluationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    project_id: uuid.UUID
    training_run_id: uuid.UUID
    dataset_version_id: uuid.UUID
    split: str
    status: str
    model_kind: str
    weights_sha256: str | None
    num_images: int
    map50_95: float | None
    map50: float | None
    metrics: dict
    error: str | None
    created_at: datetime
    finished_at: datetime | None
    run_number: int | None = None
    dataset_version: int | None = None
    job: JobOut | None = None


class ModelOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    project_id: uuid.UUID
    version: int
    name: str
    note: str
    training_run_id: uuid.UUID
    evaluation_id: uuid.UUID | None
    model_type: str
    kind: str
    stage: str
    weights_sha256: str
    weights_bytes: int
    class_names: list
    test_map50_95: float | None
    test_map50: float | None
    recommended_threshold: float | None
    card: dict
    created_at: datetime
    promoted_at: datetime | None


class EvalCreate(BaseModel):
    force: bool = False


class ModelCreate(BaseModel):
    training_run_id: uuid.UUID
    evaluation_id: uuid.UUID | None = None
    name: str = Field("", max_length=120)
    note: str = Field("", max_length=2000)


class ModelPatch(BaseModel):
    stage: str | None = Field(None, pattern="^(candidate|production|archived)$")
    name: str | None = Field(None, min_length=1, max_length=120)
    note: str | None = Field(None, max_length=2000)


def _ev_out(db, e: Evaluation) -> EvaluationOut:
    o = EvaluationOut.model_validate(e)
    o.status = e.status.value
    r = db.get(TrainingRun, e.training_run_id)
    v = db.get(DatasetVersion, e.dataset_version_id)
    o.run_number, o.dataset_version = (r.number if r else None), (v.version if v else None)
    j = db.get(Job, e.job_id) if e.job_id else None
    o.job = job_out(j) if j and j.status.value in ("queued", "running") else None
    return o


def _m_out(m: ModelVersion) -> ModelOut:
    o = ModelOut.model_validate(m)
    o.stage = m.stage.value
    return o


# ---- evaluations ---------------------------------------------------------------
@router.post("/training-runs/{run_id}/evaluations")
def evaluate_run(run_id: uuid.UUID, body: EvalCreate, db: DB, user: CurrentUser, storage: Storage):
    r = tr_svc.get_run(db, user.id, run_id)
    e, job, reused = ev_svc.start(db, storage, r, body.force)
    return {"evaluation": _ev_out(db, e), "job": job_out(job) if job else None, "reused": reused}


@router.get("/projects/{project_id}/evaluations", response_model=list[EvaluationOut])
def list_evaluations(project_id: uuid.UUID, db: DB, user: CurrentUser):
    psvc.get_project(db, user, project_id)
    es = db.execute(select(Evaluation).where(Evaluation.project_id == project_id).order_by(Evaluation.created_at.desc())).scalars().all()
    return [_ev_out(db, e) for e in es]


@router.get("/evaluations/{eid}", response_model=EvaluationOut)
def get_evaluation(eid: uuid.UUID, db: DB, user: CurrentUser):
    return _ev_out(db, ev_svc.get(db, user.id, eid))


@router.get("/evaluations/{eid}/predictions")
def evaluation_predictions(eid: uuid.UUID, db: DB, user: CurrentUser, storage: Storage):
    e = ev_svc.get(db, user.id, eid)
    if not e.predictions_key:
        raise NotFound("no predictions yet")
    return FileResponse(storage.local_path(e.predictions_key), media_type="application/x-ndjson", filename=f"predictions-{e.id}.jsonl")


# ---- registry ------------------------------------------------------------------
@router.post("/projects/{project_id}/models", response_model=ModelOut)
def register_model(project_id: uuid.UUID, body: ModelCreate, db: DB, user: CurrentUser, storage: Storage):
    psvc.get_project(db, user, project_id)
    r = tr_svc.get_run(db, user.id, body.training_run_id)
    if r.project_id != project_id:
        raise NotFound("training run not found in this project")
    return _m_out(reg.register(db, storage, r, body.evaluation_id, body.name, body.note))


@router.get("/projects/{project_id}/models", response_model=list[ModelOut])
def list_models(project_id: uuid.UUID, db: DB, user: CurrentUser):
    psvc.get_project(db, user, project_id)
    ms = db.execute(select(ModelVersion).where(ModelVersion.project_id == project_id).order_by(ModelVersion.version.desc())).scalars().all()
    return [_m_out(m) for m in ms]


@router.get("/models/{mid}", response_model=ModelOut)
def get_model(mid: uuid.UUID, db: DB, user: CurrentUser):
    return _m_out(reg.get(db, user.id, mid))


@router.patch("/models/{mid}", response_model=ModelOut)
def patch_model(mid: uuid.UUID, body: ModelPatch, db: DB, user: CurrentUser):
    m = reg.get(db, user.id, mid)
    if body.name is not None:
        m.name = body.name
    if body.note is not None:
        m.note = body.note
    if body.stage is not None and body.stage != m.stage.value:
        reg.set_stage(db, m, body.stage)
    db.commit()
    return _m_out(m)


@router.delete("/models/{mid}", status_code=204)
def delete_model(mid: uuid.UUID, db: DB, user: CurrentUser, storage: Storage):
    m = reg.get(db, user.id, mid)
    if manager.status().get("loaded", {}) and manager.status()["loaded"]["model_id"] == str(m.id):
        manager.unload()
    reg.delete(db, m, storage)


@router.get("/models/{mid}/weights")
def model_weights(mid: uuid.UUID, db: DB, user: CurrentUser, storage: Storage):
    m = reg.get(db, user.id, mid)
    return FileResponse(storage.local_path(m.weights_key), filename=f"model-v{m.version}-{m.weights_sha256[:8]}{storage.local_path(m.weights_key).suffix}")


@router.get("/models/{mid}/card")
def model_card(mid: uuid.UUID, db: DB, user: CurrentUser):
    m = reg.get(db, user.id, mid)
    card = {"name": m.name, "version": m.version, "stage": m.stage.value, "created_at": m.created_at.isoformat(), **m.card}
    return JSONResponse(card, headers={"Content-Disposition": f'attachment; filename="model-v{m.version}-card.json"'})


# ---- inference -----------------------------------------------------------------
def _ref(m: ModelVersion) -> ModelRef:
    storage = get_storage()
    device = "cpu" if m.kind == "synthetic" else resolve_device("auto", hardware())
    return ModelRef(id=str(m.id), kind=m.kind, weights=storage.local_path(m.weights_key), class_names=m.class_names, device=device)


def _enrich(m: ModelVersion, out: dict) -> dict:
    for d in out["detections"]:
        d["class_name"] = m.class_names[d["c"]] if 0 <= d["c"] < len(m.class_names) else f"class {d['c']}"
    out["model"] = {"id": str(m.id), "version": m.version, "kind": m.kind}
    return out


def _predict(m: ModelVersion, data: bytes, threshold: float) -> dict:
    try:
        return _enrich(m, manager.predict(_ref(m), data, threshold, get_storage().staging_dir()))
    except InferenceError as e:
        raise Invalid(f"inference failed: {e}") from e


@router.post("/models/{mid}/predict")
def predict(mid: uuid.UUID, db: DB, user: CurrentUser, file: UploadFile = File(...), threshold: float = Form(0.25)):
    m = reg.get(db, user.id, mid)
    data = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise Invalid("image is larger than 25 MB")
    return _predict(m, data, max(0.0, min(1.0, threshold)))


@router.websocket("/models/{mid}/stream")
async def stream(ws: WebSocket, mid: uuid.UUID):
    """Webcam / video: the browser sends one JPEG frame (binary), waits for its detections, then sends the next, so
    the frame rate adapts to the model's speed. A text message {"threshold": x} changes the threshold."""
    with SessionLocal() as db:
        m = db.get(ModelVersion, mid)
        if m is not None:
            db.expunge(m)
    await ws.accept()
    if m is None:
        await ws.send_json({"error": "model not found"})
        await ws.close()
        return
    threshold = 0.25
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text"):
                threshold = float(json.loads(msg["text"]).get("threshold", threshold))
                continue
            data = msg.get("bytes")
            if not data:
                continue
            try:
                out = await run_in_threadpool(lambda: _enrich(m, manager.predict(_ref(m), data, threshold, get_storage().staging_dir())))
            except InferenceError as e:
                out = {"error": str(e)}
            await ws.send_json(out)
    except WebSocketDisconnect:
        pass


@router.get("/inference/status")
def inference_status():
    return manager.status()


@router.post("/inference/unload")
def inference_unload():
    manager.unload()
    return manager.status()
