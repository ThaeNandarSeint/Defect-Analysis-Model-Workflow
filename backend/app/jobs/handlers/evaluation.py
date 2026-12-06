import json
import subprocess
import sys
import uuid
from collections import deque
from pathlib import Path

from sqlalchemy.orm import Session

import app as app_pkg
from app.jobs.context import JobContext
from app.jobs.registry import handler
from app.models import DatasetVersion, Evaluation, EvaluationStatus as E, JobType, TrainingRun
from app.models.base import utcnow
from app.services import metrics
from app.services.dataset_versions import load_manifest
from app.services.evaluation import best_weights, sha256_file
from app.services.hardware import hardware, resolve_device
from app.storage import get_storage
from app.storage.base import project_prefix
from app.training.runner import EVENT_PREFIX


@handler(JobType.EVALUATION.value)
def run(ctx: JobContext, db: Session) -> None:
    ev = db.get(Evaluation, uuid.UUID(ctx.payload["evaluation_id"]))
    if ev is None:
        raise RuntimeError("evaluation no longer exists")
    try:
        _evaluate(ctx, db, ev)
    except BaseException as e:
        db.rollback()
        ev = db.get(Evaluation, ev.id)
        if ev is not None:
            ev.status, ev.error, ev.finished_at = E.FAILED, (str(e) or type(e).__name__)[:4000], utcnow()
            db.commit()
        raise


def _evaluate(ctx: JobContext, db: Session, ev: Evaluation) -> None:
    storage = get_storage()
    r = db.get(TrainingRun, ev.training_run_id)
    v = db.get(DatasetVersion, ev.dataset_version_id)
    w = best_weights(storage, r)
    if sha256_file(w) != ev.weights_sha256:
        raise RuntimeError("the run's best weights changed since this evaluation was requested; start a new one")
    test = load_manifest(storage, v)["splits"]["test"]  # the held-out split only
    if not test:
        raise RuntimeError("the dataset version has no test images")
    ev.status, ev.error, ev.num_images = E.RUNNING, None, len(test)
    db.commit()
    ctx.set_total(len(test))
    out_dir = storage.local_path(f"{project_prefix(ev.project_id)}/evaluations/{ev.id}")
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    spec = {"kind": ev.model_kind, "weights": str(w), "class_names": r.class_names,
            "device": resolve_device("auto", hardware()), "threshold": 0.01, "output": str(pred_path),
            "images": [{"id": i["id"], "path": str(storage.local_path(i["file"]))} for i in test]}
    (out_dir / "spec.json").write_text(json.dumps(spec))
    proc = subprocess.Popen([sys.executable, "-u", "-m", "app.inference.host", "batch", str(out_dir / "spec.json")],
                            cwd=Path(app_pkg.__file__).resolve().parents[1], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, start_new_session=True)
    tail: deque = deque(maxlen=20)
    done = 0
    for line in proc.stdout:
        line = line.rstrip("\n")
        if line.startswith(EVENT_PREFIX):
            e = json.loads(line[len(EVENT_PREFIX):])
            if e["event"] == "progress":
                ctx.tick(ok=e["done"] - done)
                done = e["done"]
        elif line:
            tail.append(line[-300:])
    if proc.wait() != 0:
        raise RuntimeError("prediction failed:\n" + "\n".join(tail))

    preds = {}
    for line in pred_path.read_text().splitlines():
        row = json.loads(line)
        preds[row["image"]] = row["detections"]
    gt = {i["id"]: [{"c": b["c"], "bbox": b["bbox"]} for b in i["boxes"]] for i in test}
    sizes = {i["id"]: (i["width"], i["height"]) for i in test}
    m = metrics.evaluate(gt, preds, sizes, r.class_names)
    lat = [json.loads(x)["ms"] for x in pred_path.read_text().splitlines()]
    m["latency_ms"] = {"mean": round(sum(lat) / len(lat), 2), "p95": round(sorted(lat)[int(0.95 * (len(lat) - 1))], 2)} if lat else None
    m["images"] = len(test)
    m["boxes"] = sum(len(b) for b in gt.values())
    ev.metrics = m
    ev.map50_95, ev.map50 = m["summary"]["map50_95"], m["summary"]["map50"]
    ev.predictions_key = f"{project_prefix(ev.project_id)}/evaluations/{ev.id}/predictions.jsonl"
    ev.status, ev.finished_at = E.SUCCEEDED, utcnow()
    db.commit()
    ctx.result = {"map50_95": ev.map50_95, "map50": ev.map50, "images": len(test)}
