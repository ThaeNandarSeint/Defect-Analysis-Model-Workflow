"""Runs one training session in a subprocess (app.training.runner) and mirrors its events into the database."""
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from sqlalchemy import delete
from sqlalchemy.orm import Session

import app as app_pkg
from app.core.config import get_settings
from app.jobs.context import JobCancelled, JobContext
from app.jobs.registry import handler
from app.models import DatasetVersion, JobType, TrainingMetric, TrainingRun, TrainingStatus as T
from app.models.base import utcnow
from app.services import training as svc
from app.services.dataset_versions import load_manifest, write_export
from app.services.hardware import hardware, model_cache_dir, resolve_device
from app.storage import get_storage
from app.training.runner import EVENT_PREFIX

LOG_TAIL = 60
CLEANUP_AFTER_SUCCESS = ("checkpoint_best_regular.pth", "checkpoint_best_ema.pth", "last_ema.pth")


def _safe(fn, *a, **k):
    """JobContext raises JobCancelled from progress writes when the job was cancelled; for training that means stop."""
    try:
        fn(*a, **k)
        return False
    except JobCancelled:
        return True


@handler(JobType.TRAINING.value)
def run(ctx: JobContext, db: Session) -> None:
    s = get_settings()
    storage = get_storage()
    r = db.get(TrainingRun, uuid.UUID(ctx.payload["run_id"]))
    if r is None:
        raise RuntimeError("training run no longer exists")
    try:
        _train(ctx, db, s, storage, r)
    except JobCancelled:
        db.rollback()
        r = db.get(TrainingRun, r.id)
        if r is not None and r.status in svc.ACTIVE:
            r.status, r.finished_at, r.live, r.stop_mode = T.STOPPED, utcnow(), {}, None
            db.commit()
        raise
    except BaseException as e:
        db.rollback()
        r = db.get(TrainingRun, r.id)
        if r is not None and r.status not in (T.STOPPED, T.SUCCEEDED):
            r.status, r.error, r.finished_at = T.FAILED, str(e)[:4000], utcnow()
            r.live = {}
            db.commit()
        raise


def _train(ctx: JobContext, db: Session, s, storage, r: TrainingRun) -> None:
    v = db.get(DatasetVersion, r.dataset_version_id)
    if "rfdetr" not in v.exports:  # versions built without the RF-DETR format get it now (hard links, quick)
        r.live = {"phase": "exporting dataset"}
        db.commit()
        write_export(db, storage, v, "rfdetr", load_manifest(storage, v), lambda: None)
    dataset_dir = storage.local_path(v.exports["rfdetr"]["path"])
    out = storage.local_path(r.output_prefix)
    out.mkdir(parents=True, exist_ok=True)
    resume = out / svc.RESUME_FILE
    if not resume.exists():  # fresh start: forget metrics from an attempt that never reached a checkpoint
        db.execute(delete(TrainingMetric).where(TrainingMetric.run_id == r.id))
        r.epochs_done, r.best_metric, r.best_epoch = 0, None, None
    stop_file = out / "STOP"
    stop_file.unlink(missing_ok=True)

    hw = hardware()
    device = resolve_device(r.config.get("device", "auto"), hw)
    spec = {"trainer": "fake" if s.trainer == "fake" else "rfdetr", "dataset_dir": str(dataset_dir), "output_dir": str(out),
            "config": r.config, "resume": str(resume) if resume.exists() else None, "device": device,
            "stop_file": str(stop_file), "parent_pid": os.getpid(), "model_cache_dir": str(model_cache_dir())}
    (out / "spec.json").write_text(json.dumps(spec, indent=1))
    r.status, r.device, r.error, r.early_stopped = T.RUNNING, device, None, False
    r.hardware = {"device": device, "cpu": hw["cpu"], "memory_bytes": hw["memory_bytes"],
                  "torch": (hw.get("torch") or {}).get("version"), "rfdetr": hw["packages"].get("rfdetr"),
                  "trainer": spec["trainer"]}
    r.started_at = r.started_at or utcnow()
    r.finished_at = None
    r.live = {"phase": "starting", "resumed_from": r.epochs_done if spec["resume"] else None}
    db.commit()
    ctx.set_total(r.epochs_total)
    if r.epochs_done:
        ctx.tick(skipped=r.epochs_done)

    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTORCH_ENABLE_MPS_FALLBACK": "1"}
    cwd = Path(app_pkg.__file__).resolve().parents[1]
    log_path = out / "train.log"
    proc = subprocess.Popen([sys.executable, "-u", "-m", "app.training.runner", str(out / "spec.json")], cwd=cwd, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
    lines: queue.Queue = queue.Queue()

    def pump():
        with log_path.open("a") as lf:
            lf.write(f"\n=== {utcnow().isoformat()} start (resume={spec['resume'] is not None}, device={device}) ===\n")
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                lines.put(line.rstrip("\n"))
        lines.put(None)
    reader = threading.Thread(target=pump, daemon=True)
    reader.start()

    tail: deque = deque(r.log_tail or [], maxlen=LOG_TAIL)
    t0 = time.monotonic()
    epoch_started = time.monotonic()
    epoch_times: list[float] = []
    done = error = None
    stopping_ack = False
    stop_sent_at = term_sent_at = None
    last_sync = 0.0
    finished_reading = False

    while not finished_reading:
        try:
            line = lines.get(timeout=1.0)
        except queue.Empty:
            line = ""
        if line is None:
            finished_reading = True
        elif line.startswith(EVENT_PREFIX):
            ev = json.loads(line[len(EVENT_PREFIX):])
            kind = ev["event"]
            if kind == "start":
                r.live = {**r.live, "phase": "training", "epoch": ev["epoch"] + 1, "batch": 0, "batches": ev.get("batches")}
                tail.append(f"[cvf] training on {ev.get('device')} ({ev.get('trainer')}), epochs {ev['epoch'] + 1}..{ev['epochs']}")
                epoch_started = time.monotonic()
            elif kind == "progress":
                r.live = {**r.live, "phase": "training", "epoch": ev["epoch"], "batch": ev["batch"], "batches": ev["batches"]}
            elif kind == "epoch":
                e = ev["epoch"]
                db.execute(delete(TrainingMetric).where(TrainingMetric.run_id == r.id, TrainingMetric.epoch == e))
                db.add(TrainingMetric(run_id=r.id, epoch=e, metrics=ev["metrics"]))
                norm = svc.normalise_metrics(ev["metrics"])
                m = norm.get("best_map50_95")
                if m is not None and (r.best_metric is None or m > r.best_metric):
                    r.best_metric, r.best_epoch = m, e
                r.epochs_done = max(r.epochs_done, e)
                now = time.monotonic()
                epoch_times.append(now - epoch_started)
                epoch_started = now
                avg = sum(epoch_times[-5:]) / len(epoch_times[-5:])
                r.live = {**r.live, "epoch": e + 1, "batch": 0, "epoch_seconds": round(avg, 1),
                          "eta_seconds": round(avg * max(0, r.epochs_total - e))}
                db.commit()  # commit before progress goes through the job context's own session
                if _safe(ctx.tick, ok=1) and not r.stop_mode:
                    r.stop_mode = "now"
            elif kind == "stopping":
                stopping_ack = True
                tail.append(f"[cvf] stopping after epoch {ev['epoch']} ({ev['reason']})")
            elif kind == "done":
                done = ev
                if ev.get("class_names"):
                    r.class_names = ev["class_names"]
            elif kind == "error":
                error = ev["message"]
        elif line:
            tail.append(line[-400:])

        now = time.monotonic()
        if now - last_sync >= 2.0 or finished_reading:
            last_sync = now
            db.commit()
            db.refresh(r)  # picks up stop requests made through the API
            if _safe(ctx.check_cancel) and not r.stop_mode:
                r.stop_mode, r.status = "now", T.STOPPING
            if r.stop_mode and stop_sent_at is None:
                stop_file.touch()
                stop_sent_at = now
                tail.append(f"[cvf] stop requested ({r.stop_mode})")
            if stop_sent_at and proc.poll() is None and term_sent_at is None and (
                    r.stop_mode == "now" or now - stop_sent_at > s.training_stop_grace_seconds):
                os.killpg(proc.pid, signal.SIGTERM)
                term_sent_at = now
            if term_sent_at and proc.poll() is None and now - term_sent_at > 20:
                os.killpg(proc.pid, signal.SIGKILL)
            r.log_tail = list(tail)
            db.commit()

    rc = proc.wait()
    reader.join(timeout=5)
    db.refresh(r)
    r.train_seconds += time.monotonic() - t0
    r.log_tail = list(tail)
    r.files = _files(out)
    r.live = {}
    stopped = bool(r.stop_mode) or bool(done and done.get("stopped"))
    if rc == 0 and done is not None:
        if stopped and r.epochs_done < r.epochs_total:
            r.status = T.STOPPED
        else:
            r.status = T.SUCCEEDED
            r.early_stopped = r.epochs_done < r.epochs_total
            _cleanup(out, keep_resume=bool(r.config.get("keep_resume_checkpoint")))
            r.files = _files(out)
    elif stopped:
        r.status = T.STOPPED  # hard stop: resumable from the last completed epoch's checkpoint
    else:
        r.status = T.FAILED
        r.error = error or ("training process exited with code %s. Last output:\n" % rc) + "\n".join(list(tail)[-15:])
    r.finished_at = utcnow()
    r.stop_mode = None
    db.commit()
    ctx.result = {"run": r.number, "status": r.status.value, "epochs_done": r.epochs_done, "best_map50_95": r.best_metric}
    if r.status == T.FAILED:
        raise RuntimeError(r.error)
    if r.status == T.STOPPED:
        raise JobCancelled()


def _cleanup(out: Path, keep_resume: bool) -> None:
    for name in CLEANUP_AFTER_SUCCESS:
        (out / name).unlink(missing_ok=True)
    for p in out.glob("checkpoint_*.ckpt"):
        p.unlink(missing_ok=True)
    if not keep_resume:
        (out / svc.RESUME_FILE).unlink(missing_ok=True)


def _files(out: Path) -> dict:
    roles = {svc.BEST_FILE: "best", svc.RESUME_FILE: "resume", "train.log": "log", "training_config.json": "config"}
    return {roles.get(p.name, p.name): {"name": p.name, "bytes": p.stat().st_size}
            for p in sorted(out.iterdir()) if p.is_file() and (p.name in roles or p.suffix in (".pth", ".ckpt"))}
