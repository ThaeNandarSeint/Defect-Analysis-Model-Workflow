"""Training subprocess: `python -u -m app.training.runner <spec.json>`.

Runs in its own process so a crash, an MPS out-of-memory or a hard stop can never take the worker down, and so the
GPU memory is returned to the OS when training ends. It talks to the worker through lines on stdout that start with
EVENT_PREFIX followed by JSON; every other line (library logs, progress bars) is treated as log output.

Events: start, progress (throttled, in-epoch), epoch (after validation, with every logged metric), stopping, done.
Stopping: the worker creates `stop_file`; training finishes the current epoch (so its checkpoint is written) and exits.
If the worker disappears (parent pid changes), training stops the same way, so no orphan keeps the GPU busy.
"""
import json
import math
import os
import random
import sys
import time
from pathlib import Path

EVENT_PREFIX = "@@CVF "


def emit(event: str, **data) -> None:
    sys.stdout.write(EVENT_PREFIX + json.dumps({"event": event, **data}, default=float) + "\n")
    sys.stdout.flush()


class Control:
    def __init__(self, spec: dict):
        self.stop_file = Path(spec["stop_file"])
        self.parent = spec.get("parent_pid")
        self._last = 0.0

    def stop_requested(self) -> str | None:
        if self.stop_file.exists():
            return "requested"
        if self.parent and os.getppid() != self.parent:
            return "worker exited"
        return None

    def throttled(self, every: float = 2.0) -> bool:
        now = time.monotonic()
        if now - self._last >= every:
            self._last = now
            return True
        return False


def class_names_from_dataset(dataset_dir: Path) -> list[str]:
    doc = json.loads((dataset_dir / "train" / "_annotations.coco.json").read_text())
    used = {a["category_id"] for a in doc["annotations"]}
    parents = {c.get("supercategory") for c in doc["categories"]}
    return [c["name"] for c in sorted(doc["categories"], key=lambda c: c["id"]) if not (c["name"] in parents and c["id"] not in used)]


# ---------------------------------------------------------------- fake ----
def colour_prototypes(dataset_dir: Path) -> dict:
    """The synthetic model's whole 'training': the median hue of saturated pixels inside each class's train boxes.
    It lets the synthetic predictor (app.inference.predictors) find coloured objects, so evaluation and inference have
    something real to measure - while being obviously not RF-DETR."""
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    split = dataset_dir / "train"
    doc = json.loads((split / "_annotations.coco.json").read_text())
    names = class_names_from_dataset(dataset_dir)
    cat_to_idx = {c["id"]: names.index(c["name"]) for c in doc["categories"] if c["name"] in names}
    files = {i["id"]: i["file_name"] for i in doc["images"]}
    hues: dict[int, list[float]] = {}
    cache: dict = {}
    for a in doc["annotations"][:2000]:
        img = cache.get(a["image_id"])
        if img is None:
            img = cache[a["image_id"]] = cv2.cvtColor(cv2.imread(str(split / files[a["image_id"]])), cv2.COLOR_BGR2HSV)
            if len(cache) > 64:
                cache.pop(next(iter(cache)))
        x, y, w, h = a["bbox"]
        crop = img[int(y + h * .3):int(y + h * .7) + 1, int(x + w * .3):int(x + w * .7) + 1].reshape(-1, 3)
        sat = crop[crop[:, 1] > 60]
        if len(sat):
            hues.setdefault(cat_to_idx[a["category_id"]], []).append(float(np.median(sat[:, 0])))
    return {"kind": "cvf-synthetic", "class_names": names,
            "hue": {str(k): float(np.median(v)) for k, v in hues.items()}}


def run_fake(spec: dict, ctl: Control) -> None:
    """Deterministic stand-in with the same files and events as RF-DETR, for tests and dry runs (no torch needed)."""
    cfg, out = spec["config"], Path(spec["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    start = 0
    if spec.get("resume"):
        start = json.loads(Path(spec["resume"]).read_text())["epoch"]
    names = class_names_from_dataset(Path(spec["dataset_dir"]))
    proto = colour_prototypes(Path(spec["dataset_dir"]))
    (out / "training_config.json").write_text(json.dumps({"class_names": names, "num_classes": len(names)}))
    dt = float(os.environ.get("CVF_FAKE_EPOCH_SECONDS", "0.2"))
    fail_at = int(os.environ.get("CVF_FAKE_FAIL_AT_EPOCH", "0"))
    batches = 5
    emit("start", epoch=start, epochs=cfg["epochs"], batches=batches, device=spec["device"], trainer="fake")
    best = None
    best_file = out / "checkpoint_best_total.pth"
    if best_file.exists():
        best = json.loads(best_file.read_text()).get("map")
    rng = random.Random(cfg.get("seed") or 0)
    for e in range(start + 1, cfg["epochs"] + 1):
        for b in range(1, batches + 1):
            time.sleep(dt / batches)
            emit("progress", epoch=e, batch=b, batches=batches)
        if fail_at and e == fail_at:
            raise RuntimeError(f"synthetic failure at epoch {e}")
        m = {"train/loss": 2.0 * math.exp(-e / 8) + rng.random() * 0.05, "val/loss": 2.2 * math.exp(-e / 9) + 0.1,
             "val/mAP_50_95": 0.6 * (1 - math.exp(-e / 6)), "val/mAP_50": 0.85 * (1 - math.exp(-e / 5)),
             "lr": cfg["learning_rate"]}
        (out / "last.ckpt").write_text(json.dumps({"epoch": e}))
        if best is None or m["val/mAP_50_95"] > best:
            best = m["val/mAP_50_95"]
            best_file.write_text(json.dumps({"epoch": e, "map": best, **proto}))
        emit("epoch", epoch=e, metrics=m)
        why = ctl.stop_requested()
        if why and e < cfg["epochs"]:
            emit("stopping", reason=why, epoch=e)
            break
    emit("done", class_names=names)


# -------------------------------------------------------------- rf-detr ----
def run_rfdetr(spec: dict, ctl: Control) -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # a few ops have no MPS kernel yet
    if spec.get("model_cache_dir"):
        os.environ["RF_HOME"] = spec["model_cache_dir"]  # where pretrained weights are cached
    import pytorch_lightning as pl  # noqa: PLC0415 - heavy, only in the subprocess
    import torch  # noqa: PLC0415
    from rfdetr import RFDETRSmall  # noqa: PLC0415

    cfg = spec["config"]
    stopped = {"by_us": False}

    class Reporter(pl.Callback):
        def on_train_start(self, trainer, module):
            emit("start", epoch=trainer.current_epoch, epochs=trainer.max_epochs, batches=trainer.num_training_batches,
                 device=str(module.device), trainer="rfdetr", torch=torch.__version__)

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            if ctl.throttled():
                emit("progress", epoch=trainer.current_epoch + 1, batch=batch_idx + 1, batches=trainer.num_training_batches)
                if ctl.stop_requested() == "worker exited":
                    stopped["by_us"] = True
                    trainer.should_stop = True

        def on_train_epoch_end(self, trainer, module):
            # Lightning 2.x runs validation inside the training epoch, so validation metrics are in place here.
            metrics = {}
            for k, v in trainer.callback_metrics.items():
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(f):
                    metrics[k] = f
            emit("epoch", epoch=trainer.current_epoch + 1, metrics=metrics)
            why = ctl.stop_requested()
            if why and trainer.current_epoch + 1 < trainer.max_epochs:
                stopped["by_us"] = True
                trainer.should_stop = True  # the checkpoint callback still writes last.ckpt for this epoch
                emit("stopping", reason=why, epoch=trainer.current_epoch + 1)

    reporter = Reporter()
    orig_init = pl.Trainer.__init__

    def init(self, *a, **k):  # RF-DETR builds its own Trainer; add our callback to whatever it passes
        k["callbacks"] = [*(k.get("callbacks") or []), reporter]
        orig_init(self, *a, **k)
    pl.Trainer.__init__ = init

    patience = cfg.get("early_stopping_patience")
    model = RFDETRSmall(resolution=cfg["image_size"])
    model.train(
        dataset_dir=spec["dataset_dir"], output_dir=spec["output_dir"], resume=spec.get("resume") or None,
        epochs=cfg["epochs"], batch_size=cfg["batch_size"], grad_accum_steps=cfg["grad_accum_steps"],
        lr=cfg["learning_rate"], device=spec["device"], num_workers=cfg["num_workers"], use_ema=cfg["use_ema"],
        seed=cfg.get("seed"), early_stopping=bool(patience), early_stopping_patience=patience or 10,
        # != 1 so last.ckpt (resume point) is written every epoch; > epochs so no extra periodic checkpoints pile up.
        checkpoint_interval=cfg["epochs"] + 1, tensorboard=False,
        **({"amp_dtype": None} if cfg.get("precision") == "fp32" else {}),
    )
    names = []
    tc = Path(spec["output_dir"]) / "training_config.json"
    if tc.exists():
        names = json.loads(tc.read_text()).get("class_names") or []
    emit("done", class_names=names or class_names_from_dataset(Path(spec["dataset_dir"])), stopped=stopped["by_us"])


def main() -> None:
    spec = json.loads(Path(sys.argv[1]).read_text())
    ctl = Control(spec)
    try:
        (run_fake if spec["trainer"] == "fake" else run_rfdetr)(spec, ctl)
    except Exception as e:  # noqa: BLE001 - report, then exit non-zero
        emit("error", message=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
