"""Inference host subprocess.

Interactive: `python -u -m app.inference.host serve <spec.json>` reads one JSON request per stdin line
  {"id": ..., "image_b64": "<jpeg/png base64>" | "path": "...", "threshold": 0.25}
and answers one line {"id", "detections", "width", "height", "inference_ms"} or {"id", "error"}.
Batch: `python -u -m app.inference.host batch <spec.json>` predicts spec["images"] into spec["output"] (JSON lines)
and prints progress events. Separate process: a model crash or MPS out-of-memory never takes the API or worker down.
"""
import base64
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from app.inference import predictors
from app.training.runner import EVENT_PREFIX, emit


def _decode(req: dict) -> np.ndarray:
    if "path" in req:
        img = cv2.imread(req["path"], cv2.IMREAD_COLOR)
    else:
        img = cv2.imdecode(np.frombuffer(base64.b64decode(req["image_b64"]), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode image")
    return img


def main() -> None:
    mode, spec_path = sys.argv[1], sys.argv[2]
    spec = json.loads(Path(spec_path).read_text())
    t0 = time.perf_counter()
    model = predictors.load(spec["kind"], Path(spec["weights"]), spec["class_names"], spec["device"])
    load_ms = round((time.perf_counter() - t0) * 1000)
    if mode == "batch":
        emit("loaded", ms=load_ms, kind=model.kind)
        with open(spec["output"], "w") as out:
            for n, item in enumerate(spec["images"], 1):
                img = _decode({"path": item["path"]})
                t = time.perf_counter()
                dets = model.predict(img, spec.get("threshold", 0.01))
                out.write(json.dumps({"image": item["id"], "ms": round((time.perf_counter() - t) * 1000, 2), "detections": dets}) + "\n")
                emit("progress", done=n, total=len(spec["images"]))
        emit("done")
        return
    sys.stdout.write(EVENT_PREFIX + json.dumps({"event": "ready", "load_ms": load_ms, "kind": model.kind}) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        try:
            img = _decode(req)
            t = time.perf_counter()
            dets = model.predict(img, float(req.get("threshold", 0.25)))
            resp = {"id": req.get("id"), "detections": dets, "width": img.shape[1], "height": img.shape[0],
                    "inference_ms": round((time.perf_counter() - t) * 1000, 2)}
        except Exception as e:  # noqa: BLE001 - report per request; keep serving
            resp = {"id": req.get("id"), "error": f"{type(e).__name__}: {e}"}
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
