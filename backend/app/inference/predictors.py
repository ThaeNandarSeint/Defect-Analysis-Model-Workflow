"""Model predictors. Each returns detections in original-image pixels: [{"c": class_index, "score": s, "bbox": [x1,y1,x2,y2]}].

Imported only inside the inference host subprocess, never by the API or worker, so torch stays out of those processes.
"""
import json
from pathlib import Path

import cv2
import numpy as np


class SyntheticPredictor:
    """Stand-in for models trained with CVF_TRAINER=fake: finds saturated colour blobs and labels each with the class
    whose learned hue prototype is nearest. Real enough to exercise evaluation and inference; it is not RF-DETR."""
    kind = "synthetic"

    def __init__(self, weights: Path):
        ck = json.loads(Path(weights).read_text())
        if ck.get("kind") != "cvf-synthetic":
            raise ValueError("not a synthetic checkpoint")
        self.class_names = ck["class_names"]
        self.hue = {int(k): v for k, v in ck.get("hue", {}).items()}

    def predict(self, bgr: np.ndarray, threshold: float) -> list[dict]:
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = ((hsv[..., 1] > 70) & (hsv[..., 2] > 30)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        out = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < 0.001 * h * w or not self.hue:
                continue
            hue = float(np.median(hsv[..., 0][labels == i]))
            dist = {c: min(abs(hue - p), 180 - abs(hue - p)) for c, p in self.hue.items()}
            c = min(dist, key=dist.get)
            fill = area / max(1, bw * bh)
            score = float(max(0.0, min(1.0, (1 - dist[c] / 45) * (0.5 + 0.5 * fill))))
            if score >= threshold:
                out.append({"c": c, "score": round(score, 4), "bbox": [float(x), float(y), float(x + bw), float(y + bh)]})
        return sorted(out, key=lambda d: -d["score"])[:100]


class RfDetrPredictor:
    """RF-DETR via the rfdetr package. Class ids from predict() are the contiguous training labels (0..N-1), which
    match our class index because exports put the classes at COCO ids 1..N under an unused root (see Phase 3 notes)."""
    kind = "rfdetr"

    def __init__(self, weights: Path, class_names: list[str], device: str):
        import os  # noqa: PLC0415
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import rfdetr  # noqa: PLC0415

        loader = getattr(rfdetr.RFDETR, "from_checkpoint", None) if hasattr(rfdetr, "RFDETR") else None
        self.model = loader(str(weights)) if loader else rfdetr.RFDETRSmall(pretrain_weights=str(weights))
        self.class_names = class_names
        self.device = device
        try:
            self.model.optimize_for_inference()
        except Exception:  # noqa: BLE001 - optional speed-up; not every backend supports it
            pass

    def predict(self, bgr: np.ndarray, threshold: float) -> list[dict]:
        from PIL import Image  # noqa: PLC0415

        det = self.model.predict(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), threshold=threshold)
        if isinstance(det, list):
            det = det[0]
        out = []
        for box, c, s in zip(np.asarray(det.xyxy), np.asarray(det.class_id), np.asarray(det.confidence)):
            out.append({"c": int(c), "score": round(float(s), 4), "bbox": [round(float(v), 2) for v in box]})
        return sorted(out, key=lambda d: -d["score"])


def load(kind: str, weights: Path, class_names: list[str], device: str):
    if kind == "synthetic":
        return SyntheticPredictor(weights)
    if kind == "rfdetr":
        return RfDetrPredictor(weights, class_names, device)
    raise ValueError(f"unknown model kind {kind!r}")
