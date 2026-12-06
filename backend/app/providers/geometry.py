"""Pure geometry: model-input resizing, IoU, and deterministic box validation (no AI involved)."""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

QWEN_FACTOR = 28
QWEN_MAX_PIXELS = 1280 * 28 * 28  # DashScope's default per-image pixel budget for Qwen-VL


def resize_for_qwen(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float, float]:
    """Resize so both sides are multiples of 28 and within the pixel budget.

    The model's own preprocessing (smart_resize) is then a no-op, so absolute coordinates the model
    returns (Qwen2.5-VL) are in exactly this image's space. Returns (image, sx, sy) where
    original = sent * (sx, sy).
    """
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w), math.sqrt(QWEN_MAX_PIXELS / (h * w)))
    nw = max(QWEN_FACTOR, int(round(w * scale / QWEN_FACTOR)) * QWEN_FACTOR)
    nh = max(QWEN_FACTOR, int(round(h * scale / QWEN_FACTOR)) * QWEN_FACTOR)
    while nw * nh > QWEN_MAX_PIXELS:  # rounding up can overshoot the budget
        if nw >= nh:
            nw -= QWEN_FACTOR
        else:
            nh -= QWEN_FACTOR
    out = img if (nw, nh) == (w, h) else cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out, w / nw, h / nh


def resize_max_side(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float, float]:
    """Downscale-only, aspect-preserving (for models without a patch-grid constraint, e.g. SAM)."""
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1.0:
        return img, 1.0, 1.0
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA), w / nw, h / nh


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class GeoCheck:
    bbox: tuple[float, float, float, float]  # possibly clipped
    errors: list[str] = field(default_factory=list)  # hard failures -> reject
    warnings: list[str] = field(default_factory=list)  # soft -> human review
    duplicate_of: int | None = None
    clipped: bool = False

    @property
    def ok(self) -> bool:
        return not self.errors and self.duplicate_of is None

    def as_dict(self) -> dict:
        return {"errors": self.errors, "warnings": self.warnings, "duplicate_of": self.duplicate_of,
                "clipped": self.clipped, "bbox": list(self.bbox)}


def validate_boxes(boxes: list[tuple[float, float, float, float]], class_ids: list[str | None], scores: list[float | None],
                   width: int, height: int, *, min_size: int, max_area_frac: float, clip_tol: float, dup_iou: float,
                   cross_class_iou: float = 1.01, notes: list[list[str]] | None = None) -> list[GeoCheck]:
    out: list[GeoCheck] = []
    tol_x, tol_y = width * clip_tol, height * clip_tol
    for (x1, y1, x2, y2), cid in zip(boxes, class_ids):
        c = GeoCheck(bbox=(x1, y1, x2, y2))
        vals = (x1, y1, x2, y2)
        if any(v is None or not math.isfinite(v) for v in vals):
            c.errors.append("non-finite coordinate")
            out.append(c)
            continue
        if cid is None:
            c.errors.append("label does not match any project class")
        if x2 <= x1 or y2 <= y1:
            c.errors.append("degenerate box (x2<=x1 or y2<=y1)")
        if x1 < -tol_x or y1 < -tol_y or x2 > width + tol_x or y2 > height + tol_y:
            c.errors.append("box lies outside the image")
        if not c.errors:
            cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)
            if (cx1, cy1, cx2, cy2) != vals:
                c.clipped = True
                c.warnings.append("clipped to image bounds")
            c.bbox = (cx1, cy1, cx2, cy2)
            bw, bh = cx2 - cx1, cy2 - cy1
            if bw < min_size or bh < min_size:
                c.errors.append(f"box smaller than {min_size}px")
            elif bw * bh > max_area_frac * width * height:
                c.warnings.append("box covers almost the whole image")
        out.append(c)

    # Duplicates: same class, high IoU. Keep the higher-score (or earlier) box.
    order = sorted(range(len(out)), key=lambda i: -(scores[i] if scores[i] is not None else 0.0))
    kept: list[int] = []
    for i in order:
        if out[i].errors:
            continue
        for k in kept:
            if class_ids[k] == class_ids[i] and iou(out[k].bbox, out[i].bbox) >= dup_iou:
                out[i].duplicate_of = k
                break
        else:
            kept.append(i)

    # Different classes on (nearly) the same region: the class is ambiguous -> human review for the weaker box.
    for a_pos, a in enumerate(kept):
        for b in kept[a_pos + 1:]:  # kept is in descending score order, so b is the weaker box
            if class_ids[a] != class_ids[b] and iou(out[a].bbox, out[b].bbox) >= cross_class_iou:
                out[b].warnings.append(f"overlaps box #{a + 1} of another class (IoU {iou(out[a].bbox, out[b].bbox):.2f})")
    for i, n in enumerate(notes or []):
        if i < len(out) and n:
            out[i].warnings.extend(n)
    return out


def draw_numbered_boxes(img: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> np.ndarray:
    """Overlay for the judge: each box gets a distinct colour and a large number label."""
    out = img.copy()
    h, w = out.shape[:2]
    t = max(2, round(max(h, w) / 400))
    palette = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 255, 0), (128, 0, 255), (0, 0, 255)]
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        col = palette[i % len(palette)]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, col, t)
        label = str(i + 1)
        fs = max(0.6, max(h, w) / 1000)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        ty = max(th + 4, p1[1])
        cv2.rectangle(out, (p1[0], ty - th - 4), (p1[0] + tw + 6, ty), col, -1)
        cv2.putText(out, label, (p1[0] + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), t)
    return out
