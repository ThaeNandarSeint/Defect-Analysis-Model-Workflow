"""Detection metrics on a frozen split: COCO mAP (pycocotools) plus the numbers a person needs to pick an operating
point - per-class AP, PR curves, a confidence sweep with a recommended threshold, and a confusion matrix.

gt:    {image_id: [{"c": class_index, "bbox": [x1,y1,x2,y2]}]}
preds: {image_id: [{"c": class_index, "score": s, "bbox": [x1,y1,x2,y2]}]}
"""
import contextlib
import io

import numpy as np

COCO_STATS = ("map50_95", "map50", "map75", "map_small", "map_medium", "map_large", "ar1", "ar10", "ar100",
              "ar_small", "ar_medium", "ar_large")
IOU_MATCH = 0.5
THRESHOLDS = [round(float(t), 2) for t in np.arange(0.05, 0.96, 0.05)]


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def coco_metrics(gt: dict, preds: dict, sizes: dict, class_names: list[str]) -> dict:
    from pycocotools.coco import COCO  # noqa: PLC0415
    from pycocotools.cocoeval import COCOeval  # noqa: PLC0415

    ids = {iid: n for n, iid in enumerate(sorted(gt), 1)}
    anns = []
    for iid, boxes in gt.items():
        for b in boxes:
            x1, y1, x2, y2 = b["bbox"]
            anns.append({"id": len(anns) + 1, "image_id": ids[iid], "category_id": b["c"] + 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
    doc = {"images": [{"id": n, "width": sizes[iid][0], "height": sizes[iid][1]} for iid, n in ids.items()],
           "annotations": anns, "categories": [{"id": i + 1, "name": c} for i, c in enumerate(class_names)]}
    dets = [{"image_id": ids[iid], "category_id": d["c"] + 1, "score": d["score"],
             "bbox": [d["bbox"][0], d["bbox"][1], d["bbox"][2] - d["bbox"][0], d["bbox"][3] - d["bbox"][1]]}
            for iid, ds in preds.items() if iid in ids for d in ds if 0 <= d["c"] < len(class_names)]
    empty = {"summary": dict.fromkeys(COCO_STATS, 0.0), "per_class": [
        {"index": i, "name": c, "ap50_95": 0.0, "ap50": 0.0, "gt": sum(b["c"] == i for bs in gt.values() for b in bs)}
        for i, c in enumerate(class_names)], "pr_curves": []}
    if not dets or not anns:
        return empty
    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints progress
        cg = COCO()
        cg.dataset = doc
        cg.createIndex()
        cd = cg.loadRes(dets)
        ev = COCOeval(cg, cd, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    summary = {k: max(0.0, float(v)) for k, v in zip(COCO_STATS, ev.stats)}
    p = ev.eval["precision"]  # [T iou, R recall(101), K class, A area, M maxdets]
    per_class, curves = [], []
    for k, name in enumerate(class_names):
        pk = p[:, :, k, 0, -1]
        valid = pk[pk > -1]
        p50 = p[0, :, k, 0, -1]
        n_gt = sum(b["c"] == k for bs in gt.values() for b in bs)
        per_class.append({"index": k, "name": name, "gt": n_gt,
                          "ap50_95": float(valid.mean()) if valid.size else 0.0,
                          "ap50": float(p50[p50 > -1].mean()) if (p50 > -1).any() else 0.0})
        if n_gt:
            rec = np.linspace(0, 1, 101)
            curves.append({"index": k, "name": name,
                           "points": [{"recall": round(float(rec[i]), 2), "precision": round(max(0.0, float(p50[i])), 4)}
                                      for i in range(0, 101, 4)]})
    return {"summary": summary, "per_class": per_class, "pr_curves": curves}


def _match(gts: list, ds: list, same_class: bool) -> list[tuple[int | None, int | None]]:
    """Greedy by score: returns (gt_index | None, det_index | None) pairs covering every gt and every det."""
    used, pairs = set(), []
    for di in sorted(range(len(ds)), key=lambda i: -ds[i]["score"]):
        best, bi = IOU_MATCH, None
        for gi, g in enumerate(gts):
            if gi in used or (same_class and g["c"] != ds[di]["c"]):
                continue
            v = _iou(g["bbox"], ds[di]["bbox"])
            if v >= best:
                best, bi = v, gi
        if bi is None:
            pairs.append((None, di))
        else:
            used.add(bi)
            pairs.append((bi, di))
    pairs += [(gi, None) for gi in range(len(gts)) if gi not in used]
    return pairs


def operating_points(gt: dict, preds: dict, class_names: list[str]) -> dict:
    """Precision/recall/F1 (IoU 0.5, class must match) across confidence thresholds; best-F1 threshold; per-class
    P/R at that threshold; class confusion (any-class matching) at that threshold."""
    k = len(class_names)
    sweep = []
    for t in THRESHOLDS:
        tp = fp = fn = 0
        for iid, gts in gt.items():
            ds = [d for d in preds.get(iid, []) if d["score"] >= t]
            for g, d in _match(gts, ds, True):
                tp += g is not None and d is not None
                fp += g is None
                fn += d is None
        prec = tp / (tp + fp) if tp + fp else 1.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        sweep.append({"threshold": t, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)})
    # Highest F1; among ties the higher threshold (fewer false alarms). If nothing is ever right, show the model's
    # behaviour at the lowest threshold rather than an empty confusion matrix.
    best = max(sweep, key=lambda s: (s["f1"], s["threshold"])) if any(s["f1"] for s in sweep) else sweep[0]
    t = best["threshold"]
    conf = [[0] * (k + 1) for _ in range(k + 1)]  # rows: true class (+ background), cols: predicted (+ background)
    per = [{"tp": 0, "fp": 0, "fn": 0} for _ in range(k)]
    for iid, gts in gt.items():
        ds = [d for d in preds.get(iid, []) if d["score"] >= t]
        for g, d in _match(gts, ds, False):
            gi = gts[g]["c"] if g is not None else k
            di = ds[d]["c"] if d is not None else k
            conf[gi][di] += 1
        for g, d in _match(gts, ds, True):
            if g is not None and d is not None:
                per[gts[g]["c"]]["tp"] += 1
            elif d is not None:
                per[ds[d]["c"]]["fp"] += 1
            else:
                per[gts[g]["c"]]["fn"] += 1
    per_class = [{"index": i, "name": class_names[i], **v,
                  "precision": round(v["tp"] / (v["tp"] + v["fp"]), 4) if v["tp"] + v["fp"] else None,
                  "recall": round(v["tp"] / (v["tp"] + v["fn"]), 4) if v["tp"] + v["fn"] else None} for i, v in enumerate(per)]
    return {"sweep": sweep, "recommended_threshold": t, "at_threshold": best, "per_class_at_threshold": per_class,
            "confusion": {"labels": [*class_names, "background"], "matrix": conf, "threshold": t, "iou": IOU_MATCH}}


def evaluate(gt: dict, preds: dict, sizes: dict, class_names: list[str]) -> dict:
    out = coco_metrics(gt, preds, sizes, class_names)
    out.update(operating_points(gt, preds, class_names))
    return out
